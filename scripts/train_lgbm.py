import argparse
import pandas as pd
import numpy as np
import joblib
import optuna
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb
from clearml import Task, Logger

DATA_PATH = "data/samara_weather.csv" 
DEFAULT_TARGET = "temp_avg"
N_TRIALS = 15
RANDOM_STATE = 42

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Календарные признаки
    df["doy"] = df["date"].dt.dayofyear
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month

    # Циклические
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)

    return df

def add_lags(df: pd.DataFrame, target_col: str, lags: list = [1, 2, 3, 7]) -> pd.DataFrame:
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df[target_col].shift(lag)
    return df


def objective(trial, X, y, cv, logger):
    params = {
        "objective": "regression",
        "metric": "mae",
        "verbosity": -1,
        "boosting_type": "gbdt",
        "seed": RANDOM_STATE,
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 2, 256),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.4, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
    }

    mae_scores = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        train_ds = lgb.Dataset(X_train, label=y_train)
        val_ds = lgb.Dataset(X_val, label=y_val, reference=train_ds)

        model = lgb.train(
            params,
            train_ds,
            valid_sets=[val_ds],
            num_boost_round=500,
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )

        preds = model.predict(X_val)
        mae = mean_absolute_error(y_val, preds)
        mae_scores.append(mae)

    avg_mae = np.mean(mae_scores)
    if logger:
        logger.report_scalar("HPO MAE", "Trial", avg_mae, trial.number)
    return avg_mae


def main(target_column: str):
    task = Task.init(
        project_name="Weather Forecast",
        task_name=f"LGBM HPO - Samara - {target_column}",
        tags=["samara", "lgbm", "optuna", "single-city"]
    )
    logger = Logger.current_logger()

    # Загрузка
    df = pd.read_csv(DATA_PATH)
    if target_column not in df.columns:
        raise ValueError(f"Целевая переменная '{target_column}' отсутствует в данных.")

    # Признаки
    df = create_features(df)
    df = df.dropna().reset_index(drop=True)

    feature_cols = [
        "doy_sin", "doy_cos",
        "dow_sin", "dow_cos",
        "month"
    ]
    X = df[feature_cols]
    y = df[target_column]

    cv = TimeSeriesSplit(n_splits=5)

    # HPO
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(
        lambda trial: objective(trial, X, y, cv, logger),
        n_trials=N_TRIALS,
        n_jobs=1
    )

    # Финальная модель
    best_params = study.best_params
    best_params.update({
        "objective": "regression",
        "metric": "mae",
        "verbosity": -1,
        "seed": RANDOM_STATE
    })

    train_ds = lgb.Dataset(X, label=y)
    final_model = lgb.train(best_params, train_ds, num_boost_round=500, callbacks=[lgb.log_evaluation(period=0)])

    # Сохранение
    joblib.dump(final_model, "model.pkl")
    task.upload_artifact("model", "model.pkl")

    # Метрики
    preds = final_model.predict(X)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    mape = np.mean(np.abs((y - preds) / (y + 1e-8))) * 100

    logger.report_single_value("Final MAE", mae)
    logger.report_single_value("Final RMSE", rmse)
    logger.report_single_value("Final MAPE (%)", mape)
    logger.report_single_value("Best HPO MAE", study.best_value)

    print(f"Обучение завершено. MAE: {mae:.3f}")
    task.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, default=DEFAULT_TARGET,
                        help="Целевая переменная: temp_avg, temp_max, precipitation_sum и т.д.")
    args = parser.parse_args()
    main(args.target)