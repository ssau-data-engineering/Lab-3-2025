import pandas as pd
import numpy as np
import optuna
from clearml import Task, Dataset, OutputModel
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor
import matplotlib.pyplot as plt
import os
import json

CONFIG = {
    "lags": 14,
    "rolling_windows": [7, 14],
    "test_days": 7,
    "hpo_trials": 20
}

def add_time_features(df):
    df["dow"] = df.index.dayofweek
    df["doy"] = df.index.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * df["doy"] / 365)
    df["cos_doy"] = np.cos(2 * np.pi * df["doy"] / 365)
    return df

def add_lags(df, column="temperature", lags=14):
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df[column].shift(i)
    return df

def add_rolling(df, column="temperature", windows=[7, 14]):
    for w in windows:
        df[f"roll_mean_{w}"] = df[column].rolling(w).mean()
        df[f"roll_std_{w}"] = df[column].rolling(w).std()
    return df

def train_evaluate(params, X_train, y_train, X_test, y_test, task, trial_number):
    logger = task.get_logger()

    model = GradientBoostingRegressor(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        subsample=params["subsample"],
        min_samples_leaf=params["min_samples_leaf"],
        random_state=42
    )

    model.fit(X_train, y_train)

    # ===== ЛОГИРОВАНИЕ ОБУЧЕНИЯ ПО ИТЕРАЦИЯМ =====
    for i, (y_pred_train, y_pred_test) in enumerate(
        zip(model.staged_predict(X_train), model.staged_predict(X_test))
    ):
        rmse_train = root_mean_squared_error(y_train, y_pred_train)
        mae_train = mean_absolute_error(y_train, y_pred_train)

        rmse_test = root_mean_squared_error(y_test, y_pred_test)
        mae_test = mean_absolute_error(y_test, y_pred_test)

        # ===== Train =====
        logger.report_scalar(
            title="RMSE",
            series=f"trial_{trial_number}_train",
            value=rmse_train,
            iteration=i
        )
        logger.report_scalar(
            title="MAE",
            series=f"trial_{trial_number}_train",
            value=mae_train,
            iteration=i
        )

        # ===== Test =====
        logger.report_scalar(
            title="RMSE",
            series=f"trial_{trial_number}_test",
            value=rmse_test,
            iteration=i
        )
        logger.report_scalar(
            title="MAE",
            series=f"trial_{trial_number}_test",
            value=mae_test,
            iteration=i
        )

    # ===== ФИНАЛЬНЫЕ МЕТРИКИ =====
    final_preds = model.predict(X_test)

    final_rmse = root_mean_squared_error(y_test, final_preds)
    final_mae = mean_absolute_error(y_test, final_preds)
    final_mape = np.mean(np.abs((y_test - final_preds) / (y_test + 1e-6))) * 100

    return final_rmse, final_mae, final_mape, model, final_preds


def objective(trial, X_train, y_train, X_test, y_test, task):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
    }

    rmse, mae, mape, model, preds = train_evaluate(
        params,
        X_train,
        y_train,
        X_test,
        y_test,
        task,
        trial.number
    )

    logger = task.get_logger()
    logger.report_scalar("RMSE_final", "score", rmse, iteration=trial.number)
    logger.report_scalar("MAE_final", "score", mae, iteration=trial.number)
    logger.report_scalar("MAPE_final", "score", mape, iteration=trial.number)

    return rmse, model, preds, params


def main():
    task = Task.init(project_name="WeatherData", task_name="FullPipeline_HPO")

    dataset_path = Dataset.get(dataset_name="Samara_OpenMeteo_3Years", dataset_project="WeatherData").get_local_copy()
    csv_path = os.path.join(dataset_path, "samara_openmeteo_3years.csv")

    df = pd.read_csv(csv_path, parse_dates=["time"], index_col="time")
    df.rename(columns={"temperature_2m": "temperature"}, inplace=True)

    df = add_time_features(df)
    df = add_lags(df, lags=CONFIG["lags"])
    df = add_rolling(df, windows=CONFIG["rolling_windows"])
    df = df.dropna()

    train = df.iloc[:-CONFIG["test_days"]]
    test = df.iloc[-CONFIG["test_days"]:]

    X_train = train.drop(columns=["temperature"])
    y_train = train["temperature"]
    X_test = test.drop(columns=["temperature"])
    y_test = test["temperature"]

    os.makedirs("artifacts", exist_ok=True)

    best_rmse = float('inf')
    best_model = None
    best_preds = None
    best_params = None

    def trial_objective(trial):
        nonlocal best_rmse, best_model, best_preds, best_params
        rmse, model, preds, params = objective(trial, X_train, y_train, X_test, y_test, task)
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_preds = preds
            best_params = params
        return rmse

    study = optuna.create_study(direction="minimize")
    study.optimize(trial_objective, n_trials=CONFIG["hpo_trials"])

    with open("artifacts/best_config.json", "w") as f:
        json.dump(best_params, f)
    task.upload_artifact("best_config", "artifacts/best_config.json")

    import joblib
    model_path = "artifacts/best_model.pkl"
    joblib.dump(best_model, model_path)
    task.upload_artifact("best_model", model_path)

    fi_path = "artifacts/feature_importance.json"
    with open(fi_path, "w") as f:
        json.dump(dict(zip(X_train.columns, best_model.feature_importances_.tolist())), f) # type: ignore
    task.upload_artifact("feature_importance", fi_path)

    output_model = OutputModel(
        task=task,
        name="BestWeatherModel",
        comment=f"Best model after HPO with RMSE={best_rmse}",
        tags=["HPO", "temperature", "7day_horizon"]
    )
    output_model.update_weights(model_path)
    output_model.publish()

    print(f"HPO completed. Best RMSE: {best_rmse}. Model registered in Model Registry.")

if __name__ == "__main__":
    main()
