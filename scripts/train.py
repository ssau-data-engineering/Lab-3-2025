from clearml import Task, Dataset
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os

# Инициализация задачи в ClearML
task = Task.init(
    project_name="weather-forecast-lab",
    task_name="train_temp_max_forecast"
)

# Подключение гиперпараметров (для будущего HPO)
params = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "seed": 42
}
params = task.connect(params)  # можно менять через UI

# Загрузка датасета
dataset = Dataset.get(
    dataset_project="data-engineering-lab-3",
    dataset_name="seattle_weather"
)
local_path = dataset.get_local_copy()
df = pd.read_csv(os.path.join(
    local_path, "seattle-weather.csv"), parse_dates=["date"])
df = df.sort_values("date").set_index("date")


def create_features(df):
    df = df.copy()
    # Календарные признаки
    df["dow"] = df.index.dayofweek
    df["doy"] = df.index.dayofyear
    df["month"] = df.index.month

    # Циклические признаки
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)

    # Лаги для temp_max (на 1–7 дней назад)
    for lag in range(1, 8):
        df[f"temp_max_lag_{lag}"] = df["temp_max"].shift(lag)

    # Скользящие средние
    df["temp_max_rolling_7"] = df["temp_max"].rolling(7).mean()

    return df


df_feat = create_features(df)

# Удаляем строки с NaN (из-за лагов)
df_feat = df_feat.dropna()

# === Подготовка данных для прогноза на 1 день вперёд ===
df_feat["target"] = df_feat["temp_max"].shift(-1)
df_model = df_feat.dropna()

# Признаки и цель
feature_cols = [col for col in df_model.columns if col not in [
    "temp_max", "temp_min", "precipitation", "wind", "weather", "target"]]
X = df_model[feature_cols]
y = df_model["target"]

# === Разделение по времени ===
split_date = "2015-01-01"
X_train = X[X.index < split_date]
y_train = y[X.index < split_date]
X_test = X[X.index >= split_date]
y_test = y[X.index >= split_date]

# === Обучение модели ===
model = lgb.LGBMRegressor(
    n_estimators=params["n_estimators"],
    max_depth=params["max_depth"],
    learning_rate=params["learning_rate"],
    num_leaves=params["num_leaves"],
    random_state=params["seed"]
)
model.fit(X_train, y_train)

# === Прогноз и метрики ===
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# Логирование в ClearML
logger = task.get_logger()
logger.report_scalar("MAE", "test", mae, iteration=0)
logger.report_scalar("RMSE", "test", rmse, iteration=0)

# === Артефакты ===
# Важность признаков
importances = pd.Series(model.feature_importances_,
                        index=feature_cols).sort_values(ascending=False)
logger.report_table("Feature Importance", "top",
                    table_plot=importances.head(15).to_frame())

# Сохраняем модель
model_path = "model_temp_max.pkl"
joblib.dump(model, model_path)
task.upload_artifact("model", artifact_object=model_path)

print(f"MAE: {mae:.2f}, RMSE: {rmse:.2f}")
