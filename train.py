import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
from clearml import Task, Dataset, Model
import matplotlib.pyplot as plt 

# Инициализируем задачу ClearML
task = Task.init(
    project_name="Lab3_Weather_Forecast",
    task_name="Train_LightGBM_Base",
    output_uri=True  # Сохранять артефакты на сервер ClearML
)

# Параметры
params = {
    "learning_rate": 0.01,
    "num_leaves": 31,
    "n_estimators": 100,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42
}

# Логируем параметры
task.connect(params)

# 1. Загружаем датасет ClearML
dataset = Dataset.get(
    dataset_name="Samara_Weather_2020_2024",
    dataset_project="Lab3_Weather_Forecast",
    dataset_version="1.0"
)
dataset_path = dataset.get_local_copy()

# 2. Читаем данные
df = pd.read_csv(f"{dataset_path}/samara_weather_processed.csv", index_col="time", parse_dates=True)

# 3. Определяем признаки и целевую переменную
target = "temp_max_future_7"
features = [col for col in df.columns if col not in [target, "temp_max"]]
X = df[features]
y = df[target]

# 4. Разделяем на train/val (хронологически)
split_date = "2023-06-01"
X_train = X[X.index < split_date]
y_train = y[y.index < split_date]
X_val = X[X.index >= split_date]
y_val = y[y.index >= split_date]

# 5. Обучаем модель
model = lgb.LGBMRegressor(**params)
model.fit(X_train, y_train)

# 6. Прогноз и метрики
y_pred = model.predict(X_val)
mae = mean_absolute_error(y_val, y_pred)
rmse = np.sqrt(mean_squared_error(y_val, y_pred))
mape = np.mean(np.abs((y_val - y_pred) / y_val)) * 100

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2f}%")

# 7. Логируем метрики в ClearML
task.get_logger().report_scalar(title="Metrics", series="MAE", value=mae, iteration=0)
task.get_logger().report_scalar(title="Metrics", series="RMSE", value=rmse, iteration=0)
task.get_logger().report_scalar(title="Metrics", series="MAPE", value=mape, iteration=0)

# 8. Логируем важность признаков
feature_importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

task.get_logger().report_table(
    title="Feature Importance",
    series="Top Features",
    table_plot=feature_importance.head(20)
)

# 9. Логируем график прогнозов vs факт (через Matplotlib)
df_plot = pd.DataFrame({"true": y_val, "pred": y_pred}, index=y_val.index)

# Создаем фигуру Matplotlib
plt.figure(figsize=(12, 6))
plt.plot(df_plot.index, df_plot['true'], label='True Temperature')
plt.plot(df_plot.index, df_plot['pred'], label='Predicted Temperature', linestyle='--')
plt.title("Predictions vs True")
plt.xlabel("Date")
plt.ylabel("Temperature")
plt.legend()
plt.grid(True)

# Явно отправляем фигуру в ClearML
# Это создаст интерактивный график в разделе PLOTS
task.get_logger().report_matplotlib_figure(
    title="Predictions vs True", 
    series="Temperature", 
    figure=plt
)


# 10. Сохраняем модель как артефакт задачи
model.booster_.save_model("lgb_model.txt")
task.upload_artifact("model", artifact_object="lgb_model.txt")

# 11. Регистрируем модель в Model Registry (если метрики хорошие)
if mae < 2.5:  # Пример порога
    registered_model = Model.create(
        name="Samara_Temp_Forecaster",
        tags=["lightgbm", "weather", "lab3"],
        framework="LightGBM"
    )
    registered_model.set_metadata("metrics", {"MAE": mae, "RMSE": rmse, "MAPE": mape})
    registered_model.connect(task)
    registered_model.upload("lgb_model.txt")
    print(f"Модель зарегистрирована: {registered_model.id}")

# Завершаем задачу
task.close()