from clearml import Task, Dataset
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
import joblib
import json
from datetime import datetime

# Инициализация ClearML Task
task = Task.init(
    project_name="Weather_Forecast_Lab3",
    task_name="Weather_Prediction_Training",
    task_type=Task.TaskTypes.training
)

# Параметры
params = {
    'learning_rate': 0.1,
    'n_estimators': 100,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42
}
task.connect(params)

print("Загрузка данных...")

# Загрузка данных
dataset = Dataset.get(
    dataset_project="Weather_Forecast_Lab3",
    dataset_name="Weather_Forecast_Data"
)
dataset_path = dataset.get_local_copy()
df = pd.read_csv(f"{dataset_path}/weather_data.csv")
df['date'] = pd.to_datetime(df['date'])

print(f"Данные загружены: {len(df)} записей")

# Создание признаков
def create_features(df, target='temp_max'):
    df = df.copy()
    df['dayofyear'] = df['date'].dt.dayofyear
    df['dayofweek'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    
    # Сезонные признаки
    df['dayofyear_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365)
    df['dayofyear_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365)
    
    # Лаги
    for lag in [1, 7]:
        df[f'{target}_lag_{lag}'] = df.groupby('city')[target].shift(lag)
    
    # Скользящие средние
    for window in [7, 14]:
        df[f'{target}_rolling_mean_{window}'] = df.groupby('city')[target].shift(1).rolling(window=window).mean()
    
    return df

df = create_features(df)
df = df.dropna()

print(f"После создания признаков: {len(df)} записей")

# Разделение на train/val по времени
df_sorted = df.sort_values('date')
split_idx = int(0.8 * len(df_sorted))
train_df = df_sorted[:split_idx]
val_df = df_sorted[split_idx:]

features = [col for col in df.columns if col not in ['date', 'city', 'temp_max', 'temp_min', 'precipitation']]
target = 'temp_max'

X_train, y_train = train_df[features], train_df[target]
X_val, y_val = val_df[features], val_df[target]

print(f"Обучение на {len(X_train)} samples, валидация на {len(X_val)} samples")
print(f"Используется {len(features)} признаков")

# Обучение модели
model = lgb.LGBMRegressor(**params)
model.fit(X_train, y_train)

# Оценка модели
val_pred = model.predict(X_val)
mae = mean_absolute_error(y_val, val_pred)
rmse = np.sqrt(mean_squared_error(y_val, val_pred))
mape = np.mean(np.abs((y_val - val_pred) / y_val)) * 100

print(f"Метрики - MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.1f}%")

# Логируем метрики в ClearML
task.get_logger().report_scalar("Metrics", "MAE", value=mae, iteration=0)
task.get_logger().report_scalar("Metrics", "RMSE", value=rmse, iteration=0)
task.get_logger().report_scalar("Metrics", "MAPE", value=mape, iteration=0)

# Сохранение модели и артефактов
model_filename = f"weather_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
joblib.dump(model, model_filename)

# Загружаем артефакты в ClearML
task.upload_artifact('trained_model', model_filename)
task.upload_artifact('model_config', json.dumps({
    'features': features,
    'target': target,
    'training_samples': len(X_train),
    'validation_samples': len(X_val),
    'metrics': {'mae': float(mae), 'rmse': float(rmse), 'mape': float(mape)}
}))

# Логируем важность признаков
feature_importance = {feature: float(importance) for feature, importance in zip(features, model.feature_importances_)}
task.upload_artifact('feature_importance', json.dumps(feature_importance))

# Регистрируем модель в ClearML Model Registry
from clearml import OutputModel
output_model = OutputModel(
    task=task,
    name="Weather_Forecast_Model",
    framework="LightGBM",
    tags=["lab3", "production", f"mae_{mae:.2f}"]
)
output_model.update_weights(weights_filename=model_filename)

print("Обучение завершено!")
print(f"Метрики: MAE={mae:.2f}, RMSE={rmse:.2f}")
