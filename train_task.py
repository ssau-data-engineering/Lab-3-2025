import pandas as pd
import numpy as np
from clearml import Task, Dataset
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
import joblib
import matplotlib.pyplot as plt

import json 


task = Task.init(project_name="Weather_Forecast_Lab3", task_name="Train Model")

args = {
    "dataset_name": "Weather_Samara_Hist",
    "iterations": 500,
    "depth": 6,
    "learning_rate": 0.03,
    "l2_leaf_reg": 3.0,
    "test_size": 0.2,
    "seed": 42
}
task.connect(args)


dataset = Dataset.get(dataset_project="Weather_Forecast_Lab3", dataset_name=args['dataset_name'])
dataset_path = dataset.get_local_copy()
df = pd.read_csv(f"{dataset_path}/weather_history.csv")
df['date'] = pd.to_datetime(df['date'])


def create_features(df):
    df['day_of_year'] = df['date'].dt.dayofyear
    df['month'] = df['date'].dt.month
    df['dow'] = df['date'].dt.dayofweek
    for k in range(1, 6): # 5 гармоник
        df[f'sin{k}'] = np.sin(2 * np.pi * k * df['day_of_year']/365.0)
        df[f'cos{k}'] = np.cos(2 * np.pi * k * df['day_of_year']/365.0)

    # 2. ЛАГИ 
    df['lag_1'] = df['temp_max'].shift(1)  # Вчера
    df['lag_2'] = df['temp_max'].shift(2)  # Позавчера
    df['lag_3'] = df['temp_max'].shift(3)  # 3 дня назад
    df['lag_7'] = df['temp_max'].shift(7)  # Неделю назад
    
    # 3. Скользящее среднее за неделю (Тренд)
    df['rolling_mean_7'] = df['temp_max'].rolling(window=7).mean().shift(1)
    return df

df = create_features(df)
df = df.dropna()
X = df.drop(columns=['date', 'temp_max'])
y = df['temp_max']


train_size = int(len(df) * (1 - args['test_size']))
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

model = CatBoostRegressor(
    iterations=args['iterations'],
    depth=args['depth'],
    learning_rate=args['learning_rate'],
    l2_leaf_reg=args['l2_leaf_reg'],
    random_seed=args['seed'],
    verbose=0,
    task_type="GPU",
    devices='0'
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)

print(f"MAE: {mae}")
task.get_logger().report_scalar("Performance", "MAE", iteration=1, value=mae)

plt.figure(figsize=(10, 5))
plt.plot(y_test.values[:50], label='Actual')
plt.plot(preds[:50], label='Predicted')
plt.legend()
plt.title("Forecast vs Actual (First 50 test days)")
plt.show()

model.save_model("model.cbm")


# Считаем разницу между реальностью и предсказанием (остатки)
residuals = y_test - preds

# Считаем стандартное отклонение ошибок
std_dev = np.std(residuals)

# Для 95% уверенности берем 1.96 стандартных отклонений
margin_of_error = 1.96 * std_dev

print(f"Confidence Interval Margin: +/- {margin_of_error:.2f}")

# Сохраняем это значение в JSON файл
metadata = {
    "mae": mae,
    "std_dev": std_dev,
    "margin_95": margin_of_error
}

with open("model_metadata.json", "w") as f:
    json.dump(metadata, f)

# Загружаем файл в ClearML, чтобы потом скачать его вместе с моделью
task.upload_artifact("Metadata", artifact_object="model_metadata.json")

# Завершаем задачу корректно (чтобы HPO точно получил результат)
import time
task.flush(wait_for_uploads=True)
time.sleep(2)
task.close()