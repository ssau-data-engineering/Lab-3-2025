from clearml import Dataset
import os

csv_path = "./../seattle-weather.csv"

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Файл не найден: {csv_path}")

# Создаём датасет в ClearML
dataset = Dataset.create(
    dataset_name="seattle_weather",
    dataset_project="data-engineering-lab-3",
    description="WEATHER PREDICTION dataset from Kaggle https://www.kaggle.com/datasets/ananthr1/weather-prediction"
)

# Добавляем оригинальный файл
dataset.add_files(csv_path)

# Загружаем и фиксируем версию
dataset.upload()
dataset.finalize()

print(f"✅ ClearML Dataset создан!")
print(f"   ID: {dataset.id}")
print(f"   Имя: {dataset.name}")
