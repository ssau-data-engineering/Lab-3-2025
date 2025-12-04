import os
from clearml import Dataset

PROJECT_NAME = 'Weather_Forecast_Project'
DATASET_NAME = 'Samara_Weather_Historical'
DATA_PATH = 'data/samara_weather.csv'

print("Создание/обновление ClearML Dataset...")
dataset = Dataset.create(
    dataset_name=DATASET_NAME,
    dataset_project=PROJECT_NAME, 
    dataset_tags=['raw', 'samara', 'temp_max']
)

dataset.add_files(path=DATA_PATH)

print(f"Загрузка файла {os.path.basename(DATA_PATH)} на Fileserver...")
dataset.upload() 

dataset.finalize() 

print(f"ClearML Dataset '{DATASET_NAME}' успешно зарегистрирован и загружен.")
print(f"Dataset ID: {dataset.id}")