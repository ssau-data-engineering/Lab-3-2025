import pandas as pd
import requests
from clearml import Dataset, Task

# Настройки
CITY_LAT = 53.2001  # Самара
CITY_LON = 50.15
START_DATE = "2019-01-01"
END_DATE = "2025-11-29"
DATASET_NAME = "Weather_Samara_Hist"
PROJECT_NAME = "Weather_Forecast_Lab3"

def fetch_data():
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": CITY_LAT,
        "longitude": CITY_LON,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": "temperature_2m_max",
        "timezone": "Europe/Samara"
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()
    
    df = pd.DataFrame({
        "date": data["daily"]["time"],
        "temp_max": data["daily"]["temperature_2m_max"]
    })
    df['date'] = pd.to_datetime(df['date'])
    return df

if __name__ == "__main__":

    print("Скачивание данных...")
    df = fetch_data()
    file_path = "weather_history.csv"
    df.to_csv(file_path, index=False)
    print(f"Сохранено записей: {len(df)}")

    print("Создание ClearML Dataset...")
    dataset = Dataset.create(
        dataset_name=DATASET_NAME, 
        dataset_project=PROJECT_NAME
    )
    dataset.add_files(file_path)
    dataset.upload()  # Загрузка на сервер
    dataset.finalize() # Фиксация версии
    
    print(f"Dataset ID: {dataset.id}")