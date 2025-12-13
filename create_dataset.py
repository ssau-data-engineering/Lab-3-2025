# scripts/create_dataset.py
import pandas as pd
import numpy as np
from clearml import Dataset
from datetime import datetime, timedelta
import requests

def fetch_historical_weather(lat=53.1959, lon=50.1002, start_date="2020-01-01", end_date="2024-01-01"):
    """
    Получение исторических данных с open-meteo.com
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
        "timezone": "Europe/Samara"
    }
    response = requests.get(url, params=params)
    data = response.json()["daily"]
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"])
    df.set_index("time", inplace=True)
    df.rename(columns={"temperature_2m_max": "temp_max"}, inplace=True)
    return df

def create_features(df):
    """
    Создание признаков: лаги, скользящие средние, календарные признаки
    """
    df = df.copy()
    # Лаги (1, 2, 3, 7 дней назад)
    for lag in [1, 2, 3, 7]:
        df[f"temp_max_lag_{lag}"] = df["temp_max"].shift(lag)
    
    # Скользящее среднее за 7 дней
    df["temp_max_rolling_mean_7"] = df["temp_max"].rolling(window=7).mean().shift(1)
    
    # Календарные признаки
    df["day_of_year"] = df.index.dayofyear
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    
    # Сезонность sin/cos
    df["day_of_year_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["day_of_year_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)
    
    # Целевая переменная на 7 дней вперёд (для обучения)
    df["temp_max_future_7"] = df["temp_max"].shift(-7)
    
    # Удаляем строки с NaN (из-за лагов и будущего значения)
    df.dropna(inplace=True)
    
    return df

if __name__ == "__main__":
    # 1. Получаем данные
    print("Загрузка исторических данных...")
    df = fetch_historical_weather()
    
    # 2. Создаём признаки
    print("Создание признаков...")
    df = create_features(df)
    
    # 3. Создаём ClearML Dataset
    print("Создание ClearML Dataset...")
    dataset = Dataset.create(
        dataset_name="Samara_Weather_2020_2024",
        dataset_project="Lab3_Weather_Forecast",
        dataset_version="1.0"
    )
    
    # Сохраняем данные локально и добавляем в датасет
    df.to_csv("samara_weather_processed.csv")
    dataset.add_files("samara_weather_processed.csv")
    
    # Добавляем описание
    dataset.set_metadata({
        "city": "Samara",
        "target": "temp_max_future_7",
        "features": list(df.columns),
        "period": f"{df.index.min()} - {df.index.max()}",
        "rows": len(df)
    })
    
    # Финализируем и загружаем
    dataset.upload()
    dataset.finalize()
    print(f"Датасет создан: {dataset.id}")