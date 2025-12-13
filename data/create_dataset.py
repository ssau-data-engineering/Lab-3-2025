import pandas as pd
import numpy as np
import requests
import os
from clearml import Dataset
from datetime import datetime

CITY = "Samara"
LAT, LON = 53.2001, 50.15
START_DATE = "2020-01-01"
END_DATE = "2025-12-12"
TARGET = "temperature_2m_max"

print(f"Загружаю данные для {CITY}...")
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": LAT,
    "longitude": LON,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "rain_sum"],
    "timezone": "Europe/Samara"
}

response = requests.get(url, params=params)
print("Status:", response.status_code)
if response.status_code != 200:
    print("Ошибка API:", response.text)
    exit(1)

json_data = response.json()
if "daily" not in json_data:
    print("Ошибка: ключ 'daily' отсутствует. Ответ сервера:", json_data)
    exit(1)

data = json_data["daily"]
print(f"Загружено дней: {len(data['time'])}")

df = pd.DataFrame({
    'date': pd.to_datetime(data['time']),
    'temp_max': data['temperature_2m_max'],
    'temp_min': data['temperature_2m_min'],
    'precipitation': data['precipitation_sum'],
    'rain': data['rain_sum']
})
df.set_index('date', inplace=True)

df['day_of_year'] = df.index.dayofyear
df['day_of_week'] = df.index.dayofweek
df['month'] = df.index.month
df['year'] = df.index.year

df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

for lag in [1, 2, 3, 7]:
    df[f'temp_max_lag_{lag}'] = df['temp_max'].shift(lag)

df['temp_max_rolling_7'] = df['temp_max'].rolling(window=7).mean().shift(1)

df.dropna(inplace=True)

print(f"Датасет создан. Форма: {df.shape}")

try:
    dataset = Dataset.create(
        dataset_name=f"{CITY}_Weather",
        dataset_project="Weather_Forecast"
    )
    
    import tempfile
    temp_dir = tempfile.mkdtemp()
    csv_path = os.path.join(temp_dir, "weather_data.csv")
    df.to_csv(csv_path)
    
    dataset.add_files(csv_path)
    
    dataset.set_description(
        f"Historical weather data for {CITY} from {START_DATE} to {END_DATE}. "
        f"Target: {TARGET}. Shape: {df.shape}. Created: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    )
    
    dataset.finalize(auto_upload=True)
    print(f"Датасет успешно создан!")
    print(f"ID: {dataset.id}")
    print(f"Страница: http://localhost:8080/projects/Weather_Forecast/datasets/{dataset.id}")
    
    import shutil
    shutil.rmtree(temp_dir)
    
except Exception as e:
    print(f"Ошибка: {e}")