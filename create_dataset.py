import pandas as pd
import numpy as np
from clearml import Dataset
from datetime import datetime, timedelta
import requests
import os

def create_weather_dataset():
    # Open-Meteo API
    cities = {
        'samara': {'lat': 53.1951, 'lon': 50.1010}
    }
    
    all_data = []
    
    for city, coords in cities.items():
        print(f"Получаем данные для {city}...")
        
        # Получаем исторические данные за последние 3 года
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=3*365)
        
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            'latitude': coords['lat'],
            'longitude': coords['lon'],
            'start_date': start_date.strftime('%Y-%m-%d'),
            'end_date': end_date.strftime('%Y-%m-%d'),
            'daily': 'temperature_2m_max,temperature_2m_min,precipitation_sum',
            'timezone': 'Europe/London'
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            df_city = pd.DataFrame({
                'date': data['daily']['time'],
                'city': city,
                'temp_max': data['daily']['temperature_2m_max'],
                'temp_min': data['daily']['temperature_2m_min'],
                'precipitation': data['daily']['precipitation_sum']
            })
            all_data.append(df_city)
            print(f"{city}: {len(df_city)} записей")
            
        except Exception as e:
            print(f"Ошибка для {city}: {e}")
            # Создаем демо данные если API не работает
            dates = pd.date_range(start='2020-01-01', end=end_date, freq='D')
            demo_data = {
                'date': dates,
                'city': city,
                'temp_max': np.random.normal(15, 10, len(dates)),
                'temp_min': np.random.normal(5, 8, len(dates)),
                'precipitation': np.random.exponential(2, len(dates))
            }
            df_city = pd.DataFrame(demo_data)
            all_data.append(df_city)
            print(f"Созданы демо данные для {city}: {len(df_city)} записей")
    
    df = pd.concat(all_data, ignore_index=True)
    
    # Сначала сохраняем файл
    df.to_csv("weather_data.csv", index=False)
    print(f"Файл сохранен: weather_data.csv ({len(df)} записей)")
    
    # Проверяем что файл существует
    if not os.path.exists("weather_data.csv"):
        raise FileNotFoundError("Файл weather_data.csv не создан!")
    
    # Создаем ClearML Dataset
    dataset = Dataset.create(
        dataset_name="Weather_Forecast_Data",
        dataset_project="Weather_Forecast_Lab3"
    )
    
    # Теперь добавляем файл в датасет
    dataset.add_files("weather_data.csv")
    print("Файл добавлен в датасет")
    
    # Добавляем описание
    dataset.set_description(f"""
    Weather Forecast Dataset for Lab 3
    - Cities: {list(cities.keys())}
    - Period: {start_date} to {end_date}
    - Total records: {len(df)}
    - Features: date, city, temp_max, temp_min, precipitation
    """)
    
    # Финаализируем датасет
    dataset.finalize(auto_upload=True)
    print('Датасет создан и загружен в ClearML!')
    
    return dataset

if __name__ == "__main__":
    create_weather_dataset()