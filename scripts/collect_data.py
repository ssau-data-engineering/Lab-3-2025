import pandas as pd
import requests
import os
from datetime import date, timedelta

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

LATITUDE = 53.20
LONGITUDE = 50.15

START_DATE = '2022-12-01'
END_DATE = (date.today() - timedelta(days=1)).strftime('%Y-%m-%d') 

OUTPUT_DIR = 'data'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'samara_weather.csv')

DAILY_VARIABLES = "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,rain_sum" 

def fetch_historical_data():
    params = {
        'latitude': LATITUDE,
        'longitude': LONGITUDE,
        'start_date': START_DATE,
        'end_date': END_DATE,
        'daily': DAILY_VARIABLES,
        'timezone': 'Europe/Moscow'
    }
    
    try:
        response = requests.get(BASE_URL, params=params)
        response.raise_for_status()
        data = response.json()
        
        if 'daily' not in data:
            print("Ошибка: API не вернул секцию 'daily'. Проверьте параметры.")
            return None
        
        df = pd.DataFrame(data['daily'])
        
        print(f"✅ Успешно получено {len(df)} записей.")
        return df
        
    except requests.exceptions.RequestException as e:
        print(f"Ошибка API запроса: {e}")
        return None

def preprocess_and_save(df):
    df = df.rename(columns={
        'time': 'date',
        'temperature_2m_max': 'temp_max', 
        'temperature_2m_min': 'temp_min',
        'temperature_2m_mean': 'temp_avg',
        'precipitation_sum': 'precipitation_sum',
        'rain_sum': 'rain_sum', 
    })
    
    df['rain_probability'] = (df['rain_sum'] > 0).astype(int) 

    df = df[['date', 'temp_max', 'temp_min', 'temp_avg', 'precipitation_sum', 'rain_probability']]
    
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by='date').reset_index(drop=True)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nДанные сохранены в {OUTPUT_FILE} (строк: {len(df)})")

if __name__ == '__main__':
    historical_df = fetch_historical_data()
    
    if historical_df is not None and not historical_df.empty:
        preprocess_and_save(historical_df)
    else:
        print("Не удалось собрать данные. Запуск ClearML Dataset невозможен.")