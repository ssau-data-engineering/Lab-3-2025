import requests
import pandas as pd
from weather_forecast.config.data_config import LATITUDE, LONGITUDE, START_DATE, END_DATE, PARAMS, CITY_NAME


def fetch_dataset():
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": PARAMS,
        "timezone": "auto"
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()
    return data


def fetch_and_save_dataset(file_name="weather_history.csv"):
    data = fetch_dataset()
    daily_data = data['daily']
    df = pd.DataFrame(daily_data)
    df['time'] = pd.to_datetime(df['time'])
    df['city'] = CITY_NAME
    
    df.to_csv(file_name, index=False)
    return df
