import requests
import pandas as pd
import consts

def fetch_dataset():
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": consts.LATITUDE,
        "longitude": consts.LONGITUDE,
        "start_date": consts.START_DATE,
        "end_date": consts.END_DATE,
        "daily": consts.PARAMS,
        "timezone": "auto"
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()
    return data

def main():
    data = fetch_dataset()

    daily_data = data['daily']
    df = pd.DataFrame(daily_data)
    df['time'] = pd.to_datetime(df['time'])
    df['city'] = consts.CITY_NAME

    print(f"Fetched {len(df)} records.")
    print(df.head())
    
    filename = consts.FILE_NAME
    df.to_csv(filename, index=False)

if __name__ == "__main__":
    main()