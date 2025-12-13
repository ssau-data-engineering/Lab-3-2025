import requests
import pandas as pd
from datetime import datetime, date, timedelta
import time
from clearml import Dataset
from src.config import PROJECT_NAME, DATASET_NAME, GEOLOC, TARGET_COL


def fetch_archive_by_chunks(latitude, longitude, start_date, end_date,
                            daily_params="temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum",
                            timezone="Europe/Moscow",
                            years_chunk=3,
                            pause_seconds=1,
                            safe_end_days_delta=2,
                            request_timeout=60):
    today = date.today()
    safe_end = today - timedelta(days=safe_end_days_delta)
    req_end = date.fromisoformat(end_date)
    end = min(req_end, safe_end)
    start = date.fromisoformat(start_date)

    if start > end:
        return pd.DataFrame()

    parts = []
    cur = start

    while cur <= end:
        chunk_end_year = min(end.year, cur.year + years_chunk - 1)
        chunk_end = date(chunk_end_year, 12, 31)
        if chunk_end > end:
            chunk_end = end

        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={latitude}&longitude={longitude}"
            f"&start_date={cur.isoformat()}&end_date={chunk_end.isoformat()}"
            f"&daily={daily_params}&timezone={timezone}"
        )
        print(f"[fetch] Requesting {cur.isoformat()} -> {chunk_end.isoformat()} for {latitude},{longitude}")

        r = requests.get(url, timeout=request_timeout)
        try:
            r.raise_for_status()
        except requests.HTTPError as exc:
            print(f"Error fetching chunk {cur}..{chunk_end}: status={r.status_code} body={r.text}")
            raise

        data = r.json()
        if 'daily' in data and 'time' in data['daily']:
            df = pd.DataFrame(data['daily'])
            parts.append(df)
        else:
            print(f"Warning: no daily data for chunk {cur}..{chunk_end}: {data}")

        time.sleep(pause_seconds)
        cur = chunk_end + timedelta(days=1)

    if parts:
        full = pd.concat(parts, ignore_index=True)
        if 'time' in full.columns:
            full['time'] = pd.to_datetime(full['time'])
        return full
    return pd.DataFrame()


def fetch_data():
    dataset = Dataset.create(
        dataset_name=DATASET_NAME,
        dataset_project=PROJECT_NAME,
        dataset_version="1.0.0"
    )

    start_date = "2020-01-01"
    end_date = datetime.now().strftime("%Y-%m-%d")
    daily_vars = [TARGET_COL, "temperature_2m_min", "temperature_2m_mean", "precipitation_sum"]
    daily_params = ",".join(daily_vars)

    files_to_upload = []

    for city, coords in GEOLOC.items():
        print(f"Fetching data for {city}...")
        try:
            df = fetch_archive_by_chunks(
                latitude=coords["lat"],
                longitude=coords["lon"],
                start_date=start_date,
                end_date=end_date,
                daily_params=daily_params,
                timezone="Europe/Moscow",
                years_chunk=3,  
                pause_seconds=1,
                safe_end_days_delta=2,
                request_timeout=60,
            )

            if df.empty:
                print(f"No data returned for {city}")
                continue

            if 'time' in df.columns:
                df.rename(columns={'time': 'date'}, inplace=True)
            filename = f"{city.lower().replace(' ', '_')}_weather.csv"
            df.to_csv(filename, index=False)

            dataset.add_files(filename)
            files_to_upload.append(filename)
            print(f"Saved {len(df)} rows to {filename}")

        except Exception as e:
            print(f"Error fetching {city}: {e}")

    if files_to_upload:
        print("Uploading files to ClearML dataset...")
        dataset.upload()
        dataset.finalize()
        print(f"Dataset created successfully. ID: {dataset.id}")
    else:
        print("No data fetched.")


if __name__ == "__main__":
    fetch_data()


