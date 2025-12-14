from clearml import StorageManager, Dataset
import requests
import pandas as pd
from datetime import date, timedelta


LAT = 53.1959
LON = 50.1008

end_date = date.today()
start_date = end_date - timedelta(days=365*3)

start = start_date.strftime("%Y-%m-%d")
end = end_date.strftime("%Y-%m-%d")

url = (
    "https://archive-api.open-meteo.com/v1/archive?"
    f"latitude={LAT}&longitude={LON}"
    f"&start_date={start}&end_date={end}"
    "&hourly=temperature_2m,relativehumidity_2m,pressure_msl,windspeed_10m,precipitation"
)

response = requests.get(url)
data = response.json()

df = pd.DataFrame(data["hourly"])
df["time"] = pd.to_datetime(df["time"])

csv_path = "samara_openmeteo_3years.csv"
df.to_csv(csv_path, index=False)

print(f"Saved: {csv_path}")

dataset = Dataset.create(
    dataset_project="WeatherData",
    dataset_name="Samara_OpenMeteo_3Years"
)

dataset.add_files(path=csv_path)

dataset.upload()
dataset.finalize()

print("Dataset uploaded and finalized.")
