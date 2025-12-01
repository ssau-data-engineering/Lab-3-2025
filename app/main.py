from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from datetime import datetime, timedelta
import requests
import json

app = FastAPI(title="Weather Forecast Service with Lags")


model = CatBoostRegressor()
model.load_model("best_model.cbm")


try:
    with open("model_metadata.json", "r") as f:
        meta = json.load(f)
        CONFIDENCE_MARGIN = meta.get("margin_95", 2.0)
except FileNotFoundError:
    CONFIDENCE_MARGIN = 2.0


class ForecastRequest(BaseModel):
    city: str
    dates: List[str]


LAT = 53.2
LON = 50.15

def get_recent_history():

    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=14)).strftime('%Y-%m-%d')
    
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "temperature_2m_max",
        "timezone": "Europe/Samara"
    }
    r = requests.get(url, params=params).json()
    
    if 'daily' not in r:
        return []

    return r['daily']['temperature_2m_max']

def create_features_single_row(date, history_temps):
    row = {}
    dt = pd.to_datetime(date)
    

    day_of_year = dt.dayofyear
    row['day_of_year'] = day_of_year
    row['month'] = dt.month
    row['dow'] = dt.dayofweek
    
    for k in range(1, 6):
        row[f'sin{k}'] = np.sin(2 * np.pi * k * day_of_year/365.0)
        row[f'cos{k}'] = np.cos(2 * np.pi * k * day_of_year/365.0)
    

    if len(history_temps) >= 7:
        row['lag_1'] = history_temps[-1]
        row['lag_2'] = history_temps[-2]
        row['lag_3'] = history_temps[-3]
        row['lag_7'] = history_temps[-7]
        row['rolling_mean_7'] = np.mean(history_temps[-7:])
    else:
        row['lag_1'] = 0
        row['lag_2'] = 0
        row['lag_3'] = 0
        row['lag_7'] = 0
        row['rolling_mean_7'] = 0
    
    return pd.DataFrame([row])

@app.post("/predict")
def predict_weather(request: ForecastRequest):
    try:
        history_temps = get_recent_history()
        temp_history_for_loop = [t for t in history_temps if t is not None]
    except Exception as e:
        return {"error": f"Failed to fetch history: {str(e)}"}

    result = []
    
    for date in request.dates:
        features_df = create_features_single_row(date, temp_history_for_loop)
        
        pred = float(model.predict(features_df)[0])
        

        temp_history_for_loop.append(pred)
        
        result.append({
            "date": date,
            "pred": round(pred, 1),
            "lower": round(pred - CONFIDENCE_MARGIN, 1),
            "upper": round(pred + CONFIDENCE_MARGIN, 1)
        })
    
    return {"city": request.city, "forecast": result}