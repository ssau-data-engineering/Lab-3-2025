from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from clearml import Model
import requests
from datetime import datetime, timedelta
import os


DEFAULT_CITY = "Samara"
DEFAULT_COORDS = {"lat": 53.2001, "lon": 50.15}
PROJECT_NAME = "Weather_Forecast_Project"

app = FastAPI(title="Weather Forecast Service")

MODEL_NAME = "weather_predictor_model"
CITY_COORDS = {
    "Samara": {"lat": 53.2001, "lon": 50.15}
}

model = None

class PredictionRequest(BaseModel):
    city: str
    dates: List[str] # YYYY-MM-DD

class PredictionResponse(BaseModel):
    city: str
    predictions: List[dict] # {date: ..., temperature: ..., variance: ..., lower_bound: ..., upper_bound: ...}

def load_model():
    global model
    try:
        print("Attempting to load model from ClearML Registry...")
        model_obj = Model(project_name=PROJECT_NAME, model_name=MODEL_NAME)
        model_path = model_obj.get_local_copy()
        if not model_path:
             print("Model not found via ClearML or failed to download.")
             if os.path.exists("catboost_model.cbm"):
                 model_path = "catboost_model.cbm"
             else:
                 raise Exception("Model file not found")
        
        print(f"Loading model from {model_path}")
        model = CatBoostRegressor()
        model.load_model(model_path)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        if os.path.exists("catboost_model.cbm"):
             print("Loading local fallback model...")
             model = CatBoostRegressor()
             model.load_model("catboost_model.cbm")
        else:
             print("CRITICAL: No model loaded.")

@app.on_event("startup")
async def startup_event():
    load_model()

def fetch_history(city, lat, lon):
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
    
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ["temperature_2m_mean"],
        "timezone": "auto"
    }
    
    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()
    
    df = pd.DataFrame(data['daily'])
    df['time'] = pd.to_datetime(df['time'])
    df['temperature_2m_mean'] = df['temperature_2m_mean'].astype(float)
        
    return df.sort_values('time')

def prepare_features(df, target_date):
    row = pd.DataFrame({'time': [target_date], 'temperature_2m_mean': [np.nan]})
    row['time'] = pd.to_datetime(row['time'])
    
    temp_df = pd.concat([df, row], ignore_index=True)
    temp_df = temp_df.sort_values('time').reset_index(drop=True)
    
    temp_df['day_of_year'] = temp_df['time'].dt.dayofyear
    temp_df['day_of_week'] = temp_df['time'].dt.dayofweek
    temp_df['month'] = temp_df['time'].dt.month
    
    temp_df['doy_sin'] = np.sin(2 * np.pi * temp_df['day_of_year'] / 365.25)
    temp_df['doy_cos'] = np.cos(2 * np.pi * temp_df['day_of_year'] / 365.25)
    
    TARGET_COL = 'temperature_2m_mean'
    
    for lag in [1, 2, 3, 7, 14]:
        temp_df[f'lag_{lag}'] = temp_df[TARGET_COL].shift(lag)
        
    for window in [7, 14, 30]:
        temp_df[f'rolling_mean_{window}'] = temp_df[TARGET_COL].shift(1).rolling(window=window).mean()
        temp_df[f'rolling_std_{window}'] = temp_df[TARGET_COL].shift(1).rolling(window=window).std()
        
    last_row = temp_df.iloc[[-1]].copy()
    
    feature_columns = [
        'day_of_year', 'day_of_week', 'month', 'doy_sin', 'doy_cos',
    ]
    feature_columns.extend([c for c in last_row.columns if c.startswith('lag_') or c.startswith('rolling_')])
    
    return last_row[feature_columns]

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if request.city not in CITY_COORDS:
        lat, lon = CITY_COORDS[DEFAULT_CITY]["lat"], CITY_COORDS[DEFAULT_CITY]["lon"]
        print(f"City {request.city} not found, using default: {DEFAULT_CITY}")
    else:
        lat, lon = CITY_COORDS[request.city]["lat"], CITY_COORDS[request.city]["lon"]
        
    history_df = fetch_history(request.city, lat, lon)
    
    predictions = []
    
    current_history = history_df.copy()
    
    for date_str in request.dates:
        target_date = pd.to_datetime(date_str)
        
        X = prepare_features(current_history, target_date)
        
        if X.isnull().values.any():
             X = X.fillna(0)
        
        pred_result = model.predict(X)
        
        if isinstance(pred_result[0], (list, np.ndarray)) and len(pred_result[0]) == 2:
            pred_temp = pred_result[0][0]
            pred_var = pred_result[0][1]
            pred_std = np.sqrt(pred_var)
        else:
            pred_temp = pred_result[0]
            pred_std = 0.0
        
        new_row = pd.DataFrame({'time': [target_date], 'temperature_2m_mean': [pred_temp]})
        current_history = pd.concat([current_history, new_row], ignore_index=True)
        
        lower_bound = pred_temp - 1.96 * pred_std
        upper_bound = pred_temp + 1.96 * pred_std
        
        predictions.append({
            "date": date_str,
            "temperature": float(pred_temp),
            "uncertainty": float(pred_std),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound)
        })
        
    return PredictionResponse(city=request.city, predictions=predictions)

@app.get("/health")
def health():
    return {"status": "ok"}

