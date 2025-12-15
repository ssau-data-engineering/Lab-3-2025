from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from clearml import Model
import requests
from datetime import datetime, timedelta
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from weather_forecast.config.settings import PROJECT_NAME, MODEL_NAME, TARGET_COL
from weather_forecast.config.cities_config import CITY_COORDS, DEFAULT_CITY
from weather_forecast.ml.features import prepare_features


model = None


class PredictionRequest(BaseModel):
    city: str
    dates: List[str]


class PredictionResponse(BaseModel):
    city: str
    predictions: List[dict]


def load_model():
    global model
    try:
        print("Attempting to load model from ClearML Registry...")
        model_obj = Model(project_name=PROJECT_NAME, model_name=MODEL_NAME)
        model_path = model_obj.get_local_copy()
        if not model_path:
            raise Exception("Model path not returned from ClearML")
        
        print(f"Loading model from {model_path}")
        model = CatBoostRegressor()
        model.load_model(model_path)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model from ClearML: {e}")
        if os.path.exists("catboost_model.cbm"):
            print("Loading local fallback model...")
            model = CatBoostRegressor()
            model.load_model("catboost_model.cbm")
            print("Fallback model loaded.")
        else:
            raise Exception(f"Could not load model: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Weather Forecast Service", lifespan=lifespan)


def fetch_history(city, lat, lon):
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
    
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": [TARGET_COL],
        "timezone": "auto"
    }
    
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as e:
        raise HTTPException(status_code=503, detail=f"Failed to fetch historical data: {e}")
    
    df = pd.DataFrame(data['daily'])
    df['time'] = pd.to_datetime(df['time'])
    df[TARGET_COL] = df[TARGET_COL].astype(float)
    
    return df.sort_values('time').reset_index(drop=True)


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if request.city not in CITY_COORDS:
        print(f"City {request.city} not found, using default: {DEFAULT_CITY}")
        lat, lon = CITY_COORDS[DEFAULT_CITY]["lat"], CITY_COORDS[DEFAULT_CITY]["lon"]
        city_name = DEFAULT_CITY
    else:
        lat, lon = CITY_COORDS[request.city]["lat"], CITY_COORDS[request.city]["lon"]
        city_name = request.city
    
    try:
        history_df = fetch_history(city_name, lat, lon)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching history: {e}")
    
    predictions = []
    current_history = history_df.copy()
    
    for date_str in request.dates:
        try:
            target_date = pd.to_datetime(date_str)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid date format: {date_str}")
        
        X = prepare_features(current_history, target_date, target_col=TARGET_COL)
        
        if X.isnull().values.any():
            X = X.fillna(0)
        
        try:
            pred_result = model.predict(X)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Prediction error: {e}")
        
        if isinstance(pred_result, np.ndarray) and pred_result.ndim >= 1:
            if isinstance(pred_result[0], (list, np.ndarray)) and len(pred_result[0]) == 2:
                pred_temp = float(pred_result[0][0])
                pred_var = float(pred_result[0][1])
                pred_std = np.sqrt(pred_var)
            else:
                pred_temp = float(pred_result[0])
                pred_std = 0.0
        else:
            pred_temp = float(pred_result)
            pred_std = 0.0
        
        new_row = pd.DataFrame({'time': [target_date], TARGET_COL: [pred_temp]})
        current_history = pd.concat([current_history, new_row], ignore_index=True).sort_values('time').reset_index(drop=True)
        
        lower_bound = pred_temp - 1.96 * pred_std
        upper_bound = pred_temp + 1.96 * pred_std
        
        predictions.append({
            "date": date_str,
            "temperature": pred_temp,
            "uncertainty": float(pred_std),
            "lower_bound": lower_bound,
            "upper_bound": upper_bound
        })
    
    return PredictionResponse(city=city_name, predictions=predictions)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}
