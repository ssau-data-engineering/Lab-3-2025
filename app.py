# api_service.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
from typing import List
import uvicorn
import os

app = FastAPI(title="Weather Forecast API", version="1.0.0")

# Загрузка модели
def load_model():
    model_files = [
        'best_weather_model_hpo.pkl'
    ]
    
    for model_file in model_files:
        if os.path.exists(model_file):
            try:
                model = joblib.load(model_file)
                print(f"Model loaded: {model_file}")
                return model
            except Exception as e:
                print(f"Error loading {model_file}: {e}")
    
    print("No model found")
    return None

model = load_model()

class ForecastRequest(BaseModel):
    city: str
    dates: List[str]

class ForecastResponse(BaseModel):
    predictions: List[float]
    confidence_intervals: List[dict]
    city: str

def create_features_for_date(date):
    date_obj = datetime.strptime(date, '%Y-%m-%d')
    dayofyear = date_obj.timetuple().tm_yday
    month = date_obj.month
    
    features = {
        'dayofyear': dayofyear,
        'month': month,
        'dayofyear_sin': np.sin(2 * np.pi * dayofyear / 365),
        'dayofyear_cos': np.cos(2 * np.pi * dayofyear / 365)
    }
    return features

@app.post("/predict", response_model=ForecastResponse)
async def predict(request: ForecastRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        predictions = []
        confidence_intervals = []
        
        for date in request.dates:
            features = create_features_for_date(date)
            features_df = pd.DataFrame([features])
            
            pred = model.predict(features_df)[0]
            
            predictions.append(round(pred, 2))
            confidence_intervals.append({
                "lower": round(max(pred - 2.5, -30), 2),
                "upper": round(min(pred + 2.5, 40), 2)
            })
        
        return ForecastResponse(
            predictions=predictions,
            confidence_intervals=confidence_intervals,
            city=request.city
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/")
async def root():
    return {"message": "Weather Forecast API", "status": "running"}

@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.get("/model-info")
async def model_info():
    if model is None:
        return {"error": "Model not loaded"}
    
    return {
        "model_type": type(model).__name__,
        "n_features": model.n_features_in_ if hasattr(model, 'n_features_in_') else "unknown",
        "features": ['dayofyear', 'month', 'dayofyear_sin', 'dayofyear_cos']
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)