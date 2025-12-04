from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import joblib
import pandas as pd
import numpy as np
import os

MODEL_PATH = "model.pkl"
TARGET_COL = "temp_avg"  

if not os.path.exists(MODEL_PATH):
    raise RuntimeError("model.pkl not found. Train the model first.")

model = joblib.load(MODEL_PATH)

def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["doy"] = df["date"].dt.dayofyear
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    return df

app = FastAPI(title="Samara Weather Forecast")

class PredictionRequest(BaseModel):
    city: str
    dates: List[str]  

class PredictionResponseItem(BaseModel):
    date: str
    prediction: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None

@app.post("/predict", response_model=List[PredictionResponseItem])
def predict(request: PredictionRequest):
    # Валидация дат
    if len(request.dates) != 7:
        raise HTTPException(400, "Exactly 7 dates required.")
    try:
        date_objs = [pd.to_datetime(d) for d in request.dates]
    except Exception as e:
        raise HTTPException(400, f"Invalid date format: {e}")

    # Подготовка данных для прогноза
    future_df = pd.DataFrame({"date": date_objs})
    future_df = _add_calendar_features(future_df)

    feature_cols = ["doy_sin", "doy_cos", "dow_sin", "dow_cos", "month"]
    X = future_df[feature_cols]
    preds = model.predict(X)

    # Формируем ответ 
    results = []
    for i, (date_str, pred) in enumerate(zip(request.dates, preds)):
        results.append({
            "date": date_str,
            "prediction": float(pred),
            "lower_bound": float(pred * 0.95),
            "upper_bound": float(pred * 1.05)
        })

    return results