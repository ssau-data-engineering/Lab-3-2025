import os
import sys
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
import joblib

# Добавляем текущую папку в PATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(title="Seattle Weather Forecast API")

# Загрузка модели при старте
MODEL_PATH = "model_temp_max.pkl"

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Модель не найдена: {os.path.abspath(MODEL_PATH)}")

model = joblib.load(MODEL_PATH)
print("Модель загружена локально")


def create_features_for_date(date: pd.Timestamp, last_known: dict):
    dow = date.dayofweek
    doy = date.dayofyear
    month = date.month

    return {
        "dow": dow,
        "doy": doy,
        "month": month,
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "dow_sin": np.sin(2 * np.pi * dow / 7),
        "dow_cos": np.cos(2 * np.pi * dow / 7),
        "temp_max_lag_1": last_known["temp_max"],
        "temp_max_lag_2": last_known.get("temp_max_lag_1", last_known["temp_max"]),
        "temp_max_lag_3": last_known.get("temp_max_lag_2", last_known["temp_max"]),
        "temp_max_lag_4": last_known.get("temp_max_lag_3", last_known["temp_max"]),
        "temp_max_lag_5": last_known.get("temp_max_lag_4", last_known["temp_max"]),
        "temp_max_lag_6": last_known.get("temp_max_lag_5", last_known["temp_max"]),
        "temp_max_lag_7": last_known.get("temp_max_lag_6", last_known["temp_max"]),
        "temp_max_rolling_7": last_known["temp_max"],
    }


class PredictionRequest(BaseModel):
    city: str
    dates: List[str]


@app.post("/predict")
def predict(request: PredictionRequest):
    if len(request.dates) != 7:
        raise HTTPException(status_code=400, detail="Требуется ровно 7 дат")

    if request.city.lower() not in ["seattle", "сиэтл"]:
        raise HTTPException(
            status_code=400, detail="Поддерживается только Seattle")

    try:
        dates = [pd.to_datetime(d) for d in request.dates]
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Неверный формат даты: {e}")

    last_known = {"temp_max": 15.0}

    predictions = []
    current = last_known.copy()

    for date in dates:
        features = create_features_for_date(date, current)
        X = pd.DataFrame([features])
        pred = model.predict(X)[0]

        # Доверительный интервал: ±2.8°C (на основе MAE из обучения)
        ci = [round(pred - 2.8, 2), round(pred + 2.8, 2)]

        predictions.append({
            "date": date.strftime("%Y-%m-%d"),
            "temp_max": round(float(pred), 2),
            "confidence_interval": ci
        })

        # Обновляем состояние для рекурсивного прогноза
        current["temp_max_lag_6"] = current.get(
            "temp_max_lag_5", current["temp_max"])
        current["temp_max_lag_5"] = current.get(
            "temp_max_lag_4", current["temp_max"])
        current["temp_max_lag_4"] = current.get(
            "temp_max_lag_3", current["temp_max"])
        current["temp_max_lag_3"] = current.get(
            "temp_max_lag_2", current["temp_max"])
        current["temp_max_lag_2"] = current.get(
            "temp_max_lag_1", current["temp_max"])
        current["temp_max_lag_1"] = current["temp_max"]
        current["temp_max"] = pred

    return {"city": request.city, "forecast": predictions}
