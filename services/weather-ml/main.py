from fastapi import FastAPI, UploadFile, File, HTTPException, Body, Form
from fastapi.responses import FileResponse

from pydantic import BaseModel

import pandas as pd
import numpy as np

from typing import List, Optional
import datetime

from joblib import load

import os


app = FastAPI()

class PredictionRequest(BaseModel):
    city: str
    dates: List[str]

class PredictionResponse(BaseModel):
    predictions: List[float]
    confidence_intervals: List[dict]

model_path = os.environ.get("MODEL_PATH", "")
history_path = os.environ.get("HISTORY_PATH", "")

model = load(model_path)

history_df = pd.read_csv(
    history_path,
    parse_dates=["time"],
    index_col="time"
)

history_df.rename(columns={"temperature_2m": "temperature"}, inplace=True)

available_cities = ["Samara"]

LAGS = 14
ROLLING_WINDOWS = [7, 14]


def add_time_features(df):
    df["dow"] = df.index.dayofweek
    df["doy"] = df.index.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * df["doy"] / 365)
    df["cos_doy"] = np.cos(2 * np.pi * df["doy"] / 365)
    return df

def add_lags(df):
    for i in range(1, LAGS + 1):
        df[f"lag_{i}"] = df["temperature"].shift(i)
    return df

def add_rolling(df):
    for w in ROLLING_WINDOWS:
        df[f"roll_mean_{w}"] = df["temperature"].rolling(w).mean()
        df[f"roll_std_{w}"] = df["temperature"].rolling(w).std()
    return df

def forecast_7_days(dates: List[str]):
    df = history_df.copy()

    preds = []
    ci = []

    FEATURES = model.feature_names_in_

    residual_std = np.std(
        df["temperature"].iloc[-365:] -
        model.predict(
            add_rolling(
                add_lags(
                    add_time_features(df)
                )
            )
            .dropna()[FEATURES]
            .iloc[-365:]
        )
    )

    EXOG_COLS = [
        c for c in df.columns
        if c != "temperature"
        and not c.startswith("temperature_lag")
        and not c.startswith("roll_")
    ]

    for day in dates:
        current_date = pd.to_datetime(day)
        prev_year_date = current_date - pd.DateOffset(years=1)

        df.loc[current_date, "temperature"] = df.loc[prev_year_date, "temperature"]

        if prev_year_date in df.index:
            df.loc[current_date, EXOG_COLS] = df.loc[prev_year_date, EXOG_COLS]
        else:
            df.loc[current_date, EXOG_COLS] = df[EXOG_COLS].iloc[-365]

        temp_df = add_time_features(df)
        temp_df = add_lags(temp_df)
        temp_df = add_rolling(temp_df)

        X = temp_df.iloc[[-1]][FEATURES]

        pred = model.predict(X)[0]

        lower = pred - 1.96 * residual_std
        upper = pred + 1.96 * residual_std

        df.loc[current_date, "temperature"] = pred

        preds.append(pred)
        ci.append({"lower": lower, "upper": upper})

    return preds, ci


@app.post("/predict", response_model=PredictionResponse)
async def predict(data: PredictionRequest = Body(...)):
    if data.city not in available_cities:
        raise HTTPException(status_code=404, detail=f"City '{data.city}' is not available!")

    try:
        preds, ci = forecast_7_days(data.dates)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ERROR: {e}")

    return PredictionResponse(
        predictions=preds,
        confidence_intervals=ci
    )