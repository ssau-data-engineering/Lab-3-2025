import os
import joblib
import pandas as pd
import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime, timedelta
from features import create_features

app = FastAPI()
model = None
LOCAL_MODEL = "/app/model.pkl"

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(LOCAL_MODEL):
        try:
            model = joblib.load(LOCAL_MODEL)
            print(f"Loaded local model: {LOCAL_MODEL}")
        except Exception as e:
            print(f"Failed loading model {LOCAL_MODEL}: {e}")
    else:
        print(f"Local model not found at {LOCAL_MODEL} — prediction endpoint will return 500 until model is provided.")

class PredictRequest(BaseModel):
    city: str
    days: int = 7

def get_recent_history(lat=55.75, lon=37.61, days=30):
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    end_date = datetime.now().strftime("%Y-%m-%d")
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start_date, "end_date": end_date,
        "daily": "temperature_2m_max", "timezone": "Europe/Moscow"
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if 'daily' not in data or 'time' not in data['daily']:
        raise ValueError("No daily data returned from weather API")
    df = pd.DataFrame(data['daily'])
    df.rename(columns={'time': 'date', 'temperature_2m_max': 'temperature'}, inplace=True)
    df['date'] = pd.to_datetime(df['date'])
    return df

@app.post("/predict")
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        history = get_recent_history()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch history: {e}")

    current_df = history.copy()
    last_date = current_df['date'].iloc[-1]
    forecasts = []

    for i in range(1, req.days + 1):
        next_date = last_date + timedelta(days=i)
        row = pd.DataFrame({'date': [next_date]})
        temp_df = pd.concat([current_df, row], ignore_index=True)
        df_feat = create_features(temp_df, 'temperature')

        X_pred = df_feat.iloc[[-1]].drop(columns=['date', 'temperature'], errors='ignore')

        pred = model.predict(X_pred)[0]
        forecasts.append({"date": next_date.strftime("%Y-%m-%d"), "temperature": round(float(pred), 2)})
        current_df = pd.concat([current_df, pd.DataFrame({'date': [next_date], 'temperature': [pred]})], ignore_index=True)

    return {"city": req.city, "forecast": forecasts}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
