from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from app.predictor import WeatherPredictor

app = FastAPI(title="Weather Forecast API")
predictor = WeatherPredictor()

class ForecastRequest(BaseModel):
    city: str
    dates: List[str] 

class ForecastResponse(BaseModel):
    city: str
    forecast: List[dict]

@app.get("/")
def read_root():
    return {"message": "Weather Forecast Service"}

@app.post("/predict", response_model=ForecastResponse)
def predict(request: ForecastRequest):
    """Эндпоинт для прогноза на 7 дней"""
    if len(request.dates) != 7:
        return {"error": "Должно быть ровно 7 дат"}
    return predictor.predict(request.city, request.dates)

@app.get("/health")
def health_check():
    return {"status": "healthy"}