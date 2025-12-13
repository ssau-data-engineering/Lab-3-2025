import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from inference import WeatherForecaster

# 1. Создаем приложение FastAPI
app = FastAPI(
    title="Lab3 Weather Forecast Service",
    description="API for forecasting temperature using LightGBM and ClearML"
)

# 2. Инициализируем модель при старте приложения
try:
    print("⏳ Инициализация модели...")
    forecaster = WeatherForecaster()
    print("✅ Модель успешно загружена!")
except Exception as e:
    print(f"❌ Критическая ошибка при загрузке модели: {e}")
    forecaster = None

# 3. Определяем формат входных данных
class ForecastRequest(BaseModel):
    city: str       # Например: "Moscow"
    start_date: str # Например: "2024-12-08"

# 4. Эндпоинт для прогноза
@app.post("/predict")
def predict_weather(request: ForecastRequest):
    if forecaster is None:
        raise HTTPException(
            status_code=500, 
            detail="Model is not loaded. Check server logs."
        )
    
    try:
        # Вызываем метод predict из класса WeatherForecaster
        result = forecaster.predict(request.city, request.start_date)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# 5. Запуск сервера 
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)