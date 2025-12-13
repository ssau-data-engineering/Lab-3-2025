import pandas as pd
import numpy as np
from datetime import datetime
from clearml import Model
import lightgbm as lgb
import os
import requests

class WeatherForecaster:
    def __init__(self):
        print("🔍 Ищем модель в ClearML...")
        
        # 1. Поиск модели
        found_models = Model.query_models(
            project_name="Lab3_Weather_Forecast",
            model_name="Samara_Weather_BEST_HPO",
            max_results=1
        )
        
        if not found_models:
            print("⚠️ HPO модель не найдена. Ищем базовую...")
            found_models = Model.query_models(
                project_name="Lab3_Weather_Forecast",
                model_name="Samara_Temp_Forecaster",
                max_results=1
            )

        if not found_models:
            print("⚠️ Модель в ClearML не найдена. Используем fallback имя.")
            self.model_name = "Local_Fallback"
        else:
            self.model_obj = found_models[0]
            self.model_name = self.model_obj.name
            print(f"✅ В ClearML найдена запись: {self.model_name}")

        # 2. Загрузка из локального файла
        local_override_path = "lgb_model.txt"
        
        if os.path.exists(local_override_path):
            print(f"📦 Найден локальный файл: {local_override_path}")
            try:
                with open(local_override_path, "r", encoding="utf-8") as f:
                    model_content = f.read()
                # Удаляем Windows-символы
                model_content = model_content.replace("\r\n", "\n")
                
                self.model = lgb.Booster(model_str=model_content)
                print("✅ Модель успешно загружена!")
            except Exception as e:
                print(f"❌ Ошибка загрузки: {e}")
                raise e
        else:
            raise ValueError("❌ Файл lgb_model.txt не найден в папке app/!")

        self.features = self.model.feature_name()
        print(f"📋 Модель ожидает {len(self.features)} признаков: {self.features}")

    def predict(self, city: str, start_date: str):
        try:
            start = datetime.strptime(start_date, "%Y-%m-%d")
        except ValueError:
            start = datetime.now()

        forecast_dates = [start + pd.Timedelta(days=i) for i in range(7)]
        result = []
        
        print(f"🔮 Прогноз для {city} на 7 дней...")
        
        for date in forecast_dates:
            row = pd.DataFrame([np.zeros(len(self.features))], columns=self.features)
            
            # Базовые значения
            day_of_year = date.timetuple().tm_yday
            day_of_week = date.weekday()
            month = date.month

            for col in self.features:
                if col == "day_of_year":
                    row[col] = day_of_year
                elif col == "day_of_week":
                    row[col] = day_of_week
                elif col == "month":
                    row[col] = month
                elif "sin" in col or "cos" in col:
                    val = 0
                    period = 1
                    if "day_of_year" in col:
                        val = day_of_year
                        period = 365
                    elif "day_of_week" in col:
                        val = day_of_week
                        period = 7
                    elif "month" in col:
                        val = month
                        period = 12
                    
                    if "sin" in col:
                        row[col] = np.sin(2 * np.pi * val / period)
                    elif "cos" in col:
                        row[col] = np.cos(2 * np.pi * val / period)
                else:
                    row[col] = 20.0

            # Предсказание
            pred = self.model.predict(row)[0]
            
            result.append({
                "date": date.strftime("%Y-%m-%d"),
                "temp_max_pred": round(float(pred), 1),
                "ci_lower": round(float(pred - 2.0), 1),
                "ci_upper": round(float(pred + 2.0), 1)
            })

        return {
            "city": city,
            "model": self.model_name,
            "forecast": result
        }