import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime, timedelta
from typing import List, Dict
from clearml import Model
import pickle

class WeatherPredictor:
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.load_model()

    def load_model(self):
        """Загружает модель из ClearML Model Registry"""
        print("Загрузка модели из ClearML...")
        
        try:
            model = Model(model_id="1e437ca51e944afdabfb9a7d972fa8b1")
            model_path = model.get_local_copy()
            
            print(f"Модель скачана в: {model_path}")
            
            if os.path.isfile(model_path):
                model_file = model_path
                model_dir = os.path.dirname(model_path)
                print(f"Это файл модели: {model_file}")
            else:
                model_dir = model_path
                print(f"Это папка модели: {model_dir}")
                
                model_file = None
                for file in os.listdir(model_dir):
                    if file.endswith('.cbm') or file.endswith('.pkl') or file.endswith('.joblib'):
                        model_file = os.path.join(model_dir, file)
                        break
                
                if model_file is None:
                    raise FileNotFoundError(f"Не найден файл модели в {model_dir}")
            
            print(f"Директория с моделью: {model_dir}")
            print("Содержимое директории:")
            for item in os.listdir(model_dir):
                print(f"  - {item}")
            
            from catboost import CatBoostRegressor
            self.model = CatBoostRegressor()
            self.model.load_model(model_file)
            print(f"Модель CatBoost загружена из: {model_file}")
            
            feature_file = None
            
            feature_file_exact = os.path.join(model_dir, "a89f14f99c5a978580242bd0c4fb4e62.feature_columns.csv")
            if os.path.exists(feature_file_exact):
                feature_file = feature_file_exact
                print(f"Найден файл feature_columns по точному имени: {feature_file}")
            
            if feature_file is None:
                for file in os.listdir(model_dir):
                    if "feature_columns" in file.lower() and file.endswith('.csv'):
                        feature_file = os.path.join(model_dir, file)
                        print(f"Найден CSV файл feature_columns: {feature_file}")
                        break
            
            if feature_file and os.path.exists(feature_file):
                print(f"Загружаем признаки из CSV файла: {feature_file}")
                
                try:
                    df_features = pd.read_csv(feature_file, header=None)
                    print(f"CSV размер: {df_features.shape}")
                    
                    if df_features.shape[1] == 1:
                        self.feature_columns = df_features.iloc[:, 0].tolist()
                        print(f"Загружено {len(self.feature_columns)} признаков из одного столбца")
                    else:

                        if df_features.shape[1] > 0:
                            self.feature_columns = df_features.iloc[:, 0].tolist()
                            print(f"Загружено {len(self.feature_columns)} признаков из первого столбца")
                        else:
                            self.feature_columns = df_features.columns.tolist()
                            print(f"Загружено {len(self.feature_columns)} признаков из заголовков столбцов")
                    
                    print(f"Пример признаков: {self.feature_columns[:10]}")
                    
                except Exception as csv_error:
                    print(f"Ошибка при чтении CSV: {csv_error}")
                    print("Пробуем прочитать как простой текст...")
                    
                    with open(feature_file, 'r') as f:
                        lines = [line.strip() for line in f.readlines() if line.strip()]
                        self.feature_columns = lines
                        print(f"Загружено {len(self.feature_columns)} признаков из текстового файла")
                        print(f"Пример: {self.feature_columns[:10]}")
                        
            else:
                self.feature_columns = [
                    'day_of_year', 'day_of_week', 'month', 'year', 
                    'day_of_year_sin', 'day_of_year_cos'
                ]
                print(f"Файл feature_columns не найден. Используются {len(self.feature_columns)} признаков по умолчанию")
                
        except Exception as e:
            print(f"Ошибка при загрузке модели: {e}")
            import traceback
            traceback.print_exc()

    def create_features(self, date: pd.Timestamp) -> pd.DataFrame:
        """Создает признаки для даты прогноза"""
        if not self.feature_columns:
            print("ВНИМАНИЕ: Используются признаки по умолчанию")
            self.feature_columns = [
                'day_of_year', 'day_of_week', 'month', 'year', 
                'day_of_year_sin', 'day_of_year_cos'
            ]
        
        features = {}
        features['day_of_year'] = date.dayofyear
        features['day_of_week'] = date.dayofweek
        features['month'] = date.month
        features['year'] = date.year
        features['day_of_year_sin'] = np.sin(2 * np.pi * date.dayofyear / 365)
        features['day_of_year_cos'] = np.cos(2 * np.pi * date.dayofyear / 365)
        
        df = pd.DataFrame([features])

        for col in self.feature_columns:
            if col not in df.columns:
                print(f"Добавляем отсутствующий признак: {col}")
                df[col] = 0
        
        try:
            return df[self.feature_columns]
        except KeyError as e:
            print(f"Ошибка в порядке признаков: {e}")
            print(f"Ожидаемые признаки: {self.feature_columns}")
            print(f"Фактические признаки: {list(df.columns)}")
            
            missing = [col for col in self.feature_columns if col not in df.columns]
            for col in missing:
                df[col] = 0
            
            return df[self.feature_columns]

    def predict(self, city: str, dates: List[str]) -> Dict:
        """Основной метод прогноза"""
        predictions = []
        
        for date_str in dates:
            date = pd.to_datetime(date_str)
            
            try:
                features_df = self.create_features(date)
                
                print(f"Признаки для {date_str}:")
                print(features_df.head())
                print(f"Колонки: {list(features_df.columns)}")
                
                if self.model is not None:
                    pred = self.model.predict(features_df)[0]
                    if not np.isfinite(pred):
                        print(f"Получено нечисловое значение: {pred}")
                        pred = 10.0
                else:
                    base_temp = 5 + 10 * np.sin(2 * np.pi * date.dayofyear / 365)
                    pred = float(base_temp)
                
                print(f"Предсказание для {date_str}: {pred}")
                
                predictions.append({
                    "date": date_str,
                    "temp_max_pred": round(float(pred), 1),
                    "ci_lower": round(float(pred) - 2.0, 1),
                    "ci_upper": round(float(pred) + 2.0, 1)
                })
                
            except Exception as e:
                print(f"Ошибка при предсказании для {date_str}: {e}")
                import traceback
                traceback.print_exc()
                predictions.append({
                    "date": date_str,
                    "temp_max_pred": 10.0,
                    "ci_lower": 8.0,
                    "ci_upper": 12.0
                })
        
        return {"city": city, "forecast": predictions}