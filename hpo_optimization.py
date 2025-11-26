# hpo_optimization_final.py
import optuna
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import joblib
import json
from clearml import Task, Dataset

def prepare_data():
    """Подготовка данных для HPO"""
    dataset = Dataset.get(
        dataset_project="Weather_Forecast_Lab3", 
        dataset_name="Weather_Forecast_Data"
    )
    dataset_path = dataset.get_local_copy()
    df = pd.read_csv(f"{dataset_path}/weather_data.csv")
    df['date'] = pd.to_datetime(df['date'])
    
    # Простые признаки
    df['dayofyear'] = df['date'].dt.dayofyear
    df['month'] = df['date'].dt.month
    df['dayofyear_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365)
    df['dayofyear_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365)
    
    df = df.dropna()
    
    features = ['dayofyear', 'month', 'dayofyear_sin', 'dayofyear_cos']
    target = 'temp_max'
    
    X = df[features]
    y = df[target]
    
    return X, y, features, target

class HPOCallback:
    """Callback для логирования прогресса HPO в ClearML"""
    def __init__(self, task):
        self.task = task
        self.trial_count = 0
        
    def __call__(self, study, trial):
        self.trial_count += 1
        # Логируем прогресс каждые 2 trial
        if self.trial_count % 2 == 0:
            self.task.get_logger().report_scalar(
                "HPO Progress", 
                "Best MAE", 
                value=study.best_value, 
                iteration=self.trial_count
            )

def run_hpo():
    print("Запуск HPO оптимизации (10 trials)...")
    
    # Создаем одну задачу для всего HPO процесса
    task = Task.init(
        project_name="Weather_Forecast_Lab3",
        task_name="HPO_Complete_Study",
        task_type=Task.TaskTypes.optimizer,
        tags=["lab3", "hpo", "complete"]
    )
    
    # Подготавливаем данные один раз
    X, y, features, target = prepare_data()
    
    def objective(trial):
        # Параметры для оптимизации
        params = {
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 1.0),
        }
        
        # Разделение данных
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Обучение
        model = lgb.LGBMRegressor(**params, random_state=42, verbose=-1)
        model.fit(X_train, y_train)
        
        # Оценка
        val_pred = model.predict(X_val)
        mae = mean_absolute_error(y_val, val_pred)
        
        return mae
    
    # Запускаем Optuna study
    study = optuna.create_study(
        direction='minimize',
        study_name='weather_forecast_hpo_lab3'
    )
    
    # Добавляем callback для логирования прогресса
    callback = HPOCallback(task)
    
    study.optimize(objective, n_trials=10, show_progress_bar=True, callbacks=[callback])
    
    print(f"HPO завершено! Лучший MAE: {study.best_value:.4f}")
    print("Лучшие параметры:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")
    
    # Логируем финальные результаты
    task.get_logger().report_scalar("Final Results", "Best MAE", value=study.best_value, iteration=0)
    
    # Сохраняем детальные результаты HPO
    hpo_results = {
        'best_trial': study.best_trial.number,
        'best_mae': float(study.best_value),
        'best_params': study.best_trial.params,
        'total_trials': len(study.trials),
        'completed_trials': len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
        'all_trials': [
            {
                'number': t.number,
                'value': float(t.value) if t.value else None,
                'params': t.params,
                'state': t.state.name
            }
            for t in study.trials
        ]
    }
    
    task.upload_artifact('hpo_detailed_results', json.dumps(hpo_results, indent=2))
    
    # Логируем историю trials
    for i, trial in enumerate(study.trials):
        if trial.value:
            task.get_logger().report_scalar(
                "Trials History", 
                "MAE", 
                value=float(trial.value), 
                iteration=i
            )
    
    # Обучаем финальную модель на лучших параметрах на всех данных
    print("Обучение финальной модели на лучших параметрах...")
    best_model = lgb.LGBMRegressor(**study.best_trial.params, random_state=42)
    best_model.fit(X, y)
    
    # Сохраняем лучшую модель
    best_model_filename = "best_weather_model_hpo.pkl"
    joblib.dump(best_model, best_model_filename)
    
    # Регистрируем лучшую модель в Model Registry
    from clearml import OutputModel
    output_model = OutputModel(
        task=task,
        name="Weather_Forecast_HPO_Best_Model",
        framework="LightGBM",
        tags=["lab3", "hpo", "best_model", f"mae_{study.best_value:.4f}"]
    )
    output_model.update_weights(weights_filename=best_model_filename)
    
    print("Финальная модель обучена и зарегистрирована!")
    
    # Логируем информацию о features
    task.upload_artifact('model_features', json.dumps({
        'features_used': features,
        'target': target,
        'dataset_size': len(X)
    }))
    
    task.close()
    
    return study

if __name__ == "__main__":
    run_hpo()