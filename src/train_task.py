import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os
from clearml import Task, Dataset
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.features import create_features
from src.config import PROJECT_NAME, DATASET_NAME  

def main():
    task = Task.init(project_name=PROJECT_NAME, task_name="Train LGBM")
    
    args = {
        "city": "Москва", 
        "n_estimators": 100,
        "learning_rate": 0.1,
        "num_leaves": 31,
        "test_days": 30
    }
    task.connect(args)
    
    print(f"Searching for dataset: {DATASET_NAME} in project {PROJECT_NAME}")
    dataset = Dataset.get(
        dataset_project=PROJECT_NAME, 
        dataset_name=DATASET_NAME
    )
    dataset_path = dataset.get_local_copy()
    
    file_name = f"{args['city'].lower()}_weather.csv"
    full_path = os.path.join(dataset_path, file_name)
    
    if not os.path.exists(full_path):
        print(f"File {full_path} not found. Listing files in dataset...")
        files = [f for f in os.listdir(dataset_path) if f.endswith('.csv')]
        if files:
            full_path = os.path.join(dataset_path, files[0])
            print(f"Falling back to {full_path}")
        else:
            raise FileNotFoundError("No CSV files found in dataset!")

    df = pd.read_csv(full_path)
    
    target_col = 'temperature'
    if target_col not in df.columns and 'temperature_2m_max' in df.columns:
        df.rename(columns={'temperature_2m_max': 'temperature'}, inplace=True)
    
    df = create_features(df, target_col=target_col)
    df.dropna(inplace=True) 
    
    train = df.iloc[:-args['test_days']]
    test = df.iloc[-args['test_days']:]
    
    features = [c for c in df.columns if c not in ['date', target_col]]
    X_train, y_train = train[features], train[target_col]
    X_test, y_test = test[features], test[target_col]
    
    model = LGBMRegressor(
        n_estimators=args['n_estimators'],
        learning_rate=args['learning_rate'],
        num_leaves=args['num_leaves'],
        random_state=42
    )
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    
    print(f"MAE: {mae}, RMSE: {rmse}")
    task.get_logger().report_scalar("Metrics", "MAE", iteration=1, value=mae)
    task.get_logger().report_scalar("Metrics", "RMSE", iteration=1, value=rmse)
    
    plt.figure(figsize=(10, 5))
    plt.plot(pd.to_datetime(test['date']), y_test, label='Actual')
    plt.plot(pd.to_datetime(test['date']), preds, label='Predicted')
    plt.legend()
    plt.title(f"Forecast MAE: {mae:.2f}")
    task.get_logger().report_matplotlib_figure("Plots", "Forecast", plt)
    
    joblib.dump(model, "model.pkl")
    task.upload_artifact("model", "model.pkl")

if __name__ == "__main__":
    main()