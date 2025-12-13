import pandas as pd
import numpy as np
from clearml import Task, Dataset
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import os

PROJECT_NAME = "Weather_Forecast_Project"
TASK_NAME = "Train_Model_Base"
DATASET_NAME = "Samara_Weather_History"
TARGET_COL = "temperature_2m_mean"
FORECAST_HORIZON = 7

def create_features(df):
    df = df.copy()
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time')
    
    df['day_of_year'] = df['time'].dt.dayofyear
    df['day_of_week'] = df['time'].dt.dayofweek
    df['month'] = df['time'].dt.month
    
    df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
    df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
    
    for lag in [1, 2, 3, 7, 14]:
        df[f'lag_{lag}'] = df[TARGET_COL].shift(lag)
        
    for window in [7, 14, 30]:
        df[f'rolling_mean_{window}'] = df[TARGET_COL].shift(1).rolling(window=window).mean()
        df[f'rolling_std_{window}'] = df[TARGET_COL].shift(1).rolling(window=window).std()
        
    df = df.dropna()
    return df

def main():
    task = Task.init(project_name=PROJECT_NAME, task_name=TASK_NAME, task_type=Task.TaskTypes.training)
    
    args = {
        'iterations': 500,
        'depth': 6,
        'learning_rate': 0.1,
        'l2_leaf_reg': 3.0,
        'loss_function': 'RMSEWithUncertainty',
        'posterior_sampling': True,
        'random_seed': 42
    }
    
    args = task.connect(args)
    
    dataset = Dataset.get(dataset_project=PROJECT_NAME, dataset_name=DATASET_NAME)
    dataset_path = dataset.get_local_copy()
    print(f"Dataset downloaded to {dataset_path}")
    
    csv_file = [f for f in os.listdir(dataset_path) if f.endswith('.csv')][0]
    df = pd.read_csv(os.path.join(dataset_path, csv_file))
    
    df_processed = create_features(df)
    
    val_size = 30
    train_df = df_processed.iloc[:-val_size]
    val_df = df_processed.iloc[-val_size:]
    
    feature_columns = [
        'day_of_year', 'day_of_week', 'month', 'doy_sin', 'doy_cos',
    ]
    feature_columns.extend([c for c in df_processed.columns if c.startswith('lag_') or c.startswith('rolling_')])

    X_train = train_df[feature_columns]
    y_train = train_df[TARGET_COL]
    X_val = val_df[feature_columns]
    y_val = val_df[TARGET_COL]
    
    print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}")
    
    model = CatBoostRegressor(
        iterations=args['iterations'],
        depth=args['depth'],
        learning_rate=args['learning_rate'],
        l2_leaf_reg=args['l2_leaf_reg'],
        loss_function=args['loss_function'], 
        posterior_sampling=args.get('posterior_sampling', False),
        random_seed=args['random_seed'],
        verbose=False
    )
    
    model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
    
    val_preds_raw = model.predict(X_val)
    val_preds = val_preds_raw[:, 0]
    
    mae = mean_absolute_error(y_val, val_preds)
    rmse = np.sqrt(mean_squared_error(y_val, val_preds))
    mape = mean_absolute_percentage_error(y_val, val_preds)
    
    print(f"Validation Metrics - MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.4f}")
    
    task.get_logger().report_scalar(title="Metrics", series="MAE", value=mae, iteration=1)
    task.get_logger().report_scalar(title="Metrics", series="RMSE", value=rmse, iteration=1)
    task.get_logger().report_scalar(title="Metrics", series="MAPE", value=mape, iteration=1)
    
    feature_importance = model.get_feature_importance()
    plt.figure(figsize=(10, 6))
    plt.barh(feature_columns, feature_importance)
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    task.get_logger().report_image("Feature Importance", "feature_importance.png", iteration=1, local_path="feature_importance.png")
    
    model_filename = "catboost_model.cbm"
    model.save_model(model_filename)
    
    task.upload_artifact(name="model", artifact_object=model_filename)
    
    print("Task completed.")

if __name__ == "__main__":
    main()
