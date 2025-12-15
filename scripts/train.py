import pandas as pd
import numpy as np
import os
from clearml import Task, Dataset
from catboost import CatBoostRegressor
import matplotlib.pyplot as plt

from weather_forecast.config.settings import PROJECT_NAME, TASK_NAME, DATASET_NAME, TARGET_COL
from weather_forecast.config.model_config import DEFAULT_HYPERPARAMETERS, TRAINING_CONFIG
from weather_forecast.ml.features import create_features, get_feature_columns
from weather_forecast.ml.metrics import calculate_metrics


def main():
    task = Task.init(project_name=PROJECT_NAME, task_name=TASK_NAME, task_type=Task.TaskTypes.training)
    
    args = DEFAULT_HYPERPARAMETERS.copy()
    args = task.connect(args)
    
    try:
        dataset = Dataset.get(dataset_project=PROJECT_NAME, dataset_name=DATASET_NAME)
        dataset_path = dataset.get_local_copy()
        print(f"Dataset downloaded to {dataset_path}")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise
    
    csv_files = [f for f in os.listdir(dataset_path) if f.endswith('.csv')]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in dataset directory: {dataset_path}")
    
    csv_file = csv_files[0]
    df = pd.read_csv(os.path.join(dataset_path, csv_file))
    
    df_processed = create_features(df)
    
    val_size = TRAINING_CONFIG['val_size']
    train_df = df_processed.iloc[:-val_size]
    val_df = df_processed.iloc[-val_size:]
    
    feature_columns = get_feature_columns(df_processed)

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
    
    model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=TRAINING_CONFIG['early_stopping_rounds'])
    
    val_preds_raw = model.predict(X_val)
    
    if isinstance(val_preds_raw, np.ndarray) and val_preds_raw.ndim == 2 and val_preds_raw.shape[1] >= 1:
        val_preds = val_preds_raw[:, 0]
    else:
        val_preds = val_preds_raw.flatten() if val_preds_raw.ndim > 1 else val_preds_raw
    
    metrics = calculate_metrics(y_val, val_preds)
    
    print(f"Validation Metrics - MAE: {metrics['MAE']:.4f}, RMSE: {metrics['RMSE']:.4f}, MAPE: {metrics['MAPE']:.4f}")
    
    task.get_logger().report_scalar(title="Metrics", series="MAE", value=metrics['MAE'], iteration=1)
    task.get_logger().report_scalar(title="Metrics", series="RMSE", value=metrics['RMSE'], iteration=1)
    task.get_logger().report_scalar(title="Metrics", series="MAPE", value=metrics['MAPE'], iteration=1)
    
    feature_importance = model.get_feature_importance()
    plt.figure(figsize=(10, 6))
    plt.barh(feature_columns, feature_importance)
    plt.title("Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.rcParams.update({'font.size': 10})
    plt.savefig("feature_importance.png", dpi=100)
    task.get_logger().report_image("Feature Importance", "feature_importance.png", iteration=1, local_path="feature_importance.png")
    plt.close()
    
    model_filename = "catboost_model.cbm"
    model.save_model(model_filename)
    
    task.upload_artifact(name="model", artifact_object=model_filename)
    
    print("Task completed.")


if __name__ == "__main__":
    main()
