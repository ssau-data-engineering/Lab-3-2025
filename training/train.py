import pandas as pd
import numpy as np
from datetime import datetime
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import os


from clearml import Task, Dataset

task = Task.init(
    project_name="Weather_Forecast",
    task_name="CatBoost_Baseline",
    task_type=Task.TaskTypes.training,
    reuse_last_task_id=False
)


params = {
    'iterations': 1000,
    'learning_rate': 0.03,
    'depth': 6,
    'l2_leaf_reg': 3,
    'random_seed': 42,
    'verbose': 200,
    'early_stopping_rounds': 50
}

task.connect(params)
logger = task.get_logger()

dataset_path = Dataset.get(
    dataset_name="Samara_Weather",
    dataset_project="Weather_Forecast",
    only_completed=True
).get_local_copy()
df = pd.read_csv(f"{dataset_path}/weather_data.csv", index_col='date', parse_dates=True)


df['target'] = df['temp_max'].shift(-1)
df.dropna(inplace=True)

feature_columns = [col for col in df.columns if col not in ['target', 'temp_max', 'temp_min']]
X = df[feature_columns]
y = df['target']

split_idx = int(len(df) * 0.8)
X_train, X_temp = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_temp = y.iloc[:split_idx], y.iloc[split_idx:]

val_idx = int(len(X_temp) * 0.5)
X_val, X_test = X_temp.iloc[:val_idx], X_temp.iloc[val_idx:]
y_val, y_test = y_temp.iloc[:val_idx], y_temp.iloc[val_idx:]

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

model = CatBoostRegressor(**params)
model.fit(
    X_train, y_train,
    eval_set=(X_val, y_val),
    use_best_model=True,
    plot=False
)

for set_name, X_set, y_set in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
    pred = model.predict(X_set)
    mae = mean_absolute_error(y_set, pred)
    rmse = np.sqrt(mean_squared_error(y_set, pred))

    print(f"{set_name} MAE: {mae:.2f}, RMSE: {rmse:.2f}")

    logger.report_scalar(title=f"{set_name} MAE", series=f"{set_name} MAE", value=mae, iteration=0)
    logger.report_scalar(title=f"{set_name} RMSE", series=f"{set_name} RMSE", value=rmse, iteration=0)

feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

logger.report_table(
    title="Feature Importance",
    series="Importance",
    table_plot=feature_importance
)

model.save_model("catboost_model.cbm")
pd.Series(feature_columns).to_csv("feature_columns.csv", index=False)

task.upload_artifact("model", artifact_object="catboost_model.cbm")
task.upload_artifact("feature_columns", artifact_object="feature_columns.csv")
task.upload_artifact("config", artifact_object=params)

print("Обучение завершено. Задача ClearML:", task.id)