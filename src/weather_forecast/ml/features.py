import pandas as pd
import numpy as np
from weather_forecast.config.settings import TARGET_COL
from weather_forecast.config.feature_config import LAGS, ROLLING_WINDOWS, FEATURE_COLUMNS_BASE


def create_features(df, target_col=TARGET_COL):
    df = df.copy()
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time')
    
    df['day_of_year'] = df['time'].dt.dayofyear
    df['day_of_week'] = df['time'].dt.dayofweek
    df['month'] = df['time'].dt.month
    
    df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
    df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
    
    for lag in LAGS:
        df[f'lag_{lag}'] = df[target_col].shift(lag)
        
    for window in ROLLING_WINDOWS:
        df[f'rolling_mean_{window}'] = df[target_col].shift(1).rolling(window=window).mean()
        df[f'rolling_std_{window}'] = df[target_col].shift(1).rolling(window=window).std()
        
    df = df.dropna()
    return df


def prepare_features(df, target_date, target_col=TARGET_COL):
    row = pd.DataFrame({'time': [target_date], target_col: [np.nan]})
    row['time'] = pd.to_datetime(row['time'])
    
    temp_df = pd.concat([df, row], ignore_index=True)
    temp_df = temp_df.sort_values('time').reset_index(drop=True)
    
    temp_df['day_of_year'] = temp_df['time'].dt.dayofyear
    temp_df['day_of_week'] = temp_df['time'].dt.dayofweek
    temp_df['month'] = temp_df['time'].dt.month
    
    temp_df['doy_sin'] = np.sin(2 * np.pi * temp_df['day_of_year'] / 365.25)
    temp_df['doy_cos'] = np.cos(2 * np.pi * temp_df['day_of_year'] / 365.25)
    
    for lag in LAGS:
        temp_df[f'lag_{lag}'] = temp_df[target_col].shift(lag)
        
    for window in ROLLING_WINDOWS:
        temp_df[f'rolling_mean_{window}'] = temp_df[target_col].shift(1).rolling(window=window).mean()
        temp_df[f'rolling_std_{window}'] = temp_df[target_col].shift(1).rolling(window=window).std()
        
    last_row = temp_df.iloc[[-1]].copy()
    
    feature_columns = FEATURE_COLUMNS_BASE.copy()
    feature_columns.extend([c for c in last_row.columns if c.startswith('lag_') or c.startswith('rolling_')])
    
    return last_row[feature_columns]


def get_feature_columns(df_processed):
    feature_columns = FEATURE_COLUMNS_BASE.copy()
    feature_columns.extend([c for c in df_processed.columns if c.startswith('lag_') or c.startswith('rolling_')])
    return feature_columns
