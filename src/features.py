import pandas as pd
import numpy as np

def create_features(df: pd.DataFrame, target_col: str = 'temperature') -> pd.DataFrame:
    df = df.copy()
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df['day_of_year'] = df['date'].dt.dayofyear
        df['day_of_week'] = df['date'].dt.dayofweek
    
    df['sin_doy'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['cos_doy'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    
    if target_col in df.columns:
        for lag in [1, 2, 3, 7, 14]:
            df[f'lag_{lag}'] = df[target_col].shift(lag)

        df['rolling_mean_7'] = df[target_col].shift(1).rolling(7).mean()
        df['rolling_std_7'] = df[target_col].shift(1).rolling(7).std()
        
    return df