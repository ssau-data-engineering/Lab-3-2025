import pandas as pd


def check_data_quality(df):
    missing_values = df.isnull().sum().sum()
    duplicates = df.duplicated().sum()
    return {
        'missing_values': missing_values,
        'duplicates': duplicates,
        'shape': df.shape
    }


def clean_data(df):
    df = df.dropna()
    return df
