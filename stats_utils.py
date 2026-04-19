import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import acf, pacf

def preprocess_data(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    date_cols = []
    for col in df.columns:
        if col not in numeric_cols:
            try:
                pd.to_datetime(df[col])
                date_cols.append(col)
            except:
                pass
    
    if not numeric_cols:
        raise ValueError("No numeric columns found in the dataset.")
    
    if not date_cols:
        df['Index'] = range(len(df))
        date_col = 'Index'
    else:
        date_col = date_cols[0]
        df[date_col] = pd.to_datetime(df[date_col])
    
    value_col = numeric_cols[0]
    df = df.dropna(subset=[value_col])
    
    return df, date_col, value_col

def compute_basic_stats(series):
    return {
        "Mean": series.mean(),
        "Variance": series.var(),
        "Std Dev": series.std(),
        "Count": len(series)
    }

def compute_acf_pacf(series, nlags=20):
    clean_series = series.dropna()
    n = len(clean_series)
    effective_lags = min(nlags, (n // 2) - 1)
    if effective_lags < 1:
        effective_lags = 1
        
    acf_vals = acf(clean_series, nlags=effective_lags)
    pacf_vals = pacf(clean_series, nlags=effective_lags)
    return acf_vals, pacf_vals, effective_lags
