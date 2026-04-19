import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_ar1_data(n_points=100, phi=0.7, sigma=1.0, seed=42):
    np.random.seed(seed)
    y = np.zeros(n_points)
    errors = np.random.normal(0, sigma, n_points)
    
    for t in range(1, n_points):
        y[t] = phi * y[t-1] + errors[t]
    
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(n_points)]
    
    df = pd.DataFrame({
        'Date': dates,
        'Value': y
    })
    return df

if __name__ == "__main__":
    df = generate_ar1_data()
    df.to_csv('example_data.csv', index=False)
    print("example_data.csv created successfully.")
