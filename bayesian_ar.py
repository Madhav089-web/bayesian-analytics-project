import numpy as np
from scipy import stats

def compute_posterior(data, mu_0, tau_0_sq, sigma_sq):
    y = data.values
    y_t = y[1:]
    y_tm1 = y[:-1]
    
    precision_prior = 1.0 / tau_0_sq
    sum_ytm1_sq = np.sum(y_tm1**2)
    precision_post = precision_prior + (sum_ytm1_sq / sigma_sq)
    tau_n_sq = 1.0 / precision_post
    sum_yt_ytm1 = np.sum(y_t * y_tm1)
    mu_n = tau_n_sq * (mu_0 / tau_0_sq + sum_yt_ytm1 / sigma_sq)
    
    return mu_n, tau_n_sq

def compute_model_metrics(data, phi, sigma_sq):
    y = data.values
    y_t = y[1:]
    y_tm1 = y[:-1]
    T = len(y_t)
    
    residuals = y_t - phi * y_tm1
    sse = np.sum(residuals**2)
    log_likelihood = - (T / 2.0) * np.log(2 * np.pi * sigma_sq) - (sse / (2 * sigma_sq))
    
    k = 1
    aic = 2 * k - 2 * log_likelihood
    bic = k * np.log(T) - 2 * log_likelihood
    
    return {
        "Log-Likelihood": log_likelihood,
        "AIC": aic,
        "BIC": bic
    }

def forecast_ar1(data, phi, n_steps=10):
    y = data.values
    last_val = y[-1]
    
    forecasts = []
    current_val = last_val
    for _ in range(n_steps):
        next_val = phi * current_val
        forecasts.append(next_val)
        current_val = next_val
        
    return np.array(forecasts)
