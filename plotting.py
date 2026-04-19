import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

def plot_time_series(df, date_col, value_col):
    fig = px.line(df, x=date_col, y=value_col, title="Time Series Plot")
    fig.update_layout(template="plotly_dark")
    return fig

def plot_acf_pacf(lags, acf_vals, pacf_vals):
    fig_acf = go.Figure()
    fig_acf.add_trace(go.Bar(x=list(lags), y=acf_vals, name="ACF"))
    fig_acf.add_hline(y=0.2, line_dash="dash", line_color="gray")
    fig_acf.add_hline(y=-0.2, line_dash="dash", line_color="gray")
    fig_acf.update_layout(title="Autocorrelation (ACF)", template="plotly_dark")
    
    fig_pacf = go.Figure()
    fig_pacf.add_trace(go.Bar(x=list(lags), y=pacf_vals, name="PACF"))
    fig_pacf.add_hline(y=0.2, line_dash="dash", line_color="gray")
    fig_pacf.add_hline(y=-0.2, line_dash="dash", line_color="gray")
    fig_pacf.update_layout(title="Partial Autocorrelation (PACF)", template="plotly_dark")
    
    return fig_acf, fig_pacf

def plot_posterior(mu_0, tau_0_sq, mu_n, tau_n_sq):
    x = np.linspace(min(mu_0, mu_n) - 3*max(np.sqrt(tau_0_sq), np.sqrt(tau_n_sq)),
                    max(mu_0, mu_n) + 3*max(np.sqrt(tau_0_sq), np.sqrt(tau_n_sq)), 200)
    
    prior_pdf = norm.pdf(x, mu_0, np.sqrt(tau_0_sq))
    post_pdf = norm.pdf(x, mu_n, np.sqrt(tau_n_sq))
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=prior_pdf, mode='lines', name='Prior Distribution', line=dict(dash='dash')))
    fig.add_trace(go.Scatter(x=x, y=post_pdf, mode='lines', name='Posterior Distribution', fill='tozeroy'))
    fig.update_layout(title="Prior vs Posterior Distribution of φ", 
                      xaxis_title="φ", yaxis_title="Density",
                      template="plotly_dark")
    return fig

def plot_forecast(df, date_col, value_col, forecast_steps, forecasts):
    last_date = df[date_col].iloc[-1]
    if isinstance(last_date, (int, float, np.integer)):
        forecast_dates = np.arange(last_date + 1, last_date + 1 + forecast_steps)
    else:
        forecast_dates = [last_date + (df[date_col].iloc[1] - df[date_col].iloc[0]) * (i+1) for i in range(forecast_steps)]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df[date_col], y=df[value_col], name="Actual"))
    fig.add_trace(go.Scatter(x=forecast_dates, y=forecasts, name="Forecast", line=dict(color='orange')))
    fig.update_layout(title="Time Series Forecast", template="plotly_dark")
    return fig

def create_static_plots(df, date_col, value_col, acf_vals, pacf_vals, mu_0, tau_0_sq, mu_n, tau_n_sq):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(df[date_col], df[value_col])
    axes[0, 0].set_title("Time Series")
    axes[0, 1].bar(range(len(acf_vals)), acf_vals)
    axes[0, 1].set_title("ACF")
    axes[1, 0].bar(range(len(pacf_vals)), pacf_vals)
    axes[1, 0].set_title("PACF")
    x = np.linspace(min(mu_0, mu_n) - 3*max(np.sqrt(tau_0_sq), np.sqrt(tau_n_sq)),
                    max(mu_0, mu_n) + 3*max(np.sqrt(tau_0_sq), np.sqrt(tau_n_sq)), 200)
    axes[1, 1].plot(x, norm.pdf(x, mu_0, np.sqrt(tau_0_sq)), label="Prior", linestyle='--')
    axes[1, 1].plot(x, norm.pdf(x, mu_n, np.sqrt(tau_n_sq)), label="Posterior")
    axes[1, 1].fill_between(x, norm.pdf(x, mu_n, np.sqrt(tau_n_sq)), alpha=0.3)
    axes[1, 1].set_title("Posterior Distribution")
    axes[1, 1].legend()
    
    plt.tight_layout()
    return fig
