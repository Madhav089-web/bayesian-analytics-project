import streamlit as st
import pandas as pd
import numpy as np
import stats_utils
import bayesian_ar
import plotting
import report
import io

st.set_page_config(page_title="Bayesian AR(1) Analyzer", layout="wide")

st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    h1, h2, h3 {
        color: #00d4ff;
    }
    .stButton>button {
        background-color: #00d4ff;
        color: black;
        border-radius: 5px;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("📊 Bayesian Autoregressive (AR1) Analyzer")
st.markdown("---")

st.sidebar.header("🛠️ Model Configuration")

uploaded_file = st.sidebar.file_uploader("Upload Time Series CSV", type=["csv"])

st.sidebar.subheader("Prior Parameters")
mu_0 = st.sidebar.number_input("Prior Mean (μ₀)", value=0.0)
tau_0_sq = st.sidebar.number_input("Prior Variance (τ₀²)", value=1.0, min_value=0.0001)
sigma_sq = st.sidebar.number_input("Noise Variance (σ²)", value=1.0, min_value=0.0001)

st.sidebar.subheader("Forecast Settings")
forecast_steps = st.sidebar.slider("Forecast Horizon (N steps)", 5, 50, 20)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    try:
        df, date_col, value_col = stats_utils.preprocess_data(df)
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📋 Data Preview", "📈 Statistics", "🧠 Bayesian Model", "📊 Model Evaluation", "🔮 Forecast"])
        with tab1:
            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)
            st.subheader("Raw Time Series")
            ts_fig = plotting.plot_time_series(df, date_col, value_col)
            st.plotly_chart(ts_fig, use_container_width=True)
        with tab2:
            st.subheader("Statistical Summary")
            stats = stats_utils.compute_basic_stats(df[value_col])
            col1, col2, col3 = st.columns(3)
            col1.metric("Mean", f"{stats['Mean']:.4f}")
            col2.metric("Variance", f"{stats['Variance']:.4f}")
            col3.metric("Std Dev", f"{stats['Std Dev']:.4f}")
            st.markdown("---")
            st.subheader("Autocorrelation Analysis")
            acf_vals, pacf_vals, effective_lags = stats_utils.compute_acf_pacf(df[value_col])
            fig_acf, fig_pacf = plotting.plot_acf_pacf(range(len(acf_vals)), acf_vals, pacf_vals)
            col_a, col_b = st.columns(2)
            col_a.plotly_chart(fig_acf, use_container_width=True)
            col_b.plotly_chart(fig_pacf, use_container_width=True)
        with tab3:
            st.subheader("Bayesian Posterior Results")
            mu_n, tau_n_sq = bayesian_ar.compute_posterior(df[value_col], mu_0, tau_0_sq, sigma_sq)
            col_p1, col_p2 = st.columns(2)
            col_p1.metric("Posterior Mean (φ)", f"{mu_n:.4f}")
            col_p2.metric("Posterior Variance", f"{tau_n_sq:.4f}")
            post_fig = plotting.plot_posterior(mu_0, tau_0_sq, mu_n, tau_n_sq)
            st.plotly_chart(post_fig, use_container_width=True)
        with tab4:
            st.subheader("Model Evaluation Metrics")
            mu_n, tau_n_sq = bayesian_ar.compute_posterior(df[value_col], mu_0, tau_0_sq, sigma_sq)
            metrics = bayesian_ar.compute_model_metrics(df[value_col], mu_n, sigma_sq)
            metrics_display = {
                "Metric": list(metrics.keys()),
                "Value": [f"{v:.4f}" for v in metrics.values()],
                "Description": [
                    "Measures how well the model fits the data.",
                    "Akaike Information Criterion (lower is better).",
                    "Bayesian Information Criterion (lower is better)."
                ]
            }
            st.table(pd.DataFrame(metrics_display))
            st.info("""
            **Interpretation:**
            - **AIC/BIC**: These are used for model selection. When comparing models, the one with the **lower** AIC or BIC is generally preferred as it balances fit and complexity.
            - **Log-Likelihood**: Higher values indicate a better fit to the data.
            """)
        with tab5:
            st.subheader("AR(1) Forecasting")
            mu_n, tau_n_sq = bayesian_ar.compute_posterior(df[value_col], mu_0, tau_0_sq, sigma_sq)
            forecasts = bayesian_ar.forecast_ar1(df[value_col], mu_n, forecast_steps)
            forecast_fig = plotting.plot_forecast(df, date_col, value_col, forecast_steps, forecasts)
            st.plotly_chart(forecast_fig, use_container_width=True)
            st.subheader("Generate Report")
            if st.button("Generate PDF Report"):
                fig_static = plotting.create_static_plots(df, date_col, value_col, acf_vals, pacf_vals, mu_0, tau_0_sq, mu_n, tau_n_sq)
                report_file = report.generate_pdf_report(df, stats, metrics, mu_n, tau_n_sq, fig_static)
                with open(report_file, "rb") as f:
                    st.download_button(
                        label="Download PDF Report",
                        data=f,
                        file_name="bayesian_ar1_report.pdf",
                        mime="application/pdf"
                    )
                st.success("Report generated successfully!")
    except Exception as e:
        st.error(f"Error processing data: {str(e)}")
        st.info("Please ensure your CSV has a time column and a numeric value column.")
else:
    st.info("Please upload a CSV file to begin analysis.")
    st.markdown("""
    ### How to use:
    1. Prepare a CSV file with at least one date/time column and one numeric column.
    2. Upload it using the sidebar.
    3. Configure prior parameters (μ₀, τ₀²) and noise variance (σ²) in the sidebar.
    4. Explore the tabs to see statistics, Bayesian results, and forecasts.
    5. Download a PDF report of your analysis.
    """)
    if st.button("Generate & Download Example CSV"):
        st.write("Generating sample data...")
        import scratch.generate_example as gen
        sample_df = gen.generate_ar1_data()
        csv = sample_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "Download Example CSV",
            csv,
            "example_data.csv",
            "text/csv",
            key='download-csv'
        )
