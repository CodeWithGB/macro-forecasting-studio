import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.build_macro_data import load_macro_data
from src.diagnostics import run_stationarity_tests, run_residual_diagnostics
from src.models import run_baseline_benchmarks
from src.econometrics import compute_vif, run_granger_matrix, fit_sarimax_with_scenario

st.set_page_config(page_title="Macro & Financial Forecasting Studio", layout="wide")
st.title("Macroeconomic & Financial Forecasting Studio")


@st.cache_data(show_spinner=False)
def cached_load() -> pd.DataFrame:
    return load_macro_data()


@st.cache_data(show_spinner="Fitting SARIMAX model...")
def cached_sarimax(target: str, drv_tuple: tuple[str, ...], horizon: int, shock_items: tuple[tuple[str, int], ...]):
    data = cached_load()
    return fit_sarimax_with_scenario(
        data[target],
        data[list(drv_tuple)],
        forecast_horizon=horizon,
        shock_pct=dict(shock_items),
    )


@st.cache_data(show_spinner="Running baseline benchmarks...")
def cached_benchmarks(target: str) -> pd.DataFrame:
    data = cached_load()
    return run_baseline_benchmarks(data[target], test_months=12)


df = cached_load()
target_options = ["nifty50_close", "usd_inr_close", "gold_close", "brent_close", "sp500_close", "us_cpi_index"]

target_col = st.sidebar.selectbox("Target Indicator", target_options, index=0)
candidate_drivers = [
    c for c in ["brent_close", "usd_inr_close", "us_fed_funds_rate", "us_10y_yield", "sp500_close", "gold_close"]
    if c != target_col
]
drivers = st.sidebar.multiselect("Exogenous Drivers (SARIMAX)", candidate_drivers, default=candidate_drivers[:2])
horizon = st.sidebar.slider("Forecast Horizon (Months)", 3, 24, 12)

shock_pct = {}
st.sidebar.subheader("Scenario Shock (% Change)")
for drv in drivers:
    shock_pct[drv] = st.sidebar.slider(f"{drv} shock (%)", -30, 30, 0, step=5)

if not drivers:
    st.warning("Select at least one exogenous driver in the sidebar.")
    st.stop()

res = cached_sarimax(target_col, tuple(drivers), horizon, tuple(sorted(shock_pct.items())))

tab1, tab2, tab3 = st.tabs(["SARIMAX Scenario Lab", "Model Benchmark", "Econometric Diagnostics"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Holdout MAE", res["metrics"]["MAE"])
    c2.metric("Holdout RMSE", res["metrics"]["RMSE"])
    c3.metric("Holdout MAPE", f"{res['metrics']['MAPE (%)']}%")
    c4.metric("Model AIC", res["aic"])

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(df.index[-48:], df[target_col].iloc[-48:], label="Historical", linewidth=2)
    ax.plot(res["backtest_pred"].index, res["backtest_pred"], "--", label="12M Holdout Pred")
    ax.plot(res["forecast_mean"].index, res["forecast_mean"], label="Scenario Forecast", linewidth=2)
    ax.fill_between(
        res["forecast_ci"].index,
        res["forecast_ci"].iloc[:, 0],
        res["forecast_ci"].iloc[:, 1],
        alpha=0.2,
        label="95% CI",
    )
    ax.set_title(f"{target_col} — SARIMAX Forecast with Exogenous Shocks")
    ax.legend()
    st.pyplot(fig)

with tab2:
    st.subheader("12-Month Holdout Comparison")
    bench = cached_benchmarks(target_col)
    sarimax_row = pd.DataFrame([{"Model": "SARIMAX (With Exog)", **res["metrics"]}])
    comp = pd.concat([bench, sarimax_row], ignore_index=True).sort_values("MAPE (%)")
    st.dataframe(comp, use_container_width=True, hide_index=True)

with tab3:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Stationarity (ADF & KPSS)")
        st.json(run_stationarity_tests(df[target_col]))
        st.subheader("Granger Causality (Differenced)")
        st.dataframe(run_granger_matrix(df, target_col, drivers), use_container_width=True, hide_index=True)
    with col2:
        st.subheader("Residual Diagnostics (SARIMAX)")
        st.json(run_residual_diagnostics(res["residuals"]))
        st.subheader("Multicollinearity (VIF)")
        st.dataframe(compute_vif(df[drivers]), use_container_width=True, hide_index=True)
