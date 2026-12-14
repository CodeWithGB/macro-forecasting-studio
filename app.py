import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.build_macro_data import load_macro_data
from src.diagnostics import run_stationarity_tests, run_residual_diagnostics
from src.models import run_baseline_benchmarks
from src.econometrics import (
    compute_vif,
    run_granger_matrix,
    compute_stl_decomposition,
    fit_sarimax_with_scenario,
)

st.set_page_config(
    page_title="Macro & Financial Forecasting Studio",
    page_icon="📈",
    layout="wide",
)

# High-contrast dark-mode styling with electric blue / purple / neon green accents
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, rgba(56,189,248,0.16), rgba(168,85,247,0.18), rgba(34,197,94,0.12));
        border: 1px solid rgba(56,189,248,0.35);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        background: linear-gradient(90deg, #38BDF8, #A855F7, #22C55E);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 0.95rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    div[data-testid="stMetric"] {
        background: #131A2A;
        border: 1px solid rgba(148,163,184,0.2);
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
    div[data-testid="stMetric"]:hover {
        border-color: #38BDF8;
    }
    </style>
    <div class="hero-box">
        <p class="hero-title">Macroeconomic & Financial Forecasting Studio</p>
        <p class="hero-sub">Multivariate SARIMAX Scenario Modeling • Econometric Diagnostics • 12M Holdout Benchmarking (2010–2025)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

LABELS = {
    "nifty50_close": "Nifty 50 Index",
    "usd_inr_close": "USD / INR Exchange Rate",
    "gold_close": "Gold Price (USD)",
    "brent_close": "Brent Crude Oil (USD)",
    "sp500_close": "S&P 500 Index",
    "us_cpi_index": "US CPI Inflation Index",
    "us_fed_funds_rate": "US Fed Funds Rate (%)",
    "us_10y_yield": "US 10Y Treasury Yield (%)",
}

PRESETS = {
    "Custom Sliders": {},
    "Oil Supply Shock (Brent +25%, USD/INR +5%)": {"brent_close": 25, "usd_inr_close": 5},
    "Fed Rate Hike Cycle (Fed +20%, US 10Y +15%)": {"us_fed_funds_rate": 20, "us_10y_yield": 15},
    "Risk-Off Flight (Gold +15%, S&P 500 -15%)": {"gold_close": 15, "sp500_close": -15},
}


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


def style_plotly(fig: go.Figure, height: int = 440) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19,26,42,0.7)",
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)")
    return fig


df = cached_load()

# Sidebar Controls
st.sidebar.header("Model Configuration")
target_options = ["nifty50_close", "usd_inr_close", "gold_close", "brent_close", "sp500_close", "us_cpi_index"]
target_col = st.sidebar.selectbox("Target Indicator", target_options, format_func=lambda x: LABELS.get(x, x))

candidate_drivers = [
    c for c in ["brent_close", "usd_inr_close", "us_fed_funds_rate", "us_10y_yield", "sp500_close", "gold_close"]
    if c != target_col
]
drivers = st.sidebar.multiselect(
    "Exogenous Drivers (SARIMAX)",
    candidate_drivers,
    default=candidate_drivers[:2],
    format_func=lambda x: LABELS.get(x, x),
)
horizon = st.sidebar.slider("Forecast Horizon (Months)", 3, 24, 12)

st.sidebar.markdown("---")
st.sidebar.subheader("Macro Stress Scenario")
preset_name = st.sidebar.selectbox("Stress Preset", list(PRESETS.keys()))
preset_vals = PRESETS[preset_name]

shock_pct = {}
for drv in drivers:
    default_val = preset_vals.get(drv, 0)
    shock_pct[drv] = st.sidebar.slider(
        f"{LABELS.get(drv, drv)} shock (%)",
        min_value=-30,
        max_value=30,
        value=int(default_val),
        step=5,
        disabled=(preset_name != "Custom Sliders"),
    )

if not drivers:
    st.warning("Select at least one exogenous driver in the sidebar to run SARIMAX.")
    st.stop()

res = cached_sarimax(target_col, tuple(drivers), horizon, tuple(sorted(shock_pct.items())))

# Top KPI Strip
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Latest Value", f"{df[target_col].iloc[-1]:,.2f}")
k2.metric("Holdout MAPE", f"{res['metrics']['MAPE (%)']}%")
k3.metric("Holdout RMSE", f"{res['metrics']['RMSE']:,.2f}")
k4.metric("Model AIC", f"{res['aic']:,.1f}")
k5.metric(
    f"{horizon}M Shock Impact",
    f"{res['forecast_mean'].iloc[-1]:,.2f}",
    delta=f"{res['scenario_delta_pct']:+.2f}% vs Baseline",
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Scenario Forecast",
    "Model Benchmark",
    "STL & Market Regimes",
    "Econometric Diagnostics",
])

with tab1:
    hist = df[target_col].iloc[-60:]
    ci_lower = res["forecast_ci"].iloc[:, 0]
    ci_upper = res["forecast_ci"].iloc[:, 1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist.index, y=hist.values, name="Historical",
        line=dict(color="#38BDF8", width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=res["backtest_pred"].index, y=res["backtest_pred"].values,
        name="12M Holdout Pred", line=dict(color="#A855F7", width=2, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=res["baseline_mean"].index, y=res["baseline_mean"].values,
        name="Baseline Forecast (0% Shock)", line=dict(color="#94A3B8", width=2, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=res["forecast_mean"].index, y=res["forecast_mean"].values,
        name="Scenario Forecast", line=dict(color="#22C55E", width=3),
    ))
    fig.add_trace(go.Scatter(
        x=list(ci_upper.index) + list(ci_lower.index[::-1]),
        y=list(ci_upper.values) + list(ci_lower.values[::-1]),
        fill="toself",
        fillcolor="rgba(34,197,94,0.14)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% Confidence Band",
        hoverinfo="skip",
    ))
    fig.update_layout(title=f"{LABELS.get(target_col, target_col)} — Baseline vs. Shocked SARIMAX Forecast")
    st.plotly_chart(style_plotly(fig, height=460), use_container_width=True)

    # Exportable Forecast Table
    export_df = pd.DataFrame({
        "Date": res["forecast_mean"].index.strftime("%Y-%m-%d"),
        "Baseline Forecast": res["baseline_mean"].values.round(2),
        "Scenario Forecast": res["forecast_mean"].values.round(2),
        "Lower 95% CI": ci_lower.values.round(2),
        "Upper 95% CI": ci_upper.values.round(2),
    })
    c_tbl, c_dl = st.columns([4, 1])
    with c_tbl:
        st.dataframe(export_df, use_container_width=True, hide_index=True)
    with c_dl:
        st.download_button(
            "Download Forecast CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{target_col}_sarimax_forecast.csv",
            mime="text/csv",
            use_container_width=True,
        )

with tab2:
    bench = cached_benchmarks(target_col)
    sarimax_row = pd.DataFrame([{"Model": "SARIMAX (With Exog)", **res["metrics"]}])
    comp = pd.concat([bench, sarimax_row], ignore_index=True).sort_values("MAPE (%)")

    c_left, c_right = st.columns([1.2, 1.8])
    with c_left:
        st.subheader("12-Month Holdout Leaderboard")
        st.dataframe(comp, use_container_width=True, hide_index=True)
    with c_right:
        bar_fig = px.bar(
            comp, x="Model", y="MAPE (%)", color="Model", text="MAPE (%)",
            color_discrete_sequence=["#22C55E", "#38BDF8", "#A855F7", "#F59E0B"],
            title="Holdout MAPE (%) — Lower is Better",
        )
        bar_fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        bar_fig.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(bar_fig, height=360), use_container_width=True)

with tab3:
    stl_df = compute_stl_decomposition(df[target_col])
    stl_fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=("Trend Component", "Seasonal Component", "Residual Component"),
    )
    stl_fig.add_trace(go.Scatter(x=stl_df.index, y=stl_df["Trend"], line=dict(color="#38BDF8")), row=1, col=1)
    stl_fig.add_trace(go.Scatter(x=stl_df.index, y=stl_df["Seasonal"], line=dict(color="#A855F7")), row=2, col=1)
    stl_fig.add_trace(go.Bar(x=stl_df.index, y=stl_df["Residual"], marker_color="#22C55E"), row=3, col=1)
    stl_fig.update_layout(title=f"STL Decomposition — {LABELS.get(target_col, target_col)}", showlegend=False)
    st.plotly_chart(style_plotly(stl_fig, height=520), use_container_width=True)

    st.subheader("Macro Return Correlation Matrix (Monthly % Changes)")
    corr_cols = [c for c in df.columns if "return" in c or "change" in c]
    corr = df[corr_cols].corr().round(2)
    heat = px.imshow(
        corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        aspect="auto",
    )
    st.plotly_chart(style_plotly(heat, height=380), use_container_width=True)

with tab4:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Stationarity Tests (ADF & KPSS)")
        st.dataframe(
            pd.DataFrame(run_stationarity_tests(df[target_col]).items(), columns=["Metric", "Value"]),
            use_container_width=True, hide_index=True,
        )
        st.subheader("Granger Causality (Differenced Series)")
        st.dataframe(run_granger_matrix(df, target_col, drivers), use_container_width=True, hide_index=True)
    with col2:
        st.subheader("Residual Diagnostics (Ljung-Box & Jarque-Bera)")
        st.dataframe(
            pd.DataFrame(run_residual_diagnostics(res["residuals"]).items(), columns=["Metric", "Value"]),
            use_container_width=True, hide_index=True,
        )
        st.subheader("Multicollinearity Check (VIF)")
        st.dataframe(compute_vif(df[drivers]), use_container_width=True, hide_index=True)

    st.subheader("SARIMAX Parameter Estimates & Statistical Significance")
    st.dataframe(res["coef_df"], use_container_width=True, hide_index=True)
