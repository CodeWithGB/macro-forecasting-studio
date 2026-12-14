import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.seasonal import STL
from statsmodels.stats.outliers_influence import variance_inflation_factor
from src.models import evaluate_forecast


def compute_vif(exog_df: pd.DataFrame) -> pd.DataFrame:
    clean = exog_df.dropna().astype(float)
    X = clean.assign(_const=1.0)
    return pd.DataFrame([
        {"Driver": col, "VIF": round(float(variance_inflation_factor(X.values, i)), 2)}
        for i, col in enumerate(clean.columns)
    ])


def run_granger_matrix(
    df: pd.DataFrame, target_col: str, driver_cols: list[str], max_lag: int = 4
) -> pd.DataFrame:
    diff_df = df[[target_col] + driver_cols].diff().dropna()
    rows = []
    for drv in driver_cols:
        test_out = grangercausalitytests(diff_df[[target_col, drv]], maxlag=max_lag)
        best_lag, best_p = min(
            ((lag, res[0]["ssr_ftest"][1]) for lag, res in test_out.items()),
            key=lambda x: x[1],
        )
        rows.append({
            "Driver": drv,
            "Best Lag (Months)": best_lag,
            "Min p-value": round(float(best_p), 4),
            "Significant (p < 0.05)": "Yes" if best_p < 0.05 else "No",
        })
    return pd.DataFrame(rows)


def compute_stl_decomposition(series: pd.Series, period: int = 12) -> pd.DataFrame:
    clean = series.dropna().astype(float)
    res = STL(clean, period=period, robust=True).fit()
    return pd.DataFrame({
        "Observed": clean,
        "Trend": res.trend,
        "Seasonal": res.seasonal,
        "Residual": res.resid,
    })


def fit_sarimax_with_scenario(
    y: pd.Series,
    exog: pd.DataFrame,
    test_months: int = 12,
    forecast_horizon: int = 12,
    order: tuple = (1, 1, 1),
    seasonal_order: tuple = (1, 0, 1, 12),
    shock_pct: dict[str, float] | None = None,
) -> dict:
    y = y.dropna().astype(float)
    exog = exog.loc[y.index].astype(float)

    y_train, y_test = y.iloc[:-test_months], y.iloc[-test_months:]
    x_train, x_test = exog.iloc[:-test_months], exog.iloc[-test_months:]

    bt_mean = x_train.mean()
    bt_std = x_train.std().replace(0, 1.0)
    x_train_s = (x_train - bt_mean) / bt_std
    x_test_s = (x_test - bt_mean) / bt_std

    bt_model = SARIMAX(
        y_train, exog=x_train_s, order=order, seasonal_order=seasonal_order,
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False, maxiter=200)
    bt_pred = bt_model.forecast(steps=test_months, exog=x_test_s)
    metrics = evaluate_forecast(y_test, bt_pred)

    full_mean = exog.mean()
    full_std = exog.std().replace(0, 1.0)
    exog_s = (exog - full_mean) / full_std

    full_model = SARIMAX(
        y, exog=exog_s, order=order, seasonal_order=seasonal_order,
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False, maxiter=200)

    future_idx = pd.date_range(
        start=y.index[-1] + pd.offsets.MonthBegin(1),
        periods=forecast_horizon,
        freq="MS",
    )
    base_future_exog = pd.DataFrame(
        [exog.iloc[-1].values] * forecast_horizon,
        index=future_idx,
        columns=exog.columns,
    )
    shocked_future_exog = base_future_exog.copy()
    if shock_pct:
        for col, pct in shock_pct.items():
            if col in shocked_future_exog.columns:
                shocked_future_exog[col] = shocked_future_exog[col] * (1.0 + pct / 100.0)

    base_fc = full_model.get_forecast(
        steps=forecast_horizon, exog=(base_future_exog - full_mean) / full_std
    )
    shock_fc = full_model.get_forecast(
        steps=forecast_horizon, exog=(shocked_future_exog - full_mean) / full_std
    )

    base_end = float(base_fc.predicted_mean.iloc[-1])
    shock_end = float(shock_fc.predicted_mean.iloc[-1])
    delta_pct = round(((shock_end - base_end) / base_end) * 100, 2) if base_end != 0 else 0.0

    coef_df = pd.DataFrame({
        "Parameter": full_model.params.index,
        "Coef": full_model.params.values.round(4),
        "Std Err": full_model.bse.values.round(4),
        "p-value": full_model.pvalues.values.round(4),
        "Significant": ["Yes" if p < 0.05 else "No" for p in full_model.pvalues.values],
    })

    return {
        "metrics": metrics,
        "aic": round(float(full_model.aic), 2),
        "backtest_pred": bt_pred,
        "baseline_mean": base_fc.predicted_mean,
        "forecast_mean": shock_fc.predicted_mean,
        "forecast_ci": shock_fc.conf_int(),
        "scenario_delta_pct": delta_pct,
        "residuals": full_model.resid.iloc[12:],
        "coef_df": coef_df,
    }
