import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_true = y_true.astype(float)
    y_pred = pd.Series(y_pred, index=y_true.index).astype(float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true.replace(0, np.nan))) * 100)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE (%)": round(mape, 2)}


def run_baseline_benchmarks(y: pd.Series, test_months: int = 12) -> pd.DataFrame:
    y = y.dropna().astype(float)
    y_train, y_test = y.iloc[:-test_months], y.iloc[-test_months:]
    rows = []

    # 1. Seasonal Naive (same month last year)
    snaive_pred = y_train.iloc[-12:].values[:test_months]
    rows.append({"Model": "Seasonal Naive", **evaluate_forecast(y_test, snaive_pred)})

    # 2. Holt-Winters (Additive trend + seasonality)
    hw_fit = ExponentialSmoothing(
        y_train, trend="add", seasonal="add", seasonal_periods=12
    ).fit(optimized=True)
    hw_pred = hw_fit.forecast(test_months)
    rows.append({"Model": "Holt-Winters", **evaluate_forecast(y_test, hw_pred)})

    # 3. Univariate SARIMA (no exogenous drivers)
    sarima_fit = SARIMAX(
        y_train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 12),
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    sarima_pred = sarima_fit.forecast(test_months)
    rows.append({"Model": "SARIMA (Univariate)", **evaluate_forecast(y_test, sarima_pred)})

    return pd.DataFrame(rows)