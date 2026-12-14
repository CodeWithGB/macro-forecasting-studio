# Macroeconomic & Financial Forecasting Studio

Interactive econometrics and time-series forecasting workbench built with **Python, Statsmodels, SciPy, Matplotlib, and Streamlit** on monthly global & Indian macro-financial data (2010–2025).

## Key Features
- **SARIMAX Scenario Lab:** Multivariate forecasting with exogenous drivers (`brent_close`, `usd_inr_close`, `us_fed_funds_rate`, `us_10y_yield`, `sp500_close`, `gold_close`) and interactive ±30% shock sliders.
- **Model Benchmarking:** 12-month holdout comparison (MAE, RMSE, MAPE) across Seasonal Naive, Holt-Winters, univariate SARIMA, and exogenous SARIMAX.
- **Econometric & Residual Diagnostics:** ADF & KPSS stationarity tests, differenced Granger Causality matrix, VIF multicollinearity check, and Ljung-Box / Jarque-Bera residual tests.

## Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -v
streamlit run app.py
