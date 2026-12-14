import warnings
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera


def run_stationarity_tests(series: pd.Series) -> dict:
    clean = series.dropna().astype(float)
    adf_stat, adf_p, _, _, _, _ = adfuller(clean, autolag="AIC", result_object=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_stat, kpss_p, _, _ = kpss(clean, regression="c", nlags="auto")

    return {
        "ADF Statistic": round(float(adf_stat), 4),
        "ADF p-value": round(float(adf_p), 4),
        "ADF Stationary (p < 0.05)": "Yes" if adf_p < 0.05 else "No",
        "KPSS Statistic": round(float(kpss_stat), 4),
        "KPSS p-value": round(float(kpss_p), 4),
        "KPSS Stationary (p >= 0.05)": "Yes" if kpss_p >= 0.05 else "No",
    }


def run_residual_diagnostics(residuals: pd.Series, lags: int = 12) -> dict:
    clean = pd.Series(residuals).dropna().astype(float)
    lb = acorr_ljungbox(clean, lags=[min(lags, max(1, len(clean) // 5))], return_df=True)
    lb_p = float(lb["lb_pvalue"].iloc[-1])

    jb_stat, jb_p, skew, kurtosis = jarque_bera(clean)
    return {
        "Ljung-Box p-value": round(lb_p, 4),
        "White Noise (p >= 0.05)": "Yes" if lb_p >= 0.05 else "No",
        "Jarque-Bera p-value": round(float(jb_p), 4),
        "Normal Residuals (p >= 0.05)": "Yes" if jb_p >= 0.05 else "No",
        "Skewness": round(float(skew), 3),
        "Kurtosis": round(float(kurtosis), 3),
    }
