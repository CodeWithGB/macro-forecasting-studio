from src.build_macro_data import load_macro_data
from src.diagnostics import run_stationarity_tests, run_residual_diagnostics
from src.econometrics import compute_vif, fit_sarimax_with_scenario


def test_macro_data_clean():
    df = load_macro_data()
    assert len(df) == 192
    assert df.isnull().sum().sum() == 0


def test_stationarity_and_vif():
    df = load_macro_data()
    stat = run_stationarity_tests(df["nifty50_close"])
    assert "ADF p-value" in stat and "KPSS p-value" in stat

    vif = compute_vif(df[["brent_close", "usd_inr_close"]])
    assert len(vif) == 2
    assert (vif["VIF"] > 0).all()


def test_sarimax_end_to_end():
    df = load_macro_data()
    out = fit_sarimax_with_scenario(
        df["nifty50_close"],
        df[["brent_close", "usd_inr_close"]],
        forecast_horizon=6,
        shock_pct={"brent_close": 10},
    )
    assert len(out["forecast_mean"]) == 6
    assert out["forecast_mean"].isnull().sum() == 0
    resid_diag = run_residual_diagnostics(out["residuals"])
    assert "Ljung-Box p-value" in resid_diag