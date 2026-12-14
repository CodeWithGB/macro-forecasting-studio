from pathlib import Path
import pandas as pd

DEFAULT_DATA_PATH = Path("data/processed/monthly_macro_data.csv")


def load_macro_data(filepath: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date").asfreq("MS")

    # Fill the single missing US macro row (2025-10-01)
    for col in ["us_cpi_index", "us_unemployment_rate"]:
        if col in df.columns:
            df[col] = df[col].interpolate(method="linear").ffill().bfill()

    # Fill first-month return NaNs (2010-01-01) with 0.0
    return_cols = [c for c in df.columns if "return" in c or "change" in c]
    df[return_cols] = df[return_cols].fillna(0.0)

    return df