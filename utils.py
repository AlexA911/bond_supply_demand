"""
utils.py — shared helpers used across all scripts
"""

import pandas as pd


def parse_v2_response(raw, name: str) -> pd.DataFrame | None:
    """
    Parse the QH v2 OHLC API response (a plain list of dicts) into a
    clean DataFrame with standardised column names and a proper Timestamp.
    """
    if isinstance(raw, list) and len(raw) > 0:
        df = pd.DataFrame(raw)
        df["time"] = pd.to_datetime(df["time"], unit="ms")
        df = df.sort_values("time").reset_index(drop=True)
        df = df.rename(
            columns={
                "time"   : "Timestamp",
                "open"   : "Open",
                "high"   : "High",
                "low"    : "Low",
                "close"  : "Close",
                "volume" : "Volume",
            }
        )
        df = df.drop(columns=["product"], errors="ignore")
        return df
    else:
        print(f"No data returned for {name}")
        return None


def check_integrity(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    Print a basic integrity report and return the DataFrame
    with the temporary gap_days column removed.
    """
    print(f"\n{'='*50}")
    print(f"INTEGRITY CHECK: {name}")
    print(f"{'='*50}")
    print(f"Total bars      : {len(df)}")
    print(f"Oldest          : {df['Timestamp'].iloc[0]}")
    print(f"Newest          : {df['Timestamp'].iloc[-1]}")
    print(f"Null values     :\n{df.isnull().sum()}")

    dupes = df[df["Timestamp"].duplicated()]
    print(f"Duplicate dates : {len(dupes)}")

    df["gap_days"] = df["Timestamp"].diff().dt.days
    big_gaps = df[df["gap_days"] > 5][["Timestamp", "gap_days"]]
    print(f"Gaps > 5 days   : {len(big_gaps)}")
    if len(big_gaps) > 0:
        print(big_gaps.to_string())

    df = df.drop(columns=["gap_days"])
    return df


def load_csv(path: str) -> pd.DataFrame:
    """Load a project CSV with Timestamp parsed as datetime."""
    return pd.read_csv(path, parse_dates=["Timestamp"])
