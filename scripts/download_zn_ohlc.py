"""
scripts/download_zn_ohlc.py

Downloads ZN (10yr US Treasury futures) OHLC and US10YR yield data
from the QH API, merges on a common date index, and saves to:
    data/ohlc/ZN_US10YR_1d.csv

Run from the project root:
    python scripts/download_zn_ohlc.py
"""

import sys
import os

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from api.qh_api import get_ohlc_v2
from utils import parse_v2_response, check_integrity

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
OUTPUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "ohlc", "ZN_US10YR_1d.csv"
)
COUNT = 5000
INTERVAL = "1d"


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def download_zn_ohlc():
    print("Fetching TY (ZN future) OHLC...")
    ty_raw  = get_ohlc_v2(products=["TY"],     time_intervals=INTERVAL, count=COUNT)

    print("Fetching US10YR yield OHLC...")
    us10_raw = get_ohlc_v2(products=["US10YR"], time_intervals=INTERVAL, count=COUNT)

    ty_df   = parse_v2_response(ty_raw,   "TY")
    us10_df = parse_v2_response(us10_raw, "US10YR")

    if ty_df is None or us10_df is None:
        print("ERROR: One or both series failed to download. Aborting.")
        return

    # Prefix columns before merge
    ty_df   = ty_df.add_prefix("ZN_").rename(columns={"ZN_Timestamp": "Timestamp"})
    us10_df = us10_df.add_prefix("US10YR_").rename(columns={"US10YR_Timestamp": "Timestamp"})

    # Inner join — only keep dates where both series have genuine data
    merged = pd.merge(ty_df, us10_df, on="Timestamp", how="inner")
    merged = merged.sort_values("Timestamp").reset_index(drop=True)

    # Summary
    print(f"\nZN rows       : {len(ty_df)}")
    print(f"US10YR rows   : {len(us10_df)}")
    print(f"Merged rows   : {len(merged)}")
    print(f"Rows dropped  : {max(len(ty_df), len(us10_df)) - len(merged)}")

    merged = check_integrity(merged, "ZN_US10YR_1d")

    print(f"\nSample (last 5 rows):")
    print(merged[["Timestamp", "ZN_Close", "ZN_Volume", "US10YR_Close"]].tail())

    # Save
    merged.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    download_zn_ohlc()
