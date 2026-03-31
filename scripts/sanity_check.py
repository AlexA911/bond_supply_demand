"""
scripts/sanity_check.py

Sanity checks all downloaded OHLC merged files.
Checks:
    - File exists
    - Date range looks sensible
    - Prices look reasonable for each instrument
    - Yield and price moving in opposite directions (inverse relationship)
    - No large suspicious gaps
    - Correlation between futures price and yield (should be negative)

Run from the project root:
    python scripts/sanity_check.py
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np
from config.instruments import INSTRUMENTS, get_instrument

# Expected price ranges per instrument (broad historical bounds)
PRICE_BOUNDS = {
    "ZT"  : (90,  115),
    "Z3N" : (95,  120),
    "ZF"  : (80,  130),
    "ZN"  : (70,  145),
    "TN"  : (100, 165),
    "ZB"  : (60,  185),
}

# Expected yield ranges (rough sanity bounds)
YIELD_BOUNDS = {
    "US2YR"  : (-0.5, 6.0),
    "US3YR"  : (-0.5, 6.0),
    "US5YR"  : (-0.5, 6.0),
    "US10YR" : (-0.5, 5.5),
    "US30YR" : (0.5,  5.5),
}


def check_instrument(cfg):
    p          = cfg["prefix"]
    y          = cfg["yield_code"]
    ohlc_path  = os.path.join(ROOT, "data", "ohlc",
                              f"{p}_{y}_1d.csv")

    print(f"\n{'='*60}")
    print(f"  {p} — {cfg['description']}")
    print(f"{'='*60}")

    # ── File exists ───────────────────────────────────────────
    if not os.path.exists(ohlc_path):
        print(f"  ✗ FILE NOT FOUND: {ohlc_path}")
        print(f"    Run: python scripts/download_ohlc.py --instrument {p}")
        return False

    df = pd.read_csv(ohlc_path, parse_dates=["Timestamp"])
    print(f"  ✓ File found: {len(df):,} rows")

    # ── Date range ────────────────────────────────────────────
    oldest = df["Timestamp"].min()
    newest = df["Timestamp"].max()
    print(f"  Date range  : {oldest.date()} → {newest.date()}")

    if (newest - oldest).days < 365:
        print(f"  ✗ WARNING: Less than 1 year of data")
    else:
        print(f"  ✓ History   : {(newest-oldest).days/365:.1f} years")

    # ── Column check ──────────────────────────────────────────
    expected_cols = [
        f"{p}_Open", f"{p}_High", f"{p}_Low", f"{p}_Close", f"{p}_Volume",
        f"{y}_Open", f"{y}_High", f"{y}_Low", f"{y}_Close",
    ]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        print(f"  ✗ Missing columns: {missing}")
    else:
        print(f"  ✓ All expected columns present")

    # ── Price sanity ──────────────────────────────────────────
    close     = f"{p}_Close"
    yclose    = f"{y}_Close"
    price_min = df[close].min()
    price_max = df[close].max()
    price_now = df[close].iloc[-1]

    print(f"\n  Futures price:")
    print(f"    Current : {price_now:.4f}")
    print(f"    Min/Max : {price_min:.4f} / {price_max:.4f}")

    if p in PRICE_BOUNDS:
        lo, hi = PRICE_BOUNDS[p]
        if price_min < lo or price_max > hi:
            print(f"  ✗ WARNING: Price outside expected range [{lo}, {hi}]")
        else:
            print(f"  ✓ Price within expected range [{lo}, {hi}]")

    # ── Yield sanity ──────────────────────────────────────────
    yield_min = df[yclose].min()
    yield_max = df[yclose].max()
    yield_now = df[yclose].iloc[-1]

    print(f"\n  Yield ({y}):")
    print(f"    Current : {yield_now:.3f}%")
    print(f"    Min/Max : {yield_min:.3f}% / {yield_max:.3f}%")

    if y in YIELD_BOUNDS:
        lo, hi = YIELD_BOUNDS[y]
        if yield_min < lo or yield_max > hi:
            print(f"  ✗ WARNING: Yield outside expected range [{lo}%, {hi}%]")
        else:
            print(f"  ✓ Yield within expected range [{lo}%, {hi}%]")

    # ── Inverse relationship check ────────────────────────────
    # Futures price and yield should be negatively correlated
    corr = df[close].corr(df[yclose])
    print(f"\n  Price/yield correlation: {corr:.3f}")
    if corr < -0.3:
        print(f"  ✓ Strong negative correlation — inverse relationship confirmed")
    elif corr < 0:
        print(f"  ~ Weak negative correlation — relationship present but noisy")
    else:
        print(f"  ✗ WARNING: Positive correlation — "
              f"price and yield moving together, check data")

    # ── Recent values sanity ──────────────────────────────────
    print(f"\n  Last 5 rows:")
    cols = ["Timestamp", close, f"{p}_Volume", yclose]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].tail().to_string(index=False))

    # ── Gap check ─────────────────────────────────────────────
    df["gap"] = df["Timestamp"].diff().dt.days
    big_gaps  = df[df["gap"] > 10][["Timestamp", "gap"]]
    if len(big_gaps) > 0:
        print(f"\n  Gaps > 10 days ({len(big_gaps)} found):")
        for _, row in big_gaps.iterrows():
            print(f"    {row['Timestamp'].date()}  gap={int(row['gap'])}d")
    else:
        print(f"\n  ✓ No gaps > 10 days")

    # ── Null check ────────────────────────────────────────────
    nulls = df[[close, yclose]].isnull().sum()
    if nulls.sum() > 0:
        print(f"\n  ✗ Null values found:")
        print(f"    {nulls[nulls > 0].to_string()}")
    else:
        print(f"  ✓ No nulls in price or yield columns")

    # ── Duplicate dates ───────────────────────────────────────
    dupes = df["Timestamp"].duplicated().sum()
    if dupes > 0:
        print(f"  ✗ {dupes} duplicate timestamps found")
    else:
        print(f"  ✓ No duplicate timestamps")

    return True


def main():
    print("="*60)
    print("OHLC DATA SANITY CHECK")
    print("="*60)

    passed = 0
    failed = 0
    missing = 0

    for prefix, cfg_base in INSTRUMENTS.items():
        cfg = get_instrument(prefix)
        result = check_instrument(cfg)
        if result:
            passed += 1
        else:
            missing += 1

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"  Instruments checked : {len(INSTRUMENTS)}")
    print(f"  Files found         : {passed}")
    print(f"  Files missing       : {missing}")

    if missing > 0:
        print(f"\n  To download missing data:")
        print(f"    python scripts/download_ohlc.py --all")


if __name__ == "__main__":
    main()
