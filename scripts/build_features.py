"""
scripts/build_features.py

Merges OHLC + COT data for a configured instrument with proper COT timing.

COT timing:
    Tuesday position → Friday release (3 trading day lag)
    Shift applied BEFORE forward fill so Friday is earliest day
    any COT-derived signal can appear.

Usage:
    python scripts/build_features.py --instrument ZN
    python scripts/build_features.py --all
"""

import sys
import os
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
from config.instruments import get_instrument, INSTRUMENTS
from utils import check_integrity

COT_LAG = 3


def build_features(cfg):
    prefix     = cfg["prefix"]
    yield_code = cfg["yield_code"]

    ohlc_path  = os.path.join(ROOT, "data", "ohlc",
                              f"{prefix}_{yield_code}_1d.csv")
    cot_path   = os.path.join(ROOT, "data", "cot",
                              f"{prefix}_COT_TFF.csv")
    out_path   = os.path.join(ROOT, "data", "merged",
                              f"{prefix}_features_1d.csv")

    print(f"\n{'='*55}")
    print(f"Building features: {prefix} — {cfg['description']}")
    print(f"{'='*55}")

    # ── Load ──────────────────────────────────────────────────
    print("Loading OHLC data...")
    ohlc = pd.read_csv(ohlc_path, parse_dates=["Timestamp"])
    print(f"  {len(ohlc):,} rows | {ohlc['Timestamp'].min().date()} → "
          f"{ohlc['Timestamp'].max().date()}")

    print("Loading COT data...")
    cot = pd.read_csv(cot_path, parse_dates=["Timestamp"])
    print(f"  {len(cot):,} rows | {cot['Timestamp'].min().date()} → "
          f"{cot['Timestamp'].max().date()}")

    # ── Apply COT lag before merge ────────────────────────────
    print(f"\nApplying COT lag ({COT_LAG} business days)...")
    cot = cot.copy()
    cot["COT_AsOf_Date"] = cot["Timestamp"]
    cot["Timestamp"] = cot["Timestamp"] + pd.tseries.offsets.BusinessDay(COT_LAG)
    print(f"  Example: {cot['COT_AsOf_Date'].iloc[0].date()} → "
          f"{cot['Timestamp'].iloc[0].date()}")

    # ── Merge & forward fill ──────────────────────────────────
    print("\nMerging OHLC + COT...")
    df = ohlc.merge(cot, on="Timestamp", how="left")
    df = df.sort_values("Timestamp").reset_index(drop=True)

    cot_cols       = [c for c in cot.columns if c != "Timestamp"]
    missing_before = df[cot_cols].isnull().sum().sum()
    df[cot_cols]   = df[cot_cols].ffill()
    missing_after  = df[cot_cols].isnull().sum().sum()

    print(f"  COT NaNs before ffill : {missing_before:,}")
    print(f"  COT NaNs after ffill  : {missing_after:,}")
    if missing_after > 0:
        print(f"  NOTE: {missing_after} NaNs at start before first COT report")

    # ── Base positioning features ─────────────────────────────
    print("\nBuilding base positioning features...")
    oi = f"{prefix}_COT_OpenInterest"

    for group, net_col in [
        ("LevMoney", f"{prefix}_COT_LevMoney_Net"),
        ("AssetMgr", f"{prefix}_COT_AssetMgr_Net"),
        ("Dealer",   f"{prefix}_COT_Dealer_Net"),
    ]:
        pct_col = f"{prefix}_COT_{group}_Net_Pct"
        if {net_col, oi}.issubset(df.columns):
            df[pct_col] = df[net_col] / df[oi]
            print(f"  + {group}_Net_Pct")

    # Week on week change on COT publication dates
    cot_mask = df["COT_AsOf_Date"].notna()
    for group, net_col in [
        ("LevMoney", f"{prefix}_COT_LevMoney_Net"),
        ("AssetMgr", f"{prefix}_COT_AssetMgr_Net"),
        ("Dealer",   f"{prefix}_COT_Dealer_Net"),
    ]:
        chg_col = f"{prefix}_COT_{group}_Net_Chg"
        if net_col in df.columns:
            df[chg_col] = None
            df.loc[cot_mask, chg_col] = (
                df.loc[cot_mask, net_col].diff().values
            )
            df[chg_col] = pd.to_numeric(df[chg_col], errors="coerce").ffill()
            print(f"  + {group}_Net_Chg")

    df = check_integrity(df, f"{prefix}_features_1d")

    print(f"\nFinal shape : {df.shape}")
    print(f"\nSample (last 5 rows):")
    sample_cols = [
        "Timestamp", "COT_AsOf_Date",
        f"{prefix}_Close", f"{yield_code}_Close",
        f"{prefix}_COT_LevMoney_Net_Pct",
    ]
    sample_cols = [c for c in sample_cols if c in df.columns]
    print(df[sample_cols].tail().to_string(index=False))

    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Build features for instruments")
    parser.add_argument("--instrument", type=str, help="Instrument prefix")
    parser.add_argument("--all", action="store_true", help="Build all instruments")
    args = parser.parse_args()

    if args.all:
        for prefix in INSTRUMENTS.keys():
            cfg = get_instrument(prefix)
            build_features(cfg)
    elif args.instrument:
        cfg = get_instrument(args.instrument)
        build_features(cfg)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
