"""
scripts/download_ohlc.py

Downloads futures OHLC + yield data for a configured instrument,
merges on a common date index, and saves to data/ohlc/.

Usage:
    python scripts/download_ohlc.py --instrument ZN
    python scripts/download_ohlc.py --instrument ZF
    python scripts/download_ohlc.py --instrument ZT
    python scripts/download_ohlc.py --instrument UB
    python scripts/download_ohlc.py --all
"""

import sys
import os
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
from api.qh_api import get_ohlc_v2
from config.instruments import get_instrument, INSTRUMENTS
from utils import parse_v2_response, check_integrity

COUNT    = 5000
INTERVAL = "1d"


def download_instrument(cfg: dict):
    prefix      = cfg["prefix"]
    ohlc_code   = cfg["ohlc_code"]
    yield_code  = cfg["yield_code"]
    out_path    = os.path.join(ROOT, "data", "ohlc", f"{prefix}_1d.csv")
    merged_path = os.path.join(ROOT, "data", "ohlc", f"{prefix}_{yield_code}_1d.csv")

    print(f"\n{'='*55}")
    print(f"Downloading {prefix} — {cfg['description']}")
    print(f"{'='*55}")

    # ── Fetch OHLC ────────────────────────────────────────────
    print(f"Fetching {ohlc_code} OHLC...")
    fut_raw = get_ohlc_v2(
        products=[ohlc_code], time_intervals=INTERVAL, count=COUNT
    )
    fut_df = parse_v2_response(fut_raw, ohlc_code)

    print(f"Fetching {yield_code} yield OHLC...")
    yld_raw = get_ohlc_v2(
        products=[yield_code], time_intervals=INTERVAL, count=COUNT
    )
    yld_df = parse_v2_response(yld_raw, yield_code)

    if fut_df is None or yld_df is None:
        print(f"ERROR: Failed to download data for {prefix}. Aborting.")
        return None

    # ── Investigate mismatches before merge ───────────────────
    fut_only = set(fut_df["Timestamp"]) - set(yld_df["Timestamp"])
    yld_only = set(yld_df["Timestamp"]) - set(fut_df["Timestamp"])
    print(f"\nDate mismatch analysis:")
    print(f"  Dates in {ohlc_code} but not {yield_code}: {len(fut_only)}")
    print(f"  Dates in {yield_code} but not {ohlc_code}: {len(yld_only)}")

    # ── Prefix and merge ──────────────────────────────────────
    fut_df = fut_df.add_prefix(f"{prefix}_").rename(
        columns={f"{prefix}_Timestamp": "Timestamp"}
    )
    yld_df = yld_df.add_prefix(f"{yield_code}_").rename(
        columns={f"{yield_code}_Timestamp": "Timestamp"}
    )

    merged = pd.merge(fut_df, yld_df, on="Timestamp", how="inner")
    merged = merged.sort_values("Timestamp").reset_index(drop=True)

    print(f"\n{ohlc_code} rows  : {len(fut_df):,}")
    print(f"{yield_code} rows : {len(yld_df):,}")
    print(f"Merged rows  : {len(merged):,}")
    print(f"Rows dropped : {max(len(fut_df), len(yld_df)) - len(merged):,}")

    merged = check_integrity(merged, f"{prefix}_{yield_code}_1d")

    print(f"\nSample (last 5 rows):")
    sample_cols = [
        "Timestamp",
        f"{prefix}_Close",
        f"{prefix}_Volume",
        f"{yield_code}_Close",
    ]
    sample_cols = [c for c in sample_cols if c in merged.columns]
    print(merged[sample_cols].tail().to_string(index=False))

    merged.to_csv(merged_path, index=False)
    print(f"\nSaved: {merged_path}")

    return merged


def main():
    parser = argparse.ArgumentParser(description="Download OHLC data for instruments")
    parser.add_argument("--instrument", type=str, help="Instrument prefix (e.g. ZN, ZF)")
    parser.add_argument("--all", action="store_true", help="Download all instruments")
    args = parser.parse_args()

    if args.all:
        for prefix in INSTRUMENTS.keys():
            cfg = get_instrument(prefix)
            download_instrument(cfg)
    elif args.instrument:
        cfg = get_instrument(args.instrument)
        download_instrument(cfg)
    else:
        parser.print_help()
        print("\nAvailable instruments:")
        from config.instruments import list_instruments
        list_instruments()


if __name__ == "__main__":
    main()
