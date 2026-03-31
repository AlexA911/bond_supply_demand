"""
scripts/download_cot.py

Downloads CFTC TFF COT data for configured instruments.

Usage:
    python scripts/download_cot.py --instrument ZN
    python scripts/download_cot.py --all
    python scripts/download_cot.py --instrument ZN --full-refresh
"""

import sys
import os
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import requests
import pandas as pd
import time
from config.instruments import get_instrument, INSTRUMENTS

API_URL   = "https://publicreporting.cftc.gov/resource/yw9f-hn96.json"
PAGE_SIZE = 100000

COL_MAP = {
    "report_date_as_yyyy_mm_dd"   : "Timestamp",
    "open_interest_all"           : "OpenInterest",
    "dealer_positions_long_all"   : "Dealer_Long",
    "dealer_positions_short_all"  : "Dealer_Short",
    "dealer_positions_spread_all" : "Dealer_Spread",
    "asset_mgr_positions_long"    : "AssetMgr_Long",
    "asset_mgr_positions_short"   : "AssetMgr_Short",
    "asset_mgr_positions_spread"  : "AssetMgr_Spread",
    "lev_money_positions_long"    : "LevMoney_Long",
    "lev_money_positions_short"   : "LevMoney_Short",
    "lev_money_positions_spread"  : "LevMoney_Spread",
    "other_rept_positions_long"   : "Other_Long",
    "other_rept_positions_short"  : "Other_Short",
    "change_in_open_interest_all" : "OI_Change",
}


def get_last_date(prefix):
    path = os.path.join(ROOT, "data", "cot", f"{prefix}_COT_TFF.csv")
    try:
        df   = pd.read_csv(path, usecols=["Timestamp"], parse_dates=["Timestamp"])
        last = df["Timestamp"].max()
        print(f"  Existing file found — last date: {last.date()}")
        return last.strftime("%Y-%m-%dT%H:%M:%S.000")
    except FileNotFoundError:
        print(f"  No existing file — full download")
        return None


def fetch_all_pages(cftc_names, start_date, after_date=None):
    all_rows = []
    for cftc_name in cftc_names:
        offset = 0
        page   = 1

        if after_date:
            where = (f"market_and_exchange_names = '{cftc_name}' "
                     f"AND report_date_as_yyyy_mm_dd > '{after_date}'")
        else:
            where = (f"market_and_exchange_names = '{cftc_name}' "
                     f"AND report_date_as_yyyy_mm_dd >= '{start_date}'")

        print(f"  [{cftc_name}]")
        while True:
            params = {
                "$where" : where,
                "$order" : "report_date_as_yyyy_mm_dd ASC",
                "$limit" : PAGE_SIZE,
                "$offset": offset,
            }
            print(f"    Page {page} (offset={offset})... ", end="", flush=True)
            try:
                r = requests.get(API_URL, params=params, timeout=30)
                r.raise_for_status()
                rows = r.json()
            except Exception as e:
                print(f"ERROR ({e})")
                break

            print(f"{len(rows)} rows")
            if not rows:
                break

            all_rows.extend(rows)
            if len(rows) < PAGE_SIZE:
                break

            offset += PAGE_SIZE
            page   += 1
            time.sleep(0.5)

    return pd.DataFrame(all_rows)


def parse_instrument(raw, prefix):
    available = {k: v for k, v in COL_MAP.items() if k in raw.columns}
    df = raw[list(available.keys())].rename(columns=available).copy()

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    numeric_cols = [c for c in df.columns if c != "Timestamp"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    if {"LevMoney_Long", "LevMoney_Short"}.issubset(df.columns):
        df["LevMoney_Net"] = df["LevMoney_Long"] - df["LevMoney_Short"]
    if {"AssetMgr_Long", "AssetMgr_Short"}.issubset(df.columns):
        df["AssetMgr_Net"] = df["AssetMgr_Long"] - df["AssetMgr_Short"]
    if {"Dealer_Long", "Dealer_Short"}.issubset(df.columns):
        df["Dealer_Net"] = df["Dealer_Long"] - df["Dealer_Short"]

    df = df.sort_values("Timestamp").reset_index(drop=True)
    df = df.add_prefix(f"{prefix}_COT_").rename(
        columns={f"{prefix}_COT_Timestamp": "Timestamp"}
    )
    return df


def check_integrity(df, label):
    dupes = df.duplicated(subset=["Timestamp"]).sum()
    nulls = df.isnull().sum().sum()
    print(f"  [{label}] rows={len(df):,}  duplicates={dupes}  nulls={nulls}")
    if dupes > 0:
        df = df.drop_duplicates(subset=["Timestamp"])
    return df


def download_cot(cfg, full_refresh=False):
    prefix     = cfg["prefix"]
    cftc_names = cfg["cftc_names"]
    start_date = cfg["cot_start"]

    print(f"\n{'='*55}")
    print(f"COT Download: {prefix} — {cfg['description']}")
    print(f"Mode: {'FULL REFRESH' if full_refresh else 'UPDATE'}")
    print(f"{'='*55}")

    after_date = None if full_refresh else get_last_date(prefix)
    raw        = fetch_all_pages(cftc_names, start_date, after_date)

    if raw.empty:
        if after_date:
            print(f"  Already up to date")
        else:
            print(f"  WARN: No data returned — check CFTC names:")
            for name in cftc_names:
                print(f"    '{name}'")
        return None

    new_df = parse_instrument(raw, prefix)

    if after_date:
        existing_path = os.path.join(ROOT, "data", "cot", f"{prefix}_COT_TFF.csv")
        existing      = pd.read_csv(existing_path, parse_dates=["Timestamp"])
        combined      = pd.concat([existing, new_df], ignore_index=True)
        combined      = combined.drop_duplicates(subset=["Timestamp"])
        combined      = combined.sort_values("Timestamp").reset_index(drop=True)
        df            = check_integrity(combined, f"{prefix}_COT")
    else:
        df = check_integrity(new_df, f"{prefix}_COT")

    out_path = os.path.join(ROOT, "data", "cot", f"{prefix}_COT_TFF.csv")
    df.to_csv(out_path, index=False)

    print(f"  Saved : {out_path}")
    print(f"  Range : {df['Timestamp'].min().date()} → "
          f"{df['Timestamp'].max().date()}")

    cols = ["Timestamp",
            f"{prefix}_COT_LevMoney_Net",
            f"{prefix}_COT_AssetMgr_Net",
            f"{prefix}_COT_OpenInterest"]
    cols = [c for c in cols if c in df.columns]
    print(f"  Sample (last 3 rows):")
    print(df[cols].tail(3).to_string(index=False))

    return df


def main():
    parser = argparse.ArgumentParser(description="Download COT data for instruments")
    parser.add_argument("--instrument", type=str, help="Instrument prefix")
    parser.add_argument("--all", action="store_true", help="Download all instruments")
    parser.add_argument("--full-refresh", action="store_true",
                        help="Re-download from scratch")
    args = parser.parse_args()

    if args.all:
        for prefix in INSTRUMENTS.keys():
            cfg = get_instrument(prefix)
            download_cot(cfg, full_refresh=args.full_refresh)
    elif args.instrument:
        cfg = get_instrument(args.instrument)
        download_cot(cfg, full_refresh=args.full_refresh)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
