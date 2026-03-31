"""
scripts/verify_cot.py

Verifies CFTC TFF COT data is correctly mapped to each instrument.

Two checks:
    1. Search the CFTC API for the exact instrument names available
       for each futures product — so we can confirm our CFTC name strings
    2. If COT CSV already exists, sanity check the data looks right
       (date range, OI levels, positioning makes sense)

Run from the project root:
    python scripts/verify_cot.py
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import requests
import pandas as pd
from config.instruments import INSTRUMENTS, get_instrument

API_URL = "https://publicreporting.cftc.gov/resource/yw9f-hn96.json"

# Search terms to find the right CFTC names for each instrument
SEARCH_TERMS = {
    "ZT"  : ["2-YEAR", "2 YEAR", "TWO YEAR", "UST 2"],
    "ZF"  : ["5-YEAR", "5 YEAR", "FIVE YEAR", "UST 5"],
    "ZN"  : ["10-YEAR", "10 YEAR", "TEN YEAR", "UST 10"],
    "TN"  : ["ULTRA 10", "ULTRA-10", "UST ULTRA 10"],
    "ZB"  : ["TREASURY BOND", "T-BOND", "UST BOND", "U.S. TREASURY BOND"],
}

# Expected OI ranges (rough sanity — millions of contracts)
OI_RANGES = {
    "ZT"  : (500_000,  6_000_000),
    "ZF"  : (200_000,  4_000_000),
    "ZN"  : (1_000_000, 6_000_000),
    "TN"  : (100_000,  1_500_000),
    "ZB"  : (100_000,  2_000_000),
}


def search_cftc_names(search_terms: list) -> list:
    """Search CFTC API for instrument names matching any of the search terms."""
    found = set()
    for term in search_terms:
        params = {
            "$where" : (f"UPPER(market_and_exchange_names) LIKE "
                        f"'%{term.upper()}%' "
                        f"AND market_and_exchange_names LIKE '%BOARD OF TRADE%'"),
            "$select": "market_and_exchange_names",
            "$limit" : 5000,
        }
        try:
            r = requests.get(API_URL, params=params, timeout=30)
            r.raise_for_status()
            rows = r.json()
            for row in rows:
                found.add(row["market_and_exchange_names"])
        except Exception as e:
            print(f"    Search error for '{term}': {e}")

    return sorted(found)


def check_cot_file(cfg: dict) -> bool:
    """Check existing COT CSV if it exists."""
    p        = cfg["prefix"]
    cot_path = os.path.join(ROOT, "data", "cot", f"{p}_COT_TFF.csv")

    if not os.path.exists(cot_path):
        print(f"  COT file : NOT FOUND — run download_cot.py --instrument {p}")
        return False

    df = pd.read_csv(cot_path, parse_dates=["Timestamp"])
    print(f"  COT file : {len(df):,} rows | "
          f"{df['Timestamp'].min().date()} → {df['Timestamp'].max().date()}")

    # OI sanity
    oi_col = f"{p}_COT_OpenInterest"
    if oi_col in df.columns:
        oi_min = df[oi_col].min()
        oi_max = df[oi_col].max()
        oi_now = df[oi_col].iloc[-1]
        print(f"  OI range : {oi_min:,.0f} – {oi_max:,.0f}  "
              f"(current: {oi_now:,.0f})")

        if p in OI_RANGES:
            lo, hi = OI_RANGES[p]
            if oi_max < lo or oi_min > hi:
                print(f"  ✗ OI outside expected range [{lo:,} – {hi:,}]")
                print(f"    Possible wrong instrument mapped!")
                return False
            else:
                print(f"  ✓ OI within expected range")

    # Positioning sanity — lev net should swing between long and short
    lev_col = f"{p}_COT_LevMoney_Net"
    if lev_col in df.columns:
        lev_min = df[lev_col].min()
        lev_max = df[lev_col].max()
        lev_now = df[lev_col].iloc[-1]
        print(f"  LevMoney : min={lev_min:,.0f}  max={lev_max:,.0f}  "
              f"current={lev_now:,.0f}")

        if lev_min >= 0:
            print(f"  ✗ WARNING: LevMoney never short — "
                  f"possible data issue")
        elif lev_max <= 0:
            print(f"  ✗ WARNING: LevMoney never long — "
                  f"possible data issue")
        else:
            print(f"  ✓ LevMoney swings both long and short — expected")

    # Recent data check
    days_stale = (pd.Timestamp.now() - df["Timestamp"].max()).days
    if days_stale > 14:
        print(f"  ✗ WARNING: COT data is {days_stale} days old — "
              f"consider updating")
    else:
        print(f"  ✓ COT data is current ({days_stale} days old)")

    return True


def main():
    print("="*65)
    print("COT DATA VERIFICATION")
    print("="*65)

    for prefix in INSTRUMENTS.keys():
        cfg = get_instrument(prefix)
        print(f"\n{'='*65}")
        print(f"  {prefix} — {cfg['description']}")
        print(f"{'='*65}")

        # ── Step 1: Search CFTC API for matching names ────────
        print(f"\n  Configured CFTC names:")
        for name in cfg["cftc_names"]:
            print(f"    '{name}'")

        print(f"\n  Searching CFTC API for matches...")
        if prefix in SEARCH_TERMS:
            found = search_cftc_names(SEARCH_TERMS[prefix])
            if found:
                print(f"  Names found on CFTC ({len(found)}):")
                for name in found:
                    configured = name in cfg["cftc_names"]
                    marker = "✓ configured" if configured else "  not configured"
                    print(f"    [{marker}] '{name}'")

                # Check if our configured names were found
                for configured_name in cfg["cftc_names"]:
                    if configured_name not in found:
                        print(f"  ✗ WARNING: '{configured_name}' "
                              f"NOT found in CFTC API")
                    else:
                        print(f"  ✓ '{configured_name}' confirmed in CFTC API")
            else:
                print(f"  ✗ No matches found — check search terms")
        else:
            print(f"  No search terms configured for {prefix}")

        # ── Step 2: Check existing COT file ──────────────────
        print(f"\n  COT file check:")
        check_cot_file(cfg)

    print(f"\n{'='*65}")
    print("DONE")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
