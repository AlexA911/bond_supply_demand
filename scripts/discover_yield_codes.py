"""
scripts/discover_yield_codes.py

Queries the QH API to find available yield codes.
Run this to confirm the correct yield_code for each instrument
before running the full pipeline.

Usage:
    python scripts/discover_yield_codes.py
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from api.qh_api import get_ohlc_products, get_ohlc_v2

def discover():
    print("Fetching all available OHLC products from QH API...")
    products = get_ohlc_products()
    print(f"Total products: {len(products)}\n")

    # Filter for likely yield/rate codes
    keywords = ["YR", "YEAR", "BOND", "RATE", "TNX", "TY", "ZN", "ZB",
                "ZF", "ZT", "TN", "US", "GB", "DE", "JP"]

    print("── Likely yield / rate products ─────────────────────")
    matches = [p for p in products
               if any(kw in p.upper() for kw in keywords)]
    for p in sorted(matches):
        print(f"  {p}")

    # Quick test of likely US yield codes
    print("\n── Testing likely US yield codes ─────────────────────")
    candidates = [
        "US2YR", "US3YR", "US5YR", "US7YR", "US10YR",
        "US20YR", "US30YR", "TNX", "TYX",
    ]
    for code in candidates:
        raw = get_ohlc_v2(products=[code], time_intervals="1d", count=2)
        if isinstance(raw, list) and len(raw) > 0:
            latest = raw[0]
            print(f"  {code:<12} ✓  latest close={latest.get('close')}  "
                  f"date={latest.get('time')}")
        else:
            print(f"  {code:<12} ✗  not found")

    # Test the futures codes
    print("\n── Testing futures OHLC codes ────────────────────────")
    futures = ["TY", "TU", "FV", "TN", "ZB", "ZN", "ZF", "ZT", "US"]
    for code in futures:
        raw = get_ohlc_v2(products=[code], time_intervals="1d", count=2)
        if isinstance(raw, list) and len(raw) > 0:
            latest = raw[0]
            print(f"  {code:<12} ✓  latest close={latest.get('close')}  "
                  f"date={latest.get('time')}")
        else:
            print(f"  {code:<12} ✗  not found or error: {raw}")


if __name__ == "__main__":
    discover()
