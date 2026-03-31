"""
config/instruments.py

Single source of truth for all instrument configurations.
All QH API codes confirmed from API discovery + internal code sheet.

To add a new instrument:
1. Add an entry to INSTRUMENTS dict
2. Run the full pipeline with --instrument <PREFIX>
"""

INSTRUMENTS = {

    "ZT": {
        "description"   : "2yr US Treasury Note Future",
        "ohlc_code"     : "TU",            # QH confirmed
        "yield_code"    : "US2YR",         # QH confirmed
        "prefix"        : "ZT",
        "point_value"   : 2000,
        "tick_size"     : 1/128,
        "ticks_per_pt"  : 128,
        "slippage_pts"  : 0.03125,         # 1/32nd
        "cftc_names"    : [
            "2-YEAR U.S. TREASURY NOTES - CHICAGO BOARD OF TRADE",
            "UST 2Y NOTE - CHICAGO BOARD OF TRADE",
        ],
        "cot_start"     : "2006-06-13",
    },

    # Z3N (3yr) excluded — very thin market, 3,527 day data gap, 
    # volume as low as 8 contracts. Not suitable for systematic trading.

    "ZF": {
        "description"   : "5yr US Treasury Note Future",
        "ohlc_code"     : "FV",            # QH confirmed
        "yield_code"    : "US5YR",         # QH confirmed
        "prefix"        : "ZF",
        "point_value"   : 1000,
        "tick_size"     : 1/128,
        "ticks_per_pt"  : 128,
        "slippage_pts"  : 0.0625,
        "cftc_names"    : [
            "5-YEAR U.S. TREASURY NOTES - CHICAGO BOARD OF TRADE",
            "UST 5Y NOTE - CHICAGO BOARD OF TRADE",
        ],
        "cot_start"     : "2006-06-13",
    },

    "ZN": {
        "description"   : "10yr US Treasury Note Future",
        "ohlc_code"     : "TY",            # QH confirmed
        "yield_code"    : "US10YR",        # QH confirmed
        "prefix"        : "ZN",
        "point_value"   : 1000,
        "tick_size"     : 1/64,
        "ticks_per_pt"  : 64,
        "slippage_pts"  : 0.0625,          # 2/32nds
        "cftc_names"    : [
            "10-YEAR U.S. TREASURY NOTES - CHICAGO BOARD OF TRADE",
            "UST 10Y NOTE - CHICAGO BOARD OF TRADE",
        ],
        "cot_start"     : "2006-06-13",
    },

    "TN": {
        "description"   : "Ultra 10yr Treasury Note Future",
        "ohlc_code"     : "TN",            # QH confirmed
        "yield_code"    : "US10YR",        # same underlying as ZN
        "prefix"        : "TN",
        "point_value"   : 1000,
        "tick_size"     : 1/64,
        "ticks_per_pt"  : 64,
        "slippage_pts"  : 0.0625,
        "cftc_names"    : [
            "ULTRA 10-YEAR U.S. T-NOTES - CHICAGO BOARD OF TRADE",  # pre-2022
            "ULTRA UST 10Y - CHICAGO BOARD OF TRADE",                # post-2022
        ],
        "cot_start"     : "2016-01-01",    # TN launched Jan 2016
    },

    "ZB": {
        "description"   : "30yr US Treasury Bond Future",
        "ohlc_code"     : "ZB",            # QH confirmed
        "yield_code"    : "US30YR",        # QH confirmed
        "prefix"        : "ZB",
        "point_value"   : 1000,
        "tick_size"     : 1/32,
        "ticks_per_pt"  : 32,
        "slippage_pts"  : 0.0625,
        "cftc_names"    : [
            "U.S. TREASURY BONDS - CHICAGO BOARD OF TRADE",
            "UST BOND - CHICAGO BOARD OF TRADE",
        ],
        "cot_start"     : "2006-06-13",
    },

}


def get_instrument(prefix: str) -> dict:
    """Return instrument config, raising clearly if not found."""
    prefix = prefix.upper()
    if prefix not in INSTRUMENTS:
        available = ", ".join(INSTRUMENTS.keys())
        raise ValueError(
            f"Unknown instrument '{prefix}'. Available: {available}"
        )
    cfg = INSTRUMENTS[prefix].copy()
    cfg["prefix"] = prefix
    return cfg


def list_instruments():
    """Print all configured instruments."""
    print(f"\n{'Prefix':<8} {'Description':<40} {'OHLC':>6} {'Yield':>8}")
    print(f"{'-'*8} {'-'*40} {'-'*6} {'-'*8}")
    for prefix, cfg in INSTRUMENTS.items():
        print(f"{prefix:<8} {cfg['description']:<40} "
              f"{cfg['ohlc_code']:>6} {cfg['yield_code']:>8}")


if __name__ == "__main__":
    list_instruments()