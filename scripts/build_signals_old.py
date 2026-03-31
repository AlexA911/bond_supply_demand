"""
scripts/build_signals.py

Builds standardised positioning signals, return variables, and interaction
features from the ZN features dataset.

Key design decisions:
- COT data is shifted forward 3 days to reflect Friday publication of
  Tuesday positioning data. This eliminates look-ahead bias.
- Signal set is reduced to 5 core factors plus a composite pressure score.
- Hypothesis tests are run on the pressure score and core signals.

Output: data/merged/ZN_signals_1d.csv

Run from the project root:
    python scripts/build_signals.py
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np
from utils import check_integrity

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────

IN_PATH  = os.path.join(ROOT, "data", "merged", "ZN_features_1d.csv")
OUT_PATH = os.path.join(ROOT, "data", "merged", "ZN_signals_1d.csv")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

ROLL_WINDOW  = 260   # ~1 trading year
ROLL_VOL     = 20    # 20 day vol window
COT_LAG      = 3     # Trading days: Tuesday position → Friday release

# Core signal set — kept tight deliberately
CORE_SIGNALS = [
    "ZN_LevMoney_Z",        # Positioning level
    "ZN_LevMoney_Chg_4w",   # Positioning build/unwind
    "ZN_Lev_vs_AssetMgr_Z", # Crowdedness
    "US10YR_Z",             # Yield macro driver
    "ZN_Vol_Z",             # Market regime
]

# COT-derived columns that need the look-ahead lag applied
COT_SIGNAL_COLS = [
    "ZN_COT_LevMoney_Net_Pct",
    "ZN_COT_AssetMgr_Net_Pct",
    "ZN_COT_Dealer_Net_Pct",
    "ZN_COT_LevMoney_Net",
    "ZN_COT_AssetMgr_Net",
    "ZN_COT_Dealer_Net",
    "ZN_COT_OpenInterest",
    "ZN_COT_OI_Change",
    "ZN_COT_LevMoney_Net_Chg",
    "ZN_COT_AssetMgr_Net_Chg",
    "ZN_COT_Dealer_Net_Chg",
]


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def z_score(series: pd.Series, window: int) -> pd.Series:
    """Rolling z-score."""
    mean = series.rolling(window).mean()
    std  = series.rolling(window).std()
    return (series - mean) / std


def pct_rank(series: pd.Series, window: int) -> pd.Series:
    """Rolling percentile rank — more robust than z-score for non-normal data."""
    return series.rolling(window).rank(pct=True)


# ─────────────────────────────────────────────
# STEP 1 — FIX COT TIMING (look-ahead bias)
# ─────────────────────────────────────────────

def apply_cot_lag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Shift all COT-derived columns forward by COT_LAG trading days.
    COT reports Tuesday positioning but is released Friday — a 3 day lag.
    Without this, any signal built from COT data has look-ahead bias.
    """
    print(f"\n--- Applying COT lag ({COT_LAG} trading days) ---")
    cols_to_lag = [c for c in COT_SIGNAL_COLS if c in df.columns]
    df[cols_to_lag] = df[cols_to_lag].shift(COT_LAG)
    print(f"  Shifted {len(cols_to_lag)} COT columns forward by {COT_LAG} days")
    print(f"  NOTE: First {COT_LAG} rows of COT data are now NaN (correct behaviour)")
    return df


# ─────────────────────────────────────────────
# STEP 2 — BUILD CORE SIGNALS
# ─────────────────────────────────────────────

def build_positioning_signals(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Positioning signals ---")

    # Z-scores
    df["ZN_LevMoney_Z"]        = z_score(df["ZN_COT_LevMoney_Net_Pct"],  ROLL_WINDOW)
    df["ZN_AssetMgr_Z"]        = z_score(df["ZN_COT_AssetMgr_Net_Pct"],  ROLL_WINDOW)
    df["ZN_Dealer_Z"]          = z_score(df["ZN_COT_Dealer_Net_Pct"],     ROLL_WINDOW)
    print("  + LevMoney_Z, AssetMgr_Z, Dealer_Z")

    # Percentile ranks
    df["ZN_LevMoney_Rank"]     = pct_rank(df["ZN_COT_LevMoney_Net_Pct"], ROLL_WINDOW)
    df["ZN_AssetMgr_Rank"]     = pct_rank(df["ZN_COT_AssetMgr_Net_Pct"], ROLL_WINDOW)
    print("  + LevMoney_Rank, AssetMgr_Rank")

    # 4 week positioning change
    df["ZN_LevMoney_Chg_4w"]   = df["ZN_COT_LevMoney_Net_Pct"].diff(4)
    df["ZN_AssetMgr_Chg_4w"]   = df["ZN_COT_AssetMgr_Net_Pct"].diff(4)
    print("  + LevMoney_Chg_4w, AssetMgr_Chg_4w")

    # Crowdedness — lev funds vs asset managers
    df["ZN_Lev_vs_AssetMgr"]   = (
        df["ZN_COT_LevMoney_Net_Pct"] - df["ZN_COT_AssetMgr_Net_Pct"]
    )
    df["ZN_Lev_vs_AssetMgr_Z"] = z_score(df["ZN_Lev_vs_AssetMgr"], ROLL_WINDOW)
    print("  + Lev_vs_AssetMgr, Lev_vs_AssetMgr_Z")

    return df


def build_return_variables(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Return variables ---")

    df["ZN_Ret_1d"]      = df["ZN_Close"].pct_change()
    df["ZN_Ret_5d"]      = df["ZN_Close"].pct_change(5)
    df["ZN_Fwd_Ret_5d"]  = df["ZN_Ret_1d"].rolling(5).sum().shift(-5)
    df["ZN_Fwd_Ret_10d"] = df["ZN_Ret_1d"].rolling(10).sum().shift(-10)
    print("  + Ret_1d, Ret_5d, Fwd_Ret_5d, Fwd_Ret_10d")

    df["ZN_Vol_20d"]     = df["ZN_Ret_1d"].rolling(ROLL_VOL).std()
    df["ZN_Vol_Z"]       = z_score(df["ZN_Vol_20d"], ROLL_WINDOW)
    print("  + Vol_20d, Vol_Z")

    return df


def build_yield_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Yield features ---")

    df["US10YR_Chg_1d"] = df["US10YR_Close"].diff(1)
    df["US10YR_Chg_5d"] = df["US10YR_Close"].diff(5)
    df["US10YR_Z"]      = z_score(df["US10YR_Close"], ROLL_WINDOW)
    df["US10YR_Rank"]   = pct_rank(df["US10YR_Close"], ROLL_WINDOW)
    print("  + US10YR_Chg_1d, US10YR_Chg_5d, US10YR_Z, US10YR_Rank")

    df["ZN_Yield_Divergence"] = df["ZN_Ret_1d"] + (df["US10YR_Chg_1d"] / 100)
    print("  + ZN_Yield_Divergence")

    return df


def build_interaction_signals(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Interaction signals ---")

    # Short squeeze proxy
    df["ZN_Squeeze"]      = df["ZN_LevMoney_Z"] * df["ZN_Ret_1d"]
    print("  + ZN_Squeeze (lev_z * ret_1d)")

    # Positioning momentum
    df["ZN_PosMomentum"]  = df["ZN_LevMoney_Chg_4w"] * df["ZN_Ret_5d"]
    print("  + ZN_PosMomentum (lev_chg_4w * ret_5d)")

    # Yield vs positioning
    df["ZN_YieldPos"]     = df["ZN_LevMoney_Z"] * df["US10YR_Z"]
    print("  + ZN_YieldPos (lev_z * yield_z)")

    # OI / price proxy — real-time position building between COT updates
    if "ZN_COT_OI_Change" in df.columns:
        df["ZN_OI_Price"] = df["ZN_Ret_1d"] * df["ZN_COT_OI_Change"]
        print("  + ZN_OI_Price (ret_1d * oi_change)")

    return df


# ─────────────────────────────────────────────
# STEP 3 — PRESSURE SCORE
# ─────────────────────────────────────────────

def build_pressure_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simple composite score from the 5 core signals.
    High positive = bond cheapening risk (bearish bonds)
    High negative = bond richening risk (bullish bonds)
    Each signal is re-normalised before averaging to ensure equal weighting.
    """
    print("\n--- Pressure score ---")

    available = [c for c in CORE_SIGNALS if c in df.columns]
    missing   = [c for c in CORE_SIGNALS if c not in df.columns]

    if missing:
        print(f"  WARNING: Missing signals: {missing}")

    # Re-normalise each signal to unit scale before combining
    normed = pd.DataFrame()
    for col in available:
        normed[col] = z_score(df[col], ROLL_WINDOW)

    df["ZN_Pressure"] = normed.mean(axis=1)
    df["ZN_Pressure_Rank"] = pct_rank(df["ZN_Pressure"], ROLL_WINDOW)

    print(f"  + ZN_Pressure (mean of {len(available)} signals)")
    print(f"  + ZN_Pressure_Rank")
    print(f"  Current pressure score : {df['ZN_Pressure'].iloc[-1]:.4f}")
    print(f"  Current pressure rank  : {df['ZN_Pressure_Rank'].iloc[-1]:.4f}")

    return df


# ─────────────────────────────────────────────
# STEP 4 — HYPOTHESIS TESTS
# ─────────────────────────────────────────────

def test_hypotheses(df: pd.DataFrame):
    clean = df[["ZN_LevMoney_Z", "ZN_Pressure", "ZN_Fwd_Ret_5d"]].dropna()

    # Test 1: Lev fund z-score regimes
    print("\n--- Hypothesis 1: Lev fund positioning regimes → 5d fwd return ---")
    extreme_short = clean["ZN_LevMoney_Z"] < -1.5
    extreme_long  = clean["ZN_LevMoney_Z"] >  1.5
    neutral       = ~extreme_short & ~extreme_long

    h1 = pd.DataFrame({
        "Regime"         : ["Extreme Short (<-1.5)", "Neutral", "Extreme Long (>1.5)"],
        "N_obs"          : [extreme_short.sum(), neutral.sum(), extreme_long.sum()],
        "Mean_Fwd_5d_Pct": [
            clean.loc[extreme_short, "ZN_Fwd_Ret_5d"].mean() * 100,
            clean.loc[neutral,       "ZN_Fwd_Ret_5d"].mean() * 100,
            clean.loc[extreme_long,  "ZN_Fwd_Ret_5d"].mean() * 100,
        ],
    })
    print(h1.to_string(index=False))

    # Test 2: Pressure score quintiles
    print("\n--- Hypothesis 2: Pressure score quintiles → 5d fwd return ---")
    try:
        clean["pressure_bucket"] = pd.qcut(clean["ZN_Pressure"], 5, labels=[
            "Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"
        ])
        h2 = (
            clean.groupby("pressure_bucket", observed=True)["ZN_Fwd_Ret_5d"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "Mean_Fwd_5d", "count": "N_obs"})
        )
        h2["Mean_Fwd_5d_Pct"] = (h2["Mean_Fwd_5d"] * 100).round(4)
        print(h2[["N_obs", "Mean_Fwd_5d_Pct"]].to_string())
        print("\nIf signal works: Q1 → positive returns, Q5 → negative returns")
    except Exception as e:
        print(f"  Could not run pressure quintile test: {e}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def build_signals():
    print(f"Loading features dataset...")
    df = pd.read_csv(IN_PATH, parse_dates=["Timestamp"])
    print(f"  {len(df):,} rows | {df['Timestamp'].min().date()} → {df['Timestamp'].max().date()}")

    df = apply_cot_lag(df)
    df = build_positioning_signals(df)
    df = build_return_variables(df)
    df = build_yield_features(df)
    df = build_interaction_signals(df)
    df = build_pressure_score(df)

    test_hypotheses(df)

    df = check_integrity(df, "ZN_signals_1d")

    print(f"\nFinal shape : {df.shape}")
    print(f"\nSample (last 5 rows):")
    sample_cols = [
        "Timestamp",
        "ZN_Close",
        "US10YR_Close",
        "ZN_LevMoney_Z",
        "ZN_LevMoney_Rank",
        "ZN_Pressure",
        "ZN_Pressure_Rank",
        "ZN_Fwd_Ret_5d",
    ]
    sample_cols = [c for c in sample_cols if c in df.columns]
    print(df[sample_cols].tail().to_string(index=False))

    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    build_signals()
```

