"""
scripts/build_signals.py

Builds signals with train/test split for a configured instrument.

Train : 2006-2015
Test  : 2016-2026

Usage:
    python scripts/build_signals.py --instrument ZN
    python scripts/build_signals.py --all
"""

import sys
import os
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np
from config.instruments import get_instrument, INSTRUMENTS
from utils import check_integrity

# Train/test splits per instrument
# TN uses a shorter split as it only launched Jan 2016
SPLITS = {
    "ZT"  : ("2015-12-31", "2016-01-01"),   # standard
    "ZF"  : ("2015-12-31", "2016-01-01"),   # standard
    "ZN"  : ("2015-12-31", "2016-01-01"),   # standard — validated
    "ZB"  : ("2015-12-31", "2016-01-01"),   # standard
    "TN"  : ("2019-12-31", "2020-01-01"),   # shorter — data only from 2016
}
DEFAULT_SPLIT = ("2015-12-31", "2016-01-01")

ROLL_WINDOW  = 260
ROLL_VOL     = 20
CLIP_VAL     = 3.0
IC_TARGET    = "Fwd_Ret_10d"   # suffix — prefixed per instrument
HORIZONS_SFX = ["Fwd_Ret_5d", "Fwd_Ret_10d", "Fwd_Ret_20d"]


def z_score(series, window):
    return (series - series.rolling(window).mean()) / series.rolling(window).std()


def pct_rank(series, window):
    return series.rolling(window).rank(pct=True)


def quintile_test(df, signal, target):
    clean = df[[signal, target]].dropna()
    if len(clean) < 100:
        return None
    try:
        clean = clean.copy()
        clean["bucket"] = pd.qcut(clean[signal], 5,
                                   labels=["Q1","Q2","Q3","Q4","Q5"])
        result = (
            clean.groupby("bucket", observed=True)[target]
            .agg(["mean", "count"])
            .rename(columns={"mean": "Mean_Ret_Pct", "count": "N"})
        )
        result["Mean_Ret_Pct"] = (result["Mean_Ret_Pct"] * 100).round(4)
        return result
    except Exception:
        return None


def build_signals_full(df, cfg):
    p = cfg["prefix"]
    y = cfg["yield_code"]

    print(f"\n--- Building signals ({p}) ---")

    # Positioning z-scores
    for group in ["LevMoney", "AssetMgr", "Dealer"]:
        pct_col = f"{p}_COT_{group}_Net_Pct"
        if pct_col in df.columns:
            df[f"{p}_{group}_Z"]    = z_score(df[pct_col], ROLL_WINDOW)
            df[f"{p}_{group}_Rank"] = pct_rank(df[pct_col], ROLL_WINDOW)
            df[f"{p}_{group}_Chg_4w"] = df[pct_col].diff(4)

    # Lev vs Asset Mgr spread
    lev_pct = f"{p}_COT_LevMoney_Net_Pct"
    ast_pct = f"{p}_COT_AssetMgr_Net_Pct"
    if {lev_pct, ast_pct}.issubset(df.columns):
        df[f"{p}_Lev_vs_AssetMgr"]   = df[lev_pct] - df[ast_pct]
        df[f"{p}_Lev_vs_AssetMgr_Z"] = z_score(df[f"{p}_Lev_vs_AssetMgr"],
                                                ROLL_WINDOW)

    # Returns
    close = f"{p}_Close"
    df[f"{p}_Ret_1d"]      = df[close].pct_change()
    df[f"{p}_Ret_5d"]      = df[close].pct_change(5)
    df[f"{p}_Fwd_Ret_5d"]  = df[f"{p}_Ret_1d"].rolling(5).sum().shift(-5)
    df[f"{p}_Fwd_Ret_10d"] = df[f"{p}_Ret_1d"].rolling(10).sum().shift(-10)
    df[f"{p}_Fwd_Ret_20d"] = df[f"{p}_Ret_1d"].rolling(20).sum().shift(-20)
    df[f"{p}_Vol_20d"]     = df[f"{p}_Ret_1d"].rolling(ROLL_VOL).std()
    df[f"{p}_Vol_Z"]       = z_score(df[f"{p}_Vol_20d"], ROLL_WINDOW)

    # Yield features
    yclose = f"{y}_Close"
    if yclose in df.columns:
        df[f"{y}_Chg_1d"] = df[yclose].diff(1)
        df[f"{y}_Chg_5d"] = df[yclose].diff(5)
        df[f"{y}_Z"]      = z_score(df[yclose], ROLL_WINDOW)
        df[f"{y}_Rank"]   = pct_rank(df[yclose], ROLL_WINDOW)

    print(f"  + All signals built causally")
    return df


def get_split(cfg):
    """Return (train_end, test_start) for this instrument."""
    prefix = cfg["prefix"]
    return SPLITS.get(prefix, DEFAULT_SPLIT)


def derive_signal_signs(train, cfg):
    p          = cfg["prefix"]
    y          = cfg["yield_code"]
    ic_target  = f"{p}_{IC_TARGET}"

    core_signals = [
        f"{p}_LevMoney_Z",
        f"{p}_LevMoney_Chg_4w",
        f"{p}_Lev_vs_AssetMgr_Z",
        f"{y}_Z",
        f"{p}_Vol_Z",
    ]
    available = [c for c in core_signals if c in train.columns]

    print(f"\n--- Deriving signal signs from TRAIN (2006-2015) ---")
    print(f"  {'Signal':<35} {'IC':>8}  Direction")
    print(f"  {'-'*35} {'-'*8}  {'-'*20}")

    signal_signs = {}
    for s in available:
        clean = train[[s, ic_target]].dropna()
        if len(clean) < 50:
            continue
        ic   = clean[s].corr(clean[ic_target])
        sign = 1 if ic > 0 else -1
        signal_signs[s] = sign
        direction = "momentum (+)" if ic > 0 else "contrarian (-)"
        print(f"  {s:<35} {ic:>+8.4f}  {direction}")

    return signal_signs, available


def build_pressure_score(df, signal_signs, cfg):
    p = cfg["prefix"]

    print(f"\n--- Building pressure score ({p}) ---")
    df[f"{p}_Pressure"] = 0.0
    for s, sign in signal_signs.items():
        df[f"{p}_Pressure"] += sign * df[s].clip(-CLIP_VAL, CLIP_VAL)
    df[f"{p}_Pressure"] /= len(signal_signs)
    df[f"{p}_Pressure_Rank"] = pct_rank(df[f"{p}_Pressure"], ROLL_WINDOW)

    print(f"  Signs   : {list(signal_signs.values())}")
    print(f"  Current : {df[f'{p}_Pressure'].iloc[-1]:.4f}  "
          f"(rank: {df[f'{p}_Pressure_Rank'].iloc[-1]:.4f})")
    return df


def evaluate(df, cfg):
    p          = cfg["prefix"]
    ic_target  = f"{p}_{IC_TARGET}"
    pressure   = f"{p}_Pressure"

    train_end, test_start = get_split(cfg)
    train = df[df["Timestamp"] <= train_end]
    test  = df[df["Timestamp"] >= test_start]

    print(f"\n{'='*55}")
    print(f"TRAIN vs TEST: {p}")
    print(f"{'='*55}")
    print(f"  Train: {len(train):,} days  "
          f"Test: {len(test):,} days")

    print(f"\n── Pressure score IC across horizons ────────────────")
    print(f"  {'Horizon':<22} {'Train IC':>10} {'Test IC':>10} "
          f"{'Decay':>10} {'Verdict':>10}")
    print(f"  {'-'*22} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for sfx in HORIZONS_SFX:
        horizon = f"{p}_{sfx}"
        if horizon not in df.columns:
            continue
        t_ic  = train[pressure].corr(train[horizon])
        te_ic = test[pressure].corr(test[horizon])
        decay = te_ic - t_ic
        verdict = (
            "✓ holds"    if te_ic > 0.03 else
            "~ marginal" if te_ic > 0.01 else
            "✗ fails"
        )
        print(f"  {sfx:<22} {t_ic:>+10.4f} {te_ic:>+10.4f} "
              f"{decay:>+10.4f} {verdict:>10}")

    # Annual IC
    print(f"\n── Annual IC (pressure vs {IC_TARGET}) ──────────────")
    df_ic = df[["Timestamp", pressure, f"{p}_{IC_TARGET}"]].dropna()
    df_ic = df_ic.set_index("Timestamp")
    annual = df_ic.groupby(df_ic.index.year).apply(
        lambda x: x[pressure].corr(x[f"{p}_{IC_TARGET}"])
    )
    for year, ic in annual.items():
        train_end, _ = get_split(cfg)
        period = "TRAIN" if str(year) <= train_end[:4] else "TEST "
        bar    = "█" * int(abs(ic) * 200)
        sign   = "+" if ic >= 0 else "-"
        print(f"  {year} [{period}]  IC={ic:+.4f}  {sign}{bar}")


def run_instrument(cfg):
    p = cfg["prefix"]
    y = cfg["yield_code"]

    in_path  = os.path.join(ROOT, "data", "merged", f"{p}_features_1d.csv")
    out_path = os.path.join(ROOT, "data", "merged", f"{p}_signals_1d.csv")

    print(f"\n{'='*55}")
    print(f"Building signals: {p} — {cfg['description']}")
    print(f"{'='*55}")

    df = pd.read_csv(in_path, parse_dates=["Timestamp"])
    print(f"  {len(df):,} rows | "
          f"{df['Timestamp'].min().date()} → {df['Timestamp'].max().date()}")

    train_end, test_start = get_split(cfg)
    print(f"  Train end  : {train_end}")
    print(f"  Test start : {test_start}")

    df    = build_signals_full(df, cfg)
    train = df[df["Timestamp"] <= train_end].copy()

    signal_signs, available = derive_signal_signs(train, cfg)
    df = build_pressure_score(df, signal_signs, cfg)
    evaluate(df, cfg)

    df = check_integrity(df, f"{p}_signals_1d")
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Build signals for instruments")
    parser.add_argument("--instrument", type=str, help="Instrument prefix")
    parser.add_argument("--all", action="store_true", help="Build all instruments")
    args = parser.parse_args()

    if args.all:
        for prefix in INSTRUMENTS.keys():
            cfg = get_instrument(prefix)
            run_instrument(cfg)
    elif args.instrument:
        cfg = get_instrument(args.instrument)
        run_instrument(cfg)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
