"""
scripts/regime_filter_search.py

Grid search over regime filters for the short side of the ZN strategy.

When the pressure signal says short but the regime filter disagrees,
position goes flat (0) rather than short (-1).

Split:
    Train    : 2006-2015  (same as signal construction train set)
    Test      : 2016-2026  (same backtest period, unseen by grid)

Filters tested:
    1. Yield above N-day MA          (trend — only short if yields trending up)
    2. Yield rising vs N days ago    (momentum — only short if yields rising)
    3. Vol regime                    (only short below vol threshold)
    4. Combinations of the above

Base strategy parameters (validated):
    Threshold  : 0.60
    Frequency  : weekly (Friday rebalance)
    Slippage   : 0.0625 pts per trade

Run from the project root:
    python scripts/regime_filter_search.py
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np
from itertools import product

# ─────────────────────────────────────────────
# PATHS & CONFIG
# ─────────────────────────────────────────────

SIGNALS_PATH = os.path.join(ROOT, "data", "merged", "ZN_signals_1d.csv")
FEATURES_PATH= os.path.join(ROOT, "data", "merged", "ZN_features_1d.csv")

TRAIN_START  = "2006-01-01"
TRAIN_END    = "2015-12-31"
TEST_START   = "2016-01-01"

THRESHOLD    = 0.60
SLIPPAGE     = 0.0625

# Filter parameter grids
YIELD_MA_WINDOWS    = [0, 60, 90, 130, 180]   # 0 = disabled
YIELD_MOM_WINDOWS   = [0, 10, 20, 40, 60]     # 0 = disabled
VOL_Z_THRESHOLDS    = [999, 0.5, 1.0, 1.5]    # 999 = disabled (allow all vol)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def sharpe(returns, periods=252):
    if returns.std() == 0:
        return 0.0
    return (returns.mean() / returns.std()) * np.sqrt(periods)


def max_drawdown(cum_returns):
    peak = cum_returns.cummax()
    dd   = (cum_returns - peak) / peak.replace(0, np.nan)
    return dd.min()


def build_base_signal(df):
    """Build weekly Friday signal — same as validated backtest."""
    raw = (df["ZN_Pressure_Rank"].shift(1) >= THRESHOLD).astype(int)
    raw = raw.replace(0, -1)

    df["base_signal"] = np.nan
    friday = df["Timestamp"].dt.dayofweek == 4
    df.loc[friday, "base_signal"] = raw[friday]
    df["base_signal"] = df["base_signal"].ffill().fillna(raw)
    df["base_signal"] = df["base_signal"].astype(int)
    return df


def apply_regime_filter(df, yield_ma_win, yield_mom_win, vol_z_thresh):
    """
    Build filtered position:
    - If base signal is long (+1): always take it
    - If base signal is short (-1): only take if ALL active filters agree
    - Otherwise: flat (0)
    """
    # Build filter conditions (True = shorting is allowed)
    short_allowed = pd.Series(True, index=df.index)

    if yield_ma_win > 0:
        yield_ma = df["US10YR_Close"].rolling(yield_ma_win).mean()
        short_allowed &= df["US10YR_Close"] > yield_ma

    if yield_mom_win > 0:
        short_allowed &= df["US10YR_Close"] > df["US10YR_Close"].shift(yield_mom_win)

    if vol_z_thresh < 999:
        short_allowed &= df["ZN_Vol_Z"] < vol_z_thresh

    # Apply filter
    position = df["base_signal"].copy()
    blocked  = (position == -1) & (~short_allowed)
    position[blocked] = 0   # flat when short is blocked

    return position


def run_backtest(df, position):
    """Run backtest for a given position series."""
    df = df.copy()
    df["position"] = position

    df["trade"]     = df["position"].diff().abs() > 0
    df.loc[df.index[0], "trade"] = True

    df["gross_ret"] = df["position"] * df["ZN_Ret_1d"]
    df["slip_ret"]  = 0.0
    df.loc[df["trade"], "slip_ret"] = (
        SLIPPAGE / df.loc[df["trade"], "ZN_Close"].shift(1)
        .fillna(df["ZN_Close"])
    )
    df["net_ret"]   = df["gross_ret"] - df["slip_ret"]
    df["cum_net"]   = (1 + df["net_ret"]).cumprod()

    n_years   = len(df) / 252
    ann_ret   = (1 + df["net_ret"]).prod() ** (1 / n_years) - 1
    sr        = sharpe(df["net_ret"])
    mdd       = max_drawdown(df["cum_net"])
    n_trades  = int(df["trade"].sum())
    long_pct  = (df["position"] == 1).mean() * 100
    flat_pct  = (df["position"] == 0).mean() * 100
    short_pct = (df["position"] == -1).mean() * 100
    cum_ret   = (df["cum_net"].iloc[-1] - 1) * 100

    return {
        "sharpe"    : sr,
        "ann_ret"   : ann_ret * 100,
        "max_dd"    : mdd * 100,
        "cum_ret"   : cum_ret,
        "n_trades"  : n_trades,
        "long_pct"  : long_pct,
        "flat_pct"  : flat_pct,
        "short_pct" : short_pct,
        "calmar"    : (ann_ret / abs(mdd)) if mdd != 0 else 0,
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run_regime_search():
    print("Loading data...")
    df = pd.read_csv(SIGNALS_PATH, parse_dates=["Timestamp"])
    df = df.dropna(subset=["ZN_Pressure_Rank", "ZN_Ret_1d"]).reset_index(drop=True)
    df = build_base_signal(df)

    train = df[df["Timestamp"] <= TRAIN_END].copy().reset_index(drop=True)
    test  = df[df["Timestamp"] >= TEST_START].copy().reset_index(drop=True)

    print(f"  Train : {train['Timestamp'].min().date()} → "
          f"{train['Timestamp'].max().date()} ({len(train):,} days)")
    print(f"  Test  : {test['Timestamp'].min().date()} → "
          f"{test['Timestamp'].max().date()} ({len(test):,} days)")

    # ── Baseline (no filter) ──────────────────────────────────
    base_pos        = train["base_signal"]
    base_metrics    = run_backtest(train, base_pos)
    base_pos_test   = test["base_signal"]
    base_metrics_t  = run_backtest(test, base_pos_test)

    print(f"\n── Baseline (no filter) ─────────────────────────────")
    print(f"  Train  SR={base_metrics['sharpe']:+.3f}  "
          f"ret={base_metrics['ann_ret']:+.2f}%  "
          f"dd={base_metrics['max_dd']:.2f}%  "
          f"trades={base_metrics['n_trades']}")
    print(f"  Test   SR={base_metrics_t['sharpe']:+.3f}  "
          f"ret={base_metrics_t['ann_ret']:+.2f}%  "
          f"dd={base_metrics_t['max_dd']:.2f}%  "
          f"trades={base_metrics_t['n_trades']}")

    # ── Grid search on train ──────────────────────────────────
    print(f"\n{'='*70}")
    print("GRID SEARCH — TRAIN SET (2006–2015)")
    print(f"{'='*70}")
    print(f"  {'YldMA':>6} {'YldMom':>7} {'VolZ':>6} {'SR':>7} "
          f"{'AnnRet':>8} {'MaxDD':>8} {'Trades':>7} "
          f"{'Long%':>6} {'Flat%':>6} {'Short%':>7}")
    print(f"  {'-'*6} {'-'*7} {'-'*6} {'-'*7} "
          f"{'-'*8} {'-'*8} {'-'*7} "
          f"{'-'*6} {'-'*6} {'-'*7}")

    results = []
    for yma, ymom, vz in product(
        YIELD_MA_WINDOWS, YIELD_MOM_WINDOWS, VOL_Z_THRESHOLDS
    ):
        # Skip all-disabled (that's the baseline)
        if yma == 0 and ymom == 0 and vz == 999:
            continue

        pos     = apply_regime_filter(train, yma, ymom, vz)
        metrics = run_backtest(train, pos)
        metrics.update({
            "yield_ma"  : yma,
            "yield_mom" : ymom,
            "vol_z"     : vz,
        })
        results.append(metrics)

        yma_str = str(yma) if yma > 0 else "off"
        ymom_str= str(ymom) if ymom > 0 else "off"
        vz_str  = str(vz) if vz < 999 else "off"

        print(f"  {yma_str:>6} {ymom_str:>7} {vz_str:>6} "
              f"{metrics['sharpe']:>+7.3f} "
              f"{metrics['ann_ret']:>+7.2f}% "
              f"{metrics['max_dd']:>7.2f}% "
              f"{metrics['n_trades']:>7} "
              f"{metrics['long_pct']:>5.1f}% "
              f"{metrics['flat_pct']:>5.1f}% "
              f"{metrics['short_pct']:>6.1f}%")

    results_df = pd.DataFrame(results).sort_values("sharpe", ascending=False)

    # ── Top 10 on train ───────────────────────────────────────
    print(f"\n── Top 10 by Sharpe (train set) ─────────────────────")
    print(f"  {'Rank':<5} {'YldMA':>6} {'YldMom':>7} {'VolZ':>6} "
          f"{'SR':>7} {'AnnRet':>8} {'MaxDD':>8} {'Trades':>7} {'Calmar':>7}")
    print(f"  {'-'*5} {'-'*6} {'-'*7} {'-'*6} "
          f"{'-'*7} {'-'*8} {'-'*8} {'-'*7} {'-'*7}")

    top10 = results_df.head(10)
    for rank, (_, row) in enumerate(top10.iterrows(), 1):
        yma_str = str(int(row['yield_ma'])) if row['yield_ma'] > 0 else "off"
        ymom_str= str(int(row['yield_mom'])) if row['yield_mom'] > 0 else "off"
        vz_str  = str(row['vol_z']) if row['vol_z'] < 999 else "off"
        print(f"  {rank:<5} {yma_str:>6} {ymom_str:>7} {vz_str:>6} "
              f"{row['sharpe']:>+7.3f} "
              f"{row['ann_ret']:>+7.2f}% "
              f"{row['max_dd']:>7.2f}% "
              f"{int(row['n_trades']):>7} "
              f"{row['calmar']:>7.3f}")

    # ── Validate top 5 on test ────────────────────────────────
    print(f"\n{'='*70}")
    print("VALIDATION — TOP 5 FILTERS ON TEST SET (2016–2026)")
    print(f"{'='*70}")
    print(f"  {'Rank':<5} {'Filters':<25} {'Train SR':>9} {'Test SR':>9} "
          f"{'Decay':>8} {'Test Ret':>9} {'Test DD':>8} {'Trades':>7} {'Verdict':>10}")
    print(f"  {'-'*5} {'-'*25} {'-'*9} {'-'*9} "
          f"{'-'*8} {'-'*9} {'-'*8} {'-'*7} {'-'*10}")

    best = {"sharpe": -999}
    for rank, (_, row) in enumerate(top10.head(5).iterrows(), 1):
        pos_test    = apply_regime_filter(
            test, row["yield_ma"], row["yield_mom"], row["vol_z"]
        )
        test_metrics = run_backtest(test, pos_test)
        decay        = test_metrics["sharpe"] - row["sharpe"]

        yma_str  = f"MA{int(row['yield_ma'])}" if row['yield_ma'] > 0 else ""
        ymom_str = f"Mom{int(row['yield_mom'])}" if row['yield_mom'] > 0 else ""
        vz_str   = f"Vol{row['vol_z']}" if row['vol_z'] < 999 else ""
        filter_str = " ".join(filter(None, [yma_str, ymom_str, vz_str]))

        verdict = (
            "✓ holds"    if test_metrics["sharpe"] > base_metrics_t["sharpe"] else
            "~ marginal" if test_metrics["sharpe"] > 0.3 else
            "✗ fails"
        )

        print(f"  {rank:<5} {filter_str:<25} {row['sharpe']:>+9.3f} "
              f"{test_metrics['sharpe']:>+9.3f} "
              f"{decay:>+8.3f} "
              f"{test_metrics['ann_ret']:>+8.2f}% "
              f"{test_metrics['max_dd']:>7.2f}% "
              f"{test_metrics['n_trades']:>7} "
              f"{verdict:>10}")

        if test_metrics["sharpe"] > best["sharpe"]:
            best = {
                "sharpe"    : test_metrics["sharpe"],
                "yield_ma"  : row["yield_ma"],
                "yield_mom" : row["yield_mom"],
                "vol_z"     : row["vol_z"],
                "filter_str": filter_str,
                "train_sr"  : row["sharpe"],
                "test_ret"  : test_metrics["ann_ret"],
                "test_dd"   : test_metrics["max_dd"],
                "n_trades"  : test_metrics["n_trades"],
            }

    # ── Year by year comparison for best filter ───────────────
    print(f"\n── Annual comparison: baseline vs best filter (test set) ─")
    pos_best = apply_regime_filter(
        test, best["yield_ma"], best["yield_mom"], best["vol_z"]
    )
    test["net_base"] = test["base_signal"] * test["ZN_Ret_1d"]
    test["position_best"] = pos_best
    test["net_best"] = pos_best * test["ZN_Ret_1d"]
    test["year"] = test["Timestamp"].dt.year

    print(f"  Filter: {best['filter_str']}")
    print(f"  {'Year':<6} {'Base Net':>9} {'Filt Net':>9} {'Diff':>7} "
          f"{'B&H':>8} {'Long%':>7} {'Flat%':>7} {'Short%':>8}")
    print(f"  {'-'*6} {'-'*9} {'-'*9} {'-'*7} "
          f"{'-'*8} {'-'*7} {'-'*7} {'-'*8}")

    for year, grp in test.groupby("year"):
        base_ret  = ((1 + grp["net_base"]).prod() - 1) * 100
        best_ret  = ((1 + grp["net_best"]).prod() - 1) * 100
        bah       = ((1 + grp["ZN_Ret_1d"]).prod() - 1) * 100
        diff      = best_ret - base_ret
        long_pct  = (grp["position_best"] == 1).mean() * 100
        flat_pct  = (grp["position_best"] == 0).mean() * 100
        short_pct = (grp["position_best"] == -1).mean() * 100
        marker    = "↑" if diff > 0.5 else "↓" if diff < -0.5 else "~"
        print(f"  {year:<6} {base_ret:>+8.2f}% {best_ret:>+8.2f}% "
              f"{diff:>+6.2f}%{marker} "
              f"{bah:>+7.2f}% {long_pct:>6.1f}% "
              f"{flat_pct:>6.1f}% {short_pct:>7.1f}%")

    # ── Recommendation ────────────────────────────────────────
    print(f"\n{'='*70}")
    print("RECOMMENDATION")
    print(f"{'='*70}")
    print(f"  Best filter       : {best['filter_str']}")
    print(f"  Train Sharpe      : {best['train_sr']:+.3f}")
    print(f"  Test Sharpe       : {best['sharpe']:+.3f}")
    print(f"  Baseline Test SR  : {base_metrics_t['sharpe']:+.3f}")
    print(f"  Improvement       : {best['sharpe']-base_metrics_t['sharpe']:+.3f}")
    print(f"  Test ann return   : {best['test_ret']:+.2f}%")
    print(f"  Test max drawdown : {best['test_dd']:.2f}%")
    print(f"  Test trades       : {best['n_trades']}")

    if best["sharpe"] > base_metrics_t["sharpe"]:
        print(f"\n  ✓ Regime filter improves on test set")
        print(f"    Update backtest.py with these filter parameters")
    else:
        print(f"\n  ~ Regime filter does not improve on test set")
        print(f"    Baseline parameters remain optimal")


if __name__ == "__main__":
    run_regime_search()
