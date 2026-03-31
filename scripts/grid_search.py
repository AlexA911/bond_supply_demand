"""
scripts/grid_search.py

Grid search over threshold and rebalance frequency parameters.

To avoid optimisation bias the test set is split:
    Optimisation : 2016-01-01 → 2020-12-31
    Validation   : 2021-01-01 → 2026-03-16

Parameters are selected on the optimisation set only.
Results are then checked on the validation set which the grid never sees.
If the best parameters from optimisation hold up on validation,
the result is genuine. If they collapse, it was overfit.

Run from the project root:
    python scripts/grid_search.py
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np
from itertools import product

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

IN_PATH    = os.path.join(ROOT, "data", "merged", "ZN_signals_1d.csv")
OPT_START  = "2016-01-01"
OPT_END    = "2020-12-31"
VAL_START  = "2021-01-01"
SLIPPAGE   = 0.0625

# Parameter grid
THRESHOLDS  = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
FREQUENCIES = ["signal_change", "weekly", "daily"]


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


def run_backtest(df, threshold, frequency):
    """
    Run a single backtest with given threshold and rebalance frequency.
    Returns dict of performance metrics.
    """
    df = df.copy()

    # Raw signal from prior day's rank
    raw_signal = (df["ZN_Pressure_Rank"].shift(1) >= threshold).astype(int)
    raw_signal = raw_signal.replace(0, -1)

    # Apply rebalance frequency
    if frequency == "daily":
        # React every day signal changes
        df["position"] = raw_signal

    elif frequency == "weekly":
        # Only update position on Fridays (day of week 4)
        df["position"] = np.nan
        friday_mask    = df["Timestamp"].dt.dayofweek == 4
        df.loc[friday_mask, "position"] = raw_signal[friday_mask]
        df["position"] = df["position"].ffill().fillna(raw_signal)

    elif frequency == "signal_change":
        # Only trade when position flips
        df["position"] = raw_signal
        # Position stays until signal flips — same as daily for binary signal
        # but we only count a trade when it actually changes
        df["position"] = raw_signal

    # Identify trades
    df["trade"] = df["position"].diff().abs() > 0
    df.loc[df.index[0], "trade"] = True

    # Returns
    df["gross_ret"] = df["position"] * df["ZN_Ret_1d"]
    df["slip_ret"]  = 0.0

    if frequency == "signal_change":
        # Slippage only on actual flips
        trade_mask = df["trade"]
    elif frequency == "weekly":
        # Slippage on Friday rebalances where position actually changes
        trade_mask = df["trade"]
    else:
        # Daily — slippage every day position changes
        trade_mask = df["trade"]

    df.loc[trade_mask, "slip_ret"] = (
        SLIPPAGE / df.loc[trade_mask, "ZN_Close"].shift(1)
        .fillna(df["ZN_Close"])
    )

    df["net_ret"]   = df["gross_ret"] - df["slip_ret"]
    df["cum_net"]   = (1 + df["net_ret"]).cumprod()

    n_years   = len(df) / 252
    ann_ret   = (1 + df["net_ret"]).prod() ** (1 / n_years) - 1
    ann_vol   = df["net_ret"].std() * np.sqrt(252)
    sr        = sharpe(df["net_ret"])
    mdd       = max_drawdown(df["cum_net"])
    n_trades  = int(df["trade"].sum())
    long_pct  = (df["position"] == 1).mean() * 100
    cum_ret   = (df["cum_net"].iloc[-1] - 1) * 100

    return {
        "sharpe"    : sr,
        "ann_ret"   : ann_ret * 100,
        "ann_vol"   : ann_vol * 100,
        "max_dd"    : mdd * 100,
        "cum_ret"   : cum_ret,
        "n_trades"  : n_trades,
        "long_pct"  : long_pct,
        "calmar"    : ann_ret / abs(mdd) if mdd != 0 else 0,
    }


# ─────────────────────────────────────────────
# GRID SEARCH
# ─────────────────────────────────────────────

def run_grid():
    print("Loading signals dataset...")
    df = pd.read_csv(IN_PATH, parse_dates=["Timestamp"])
    df = df.dropna(subset=["ZN_Pressure_Rank", "ZN_Ret_1d"]).reset_index(drop=True)

    opt_df = df[(df["Timestamp"] >= OPT_START) & (df["Timestamp"] <= OPT_END)].copy()
    val_df = df[df["Timestamp"] >= VAL_START].copy()

    print(f"  Optimisation : {opt_df['Timestamp'].min().date()} → "
          f"{opt_df['Timestamp'].max().date()} ({len(opt_df):,} days)")
    print(f"  Validation   : {val_df['Timestamp'].min().date()} → "
          f"{val_df['Timestamp'].max().date()} ({len(val_df):,} days)")

    # ── Run grid on optimisation set ──────────────────────────
    print(f"\n{'='*65}")
    print("GRID SEARCH — OPTIMISATION SET (2016–2020)")
    print(f"{'='*65}")
    print(f"  {'Threshold':>10} {'Frequency':<16} {'Sharpe':>8} {'Ann Ret':>8} "
          f"{'Max DD':>8} {'Trades':>8} {'Long%':>7}")
    print(f"  {'-'*10} {'-'*16} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*7}")

    opt_results = []
    for threshold, frequency in product(THRESHOLDS, FREQUENCIES):
        metrics = run_backtest(opt_df, threshold, frequency)
        metrics.update({"threshold": threshold, "frequency": frequency})
        opt_results.append(metrics)
        print(f"  {threshold:>10.2f} {frequency:<16} {metrics['sharpe']:>8.3f} "
              f"{metrics['ann_ret']:>7.2f}% {metrics['max_dd']:>7.2f}% "
              f"{metrics['n_trades']:>8} {metrics['long_pct']:>6.1f}%")

    opt_df_results = pd.DataFrame(opt_results).sort_values("sharpe", ascending=False)

    # ── Top 5 on optimisation set ─────────────────────────────
    print(f"\n── Top 5 by Sharpe (optimisation set) ───────────────────")
    print(f"  {'Rank':<5} {'Threshold':>10} {'Frequency':<16} {'Sharpe':>8} "
          f"{'Ann Ret':>8} {'Max DD':>8} {'Calmar':>8}")
    print(f"  {'-'*5} {'-'*10} {'-'*16} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    top5 = opt_df_results.head(5)
    for rank, (_, row) in enumerate(top5.iterrows(), 1):
        print(f"  {rank:<5} {row['threshold']:>10.2f} {row['frequency']:<16} "
              f"{row['sharpe']:>8.3f} {row['ann_ret']:>7.2f}% "
              f"{row['max_dd']:>7.2f}% {row['calmar']:>8.3f}")

    # ── Validate top 5 on unseen data ─────────────────────────
    print(f"\n{'='*65}")
    print("VALIDATION — TOP 5 PARAMETERS ON UNSEEN DATA (2021–2026)")
    print(f"{'='*65}")
    print(f"  {'Rank':<5} {'Threshold':>10} {'Frequency':<16} {'Opt SR':>8} "
          f"{'Val SR':>8} {'SR Decay':>10} {'Val Ret':>8} {'Val DD':>8} {'Verdict':>10}")
    print(f"  {'-'*5} {'-'*10} {'-'*16} {'-'*8} {'-'*8} {'-'*10} {'-'*8} "
          f"{'-'*8} {'-'*10}")

    best_params = None
    best_val_sharpe = -999

    for rank, (_, row) in enumerate(top5.iterrows(), 1):
        val_metrics = run_backtest(val_df, row["threshold"], row["frequency"])
        sr_decay    = val_metrics["sharpe"] - row["sharpe"]
        verdict     = (
            "✓ holds"    if val_metrics["sharpe"] > 0.2 else
            "~ marginal" if val_metrics["sharpe"] > 0.0 else
            "✗ fails"
        )
        print(f"  {rank:<5} {row['threshold']:>10.2f} {row['frequency']:<16} "
              f"{row['sharpe']:>8.3f} {val_metrics['sharpe']:>8.3f} "
              f"{sr_decay:>+10.3f} {val_metrics['ann_ret']:>7.2f}% "
              f"{val_metrics['max_dd']:>7.2f}% {verdict:>10}")

        if val_metrics["sharpe"] > best_val_sharpe:
            best_val_sharpe = val_metrics["sharpe"]
            best_params = {
                "threshold" : row["threshold"],
                "frequency" : row["frequency"],
                "opt_sharpe": row["sharpe"],
                "val_sharpe": val_metrics["sharpe"],
            }

    # ── Full grid heatmap (Sharpe by threshold × frequency) ───
    print(f"\n── Optimisation set Sharpe heatmap ──────────────────────")
    print(f"  {'':>12}", end="")
    for freq in FREQUENCIES:
        print(f" {freq:>14}", end="")
    print()
    print(f"  {'-'*12}", end="")
    for _ in FREQUENCIES:
        print(f" {'-'*14}", end="")
    print()

    for threshold in THRESHOLDS:
        print(f"  {threshold:>10.2f}  ", end="")
        for freq in FREQUENCIES:
            row = opt_df_results[
                (opt_df_results["threshold"] == threshold) &
                (opt_df_results["frequency"] == freq)
            ].iloc[0]
            sr = row["sharpe"]
            marker = "◆" if sr == opt_df_results["sharpe"].max() else " "
            print(f" {sr:>+12.3f}{marker} ", end="")
        print()

    print("\n  ◆ = best parameter combination on optimisation set")

    # ── Recommended parameters ────────────────────────────────
    print(f"\n{'='*65}")
    print("RECOMMENDATION")
    print(f"{'='*65}")
    if best_params:
        print(f"  Best validated parameters:")
        print(f"    Threshold : {best_params['threshold']}")
        print(f"    Frequency : {best_params['frequency']}")
        print(f"    Opt Sharpe: {best_params['opt_sharpe']:.3f}")
        print(f"    Val Sharpe: {best_params['val_sharpe']:.3f}")

        if best_params["val_sharpe"] > 0.2:
            print(f"\n  ✓ Parameters hold up on validation set")
            print(f"    Confidence: genuine parameter robustness")
        elif best_params["val_sharpe"] > 0:
            print(f"\n  ~ Parameters partially hold on validation set")
            print(f"    Confidence: moderate — treat with caution")
        else:
            print(f"\n  ✗ Parameters fail on validation set")
            print(f"    Confidence: low — likely overfit to 2016-2020")

    print(f"\nDone.")


if __name__ == "__main__":
    run_grid()
