"""
scripts/backtest.py

Runs binary long/short backtest for a configured instrument.

Parameters (validated via grid search for ZN):
    Threshold  : 0.60
    Frequency  : weekly (Friday rebalance)
    Slippage   : per instrument config

Usage:
    python scripts/backtest.py --instrument ZN
    python scripts/backtest.py --all
"""

import sys
import os
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np
from config.instruments import get_instrument, INSTRUMENTS

THRESHOLD  = 0.60

# Per-instrument train/test splits — must match build_signals.py
SPLITS = {
    "ZT"  : ("2015-12-31", "2016-01-01"),
    "ZF"  : ("2015-12-31", "2016-01-01"),
    "ZN"  : ("2015-12-31", "2016-01-01"),
    "ZB"  : ("2015-12-31", "2016-01-01"),
    "TN"  : ("2019-12-31", "2020-01-01"),
}
DEFAULT_SPLIT = ("2015-12-31", "2016-01-01")


def get_split(cfg):
    prefix = cfg["prefix"]
    return SPLITS.get(prefix, DEFAULT_SPLIT)


def sharpe(returns, periods=252):
    if returns.std() == 0:
        return 0.0
    return (returns.mean() / returns.std()) * np.sqrt(periods)


def max_drawdown(cum_returns):
    peak = cum_returns.cummax()
    dd   = (cum_returns - peak) / peak.replace(0, np.nan)
    return dd.min()


def get_drawdown_periods(cum_returns, timestamps, threshold=-0.02):
    peak      = cum_returns.cummax()
    dd        = (cum_returns - peak) / peak.replace(0, np.nan)
    in_dd     = dd < threshold
    periods   = []
    in_period = False
    start_idx = None
    max_depth = 0

    for i in range(len(dd)):
        if in_dd.iloc[i] and not in_period:
            in_period = True
            start_idx = i
            max_depth = dd.iloc[i]
        elif in_dd.iloc[i] and in_period:
            if dd.iloc[i] < max_depth:
                max_depth = dd.iloc[i]
        elif not in_dd.iloc[i] and in_period:
            periods.append((timestamps.iloc[start_idx],
                            timestamps.iloc[i], max_depth))
            in_period = False
            max_depth = 0

    if in_period:
        periods.append((timestamps.iloc[start_idx],
                        timestamps.iloc[-1], max_depth))
    return periods


def print_stats(label, returns, cum_returns, n_trades):
    n_years  = len(returns) / 252
    ann_ret  = (1 + returns).prod() ** (1 / n_years) - 1
    ann_vol  = returns.std() * np.sqrt(252)
    sr       = sharpe(returns)
    mdd      = max_drawdown(cum_returns)
    cal      = ann_ret / abs(mdd) if mdd != 0 else np.nan
    win_rate = (returns > 0).mean()
    avg_hold = len(returns) / n_trades if n_trades > 0 else 0

    print(f"\n  {'Metric':<25} {'Value':>12}")
    print(f"  {'-'*25} {'-'*12}")
    print(f"  {'Period':<25} {label:>12}")
    print(f"  {'Trading days':<25} {len(returns):>12,}")
    print(f"  {'Number of trades':<25} {n_trades:>12,}")
    print(f"  {'Avg hold (days)':<25} {avg_hold:>12.1f}")
    print(f"  {'Ann. return':<25} {ann_ret*100:>11.2f}%")
    print(f"  {'Ann. volatility':<25} {ann_vol*100:>11.2f}%")
    print(f"  {'Sharpe ratio':<25} {sr:>12.3f}")
    print(f"  {'Max drawdown':<25} {mdd*100:>11.2f}%")
    print(f"  {'Calmar ratio':<25} {cal:>12.3f}")
    print(f"  {'Win rate (daily)':<25} {win_rate*100:>11.2f}%")


def run_backtest(cfg):
    p        = cfg["prefix"]
    slippage = cfg["slippage_pts"]

    in_path  = os.path.join(ROOT, "data", "merged", f"{p}_signals_1d.csv")
    out_path = os.path.join(ROOT, "data", "merged", f"{p}_backtest.csv")

    print(f"\n{'='*55}")
    print(f"Backtest: {p} — {cfg['description']}")
    print(f"{'='*55}")

    train_end, test_start = get_split(cfg)

    df = pd.read_csv(in_path, parse_dates=["Timestamp"])
    df = df[df["Timestamp"] >= test_start].copy().reset_index(drop=True)
    df = df.dropna(subset=[f"{p}_Pressure_Rank",
                            f"{p}_Ret_1d"]).reset_index(drop=True)

    print(f"  Period     : {df['Timestamp'].min().date()} → "
          f"{df['Timestamp'].max().date()} ({len(df):,} days)")
    print(f"  Threshold  : {THRESHOLD}")
    print(f"  Frequency  : weekly (Friday rebalance)")
    print(f"  Slippage   : {slippage} pts")

    # ── Build positions ───────────────────────────────────────
    raw_signal = (df[f"{p}_Pressure_Rank"].shift(1) >= THRESHOLD).astype(int)
    raw_signal = raw_signal.replace(0, -1)

    df["position"] = np.nan
    friday = df["Timestamp"].dt.dayofweek == 4
    df.loc[friday, "position"] = raw_signal[friday]
    df["position"] = df["position"].ffill().fillna(raw_signal).astype(int)

    df["trade"] = df["position"].diff().abs() > 0
    df.loc[df.index[0], "trade"] = True
    n_trades = int(df["trade"].sum())

    print(f"  Total trades: {n_trades:,}")
    print(f"  Long  days  : {(df['position']==1).sum():,} "
          f"({(df['position']==1).mean()*100:.1f}%)")
    print(f"  Short days  : {(df['position']==-1).sum():,} "
          f"({(df['position']==-1).mean()*100:.1f}%)")

    # ── Returns ───────────────────────────────────────────────
    close = f"{p}_Close"
    ret   = f"{p}_Ret_1d"

    df["gross_ret"] = df["position"] * df[ret]
    df["slip_ret"]  = 0.0
    df.loc[df["trade"], "slip_ret"] = (
        slippage / df.loc[df["trade"], close].shift(1).fillna(df[close])
    )
    df["net_ret"]   = df["gross_ret"] - df["slip_ret"]
    df["cum_gross"] = (1 + df["gross_ret"]).cumprod()
    df["cum_net"]   = (1 + df["net_ret"]).cumprod()
    df["cum_bah"]   = (1 + df[ret]).cumprod()

    # ── Stats ─────────────────────────────────────────────────
    print(f"\n── Net (after slippage) ─────────────────────────────")
    print_stats("2016–2026", df["net_ret"], df["cum_net"], n_trades)

    print(f"\n── Buy & Hold benchmark ─────────────────────────────")
    print_stats("2016–2026", df[ret], df["cum_bah"], n_trades)

    # ── Opt vs val ────────────────────────────────────────────
    print(f"\n── Optimisation vs validation ───────────────────────")
    # Midpoint between train_end and end of data for opt/val labelling
    opt_end = "2020-12-31" if train_end == "2015-12-31" else "2022-12-31"
    val_start = "2021-01-01" if train_end == "2015-12-31" else "2023-01-01"

    for label, start, end in [
        (f"Optimisation ({test_start[:4]}–{opt_end[:4]})", test_start, opt_end),
        (f"Validation   ({val_start[:4]}–2026)",           val_start, "2099-12-31"),
    ]:
        chunk = df[(df["Timestamp"] >= start) & (df["Timestamp"] <= end)]
        if len(chunk) == 0:
            continue
        sr  = sharpe(chunk["net_ret"])
        ret_val = ((1 + chunk["net_ret"]).prod() - 1) * 100
        mdd = max_drawdown((1 + chunk["net_ret"]).cumprod()) * 100
        print(f"  {label:<30} SR={sr:+.3f}  "
              f"ret={ret_val:+.2f}%  mdd={mdd:.2f}%")

    # ── Annual ────────────────────────────────────────────────
    print(f"\n── Annual returns ────────────────────────────────────")
    print(f"  {'Year':<6} {'Net':>8}  {'B&H':>8} {'Trades':>8} "
          f"{'Long%':>8} {'Period'}")
    print(f"  {'-'*6} {'-'*8}  {'-'*8} {'-'*8} {'-'*8} {'-'*6}")

    df["year"] = df["Timestamp"].dt.year
    for year, grp in df.groupby("year"):
        net      = ((1 + grp["net_ret"]).prod() - 1) * 100
        bah      = ((1 + grp[ret]).prod() - 1) * 100
        n_tr     = grp["trade"].sum()
        long_pct = (grp["position"] == 1).mean() * 100
        marker   = "✓" if net > 0 else "✗"
        opt_end_yr = 2020 if train_end == "2015-12-31" else 2022
        period   = "OPT" if year <= opt_end_yr else "VAL"
        print(f"  {year:<6} {net:>7.2f}%{marker} {bah:>7.2f}% "
              f"{n_tr:>8} {long_pct:>7.1f}% {period}")

    # ── Drawdowns ─────────────────────────────────────────────
    print(f"\n── Drawdown periods (net, > 2%) ──────────────────────")
    periods = get_drawdown_periods(df["cum_net"], df["Timestamp"])
    if not periods:
        print("  None exceeding 2%")
    else:
        print(f"  {'Start':<12} {'End':<12} {'Depth':>8} "
              f"{'Duration':>10} Period")
        print(f"  {'-'*12} {'-'*12} {'-'*8} {'-'*10} {'-'*6}")
        for start, end, depth in periods:
            duration = (end - start).days
            opt_end_yr = 2020 if train_end == "2015-12-31" else 2022
            period   = "OPT" if end.year <= opt_end_yr else "VAL"
            print(f"  {str(start.date()):<12} {str(end.date()):<12} "
                  f"{depth*100:>7.2f}% {duration:>9}d  {period}")

    # ── Equity curve ──────────────────────────────────────────
    print(f"\n── Net equity curve ──────────────────────────────────")
    print(f"  {'Year':<6} {'Cum Net':>9} {'vs B&H':>9}  Chart")
    year_end = df.groupby("year").last()
    for year, row in year_end.iterrows():
        cum_net = (row["cum_net"] - 1) * 100
        cum_bah = (row["cum_bah"] - 1) * 100
        diff    = cum_net - cum_bah
        bar     = "█" * min(int(abs(cum_net) / 2), 40)
        sign    = "+" if cum_net >= 0 else "-"
        opt_end_yr = 2020 if train_end == "2015-12-31" else 2022
        period  = "OPT" if year <= opt_end_yr else "VAL"
        print(f"  {year:<6} {cum_net:>+8.1f}% {diff:>+8.1f}%  "
              f"{sign}{bar:<40} {period}")

    print(f"\n── Final cumulative ──────────────────────────────────")
    print(f"  Net strategy : {(df['cum_net'].iloc[-1]-1)*100:.2f}%")
    print(f"  Buy & Hold   : {(df['cum_bah'].iloc[-1]-1)*100:.2f}%")

    # ── Save ──────────────────────────────────────────────────
    out_cols = [
        "Timestamp", close, f"{p}_Pressure_Rank",
        "position", "trade", "gross_ret", "slip_ret",
        "net_ret", "cum_gross", "cum_net", "cum_bah"
    ]
    out_cols = [c for c in out_cols if c in df.columns]
    df[out_cols].to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Run backtest for instruments")
    parser.add_argument("--instrument", type=str, help="Instrument prefix")
    parser.add_argument("--all", action="store_true", help="Run all instruments")
    args = parser.parse_args()

    if args.all:
        for prefix in INSTRUMENTS.keys():
            cfg = get_instrument(prefix)
            run_backtest(cfg)
    elif args.instrument:
        cfg = get_instrument(args.instrument)
        run_backtest(cfg)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
