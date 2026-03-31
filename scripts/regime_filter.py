"""
regime_filter.py

Tests whether a binary T10Y3M regime filter (inverted vs non-inverted)
improves the ZN COT Pressure signal.

Prior (documented before running):
    When T10Y3M > 0 (steep/normal): carry is positive, lev money longs are
    structurally supported. COT long signal should have better forward returns.
    When T10Y3M < 0 (inverted): rolling repo exceeds bond yield, basis trade
    is unattractive, structural short bias dominates. COT long signal is
    fighting the macro tide.

Output:
    Console tables — signal quality by regime
    data/merged/ZN_regime_analysis.csv
"""

import pandas as pd
import numpy as np
import os
import scipy
from scipy.stats import spearmanr


SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR    = os.path.join(PROJECT_DIR, 'data')
COT_PATH    = os.path.join(DATA_DIR, 'cot',    'ZN_COT_TFF.csv')
OHLC_PATH   = os.path.join(DATA_DIR, 'ohlc',   'ZN_US10YR_1d.csv')
FRED_PATH   = os.path.join(DATA_DIR, 'fred',   'FRED_combined_weekly.csv')
OUT_DIR     = os.path.join(DATA_DIR, 'merged')
OUT_PATH    = os.path.join(OUT_DIR,  'ZN_regime_analysis.csv')
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# LOAD & MERGE
# ---------------------------------------------------------------------------

cot  = pd.read_csv(COT_PATH,  parse_dates=['Timestamp'])
ohlc = pd.read_csv(OHLC_PATH, parse_dates=['Timestamp'])
fred = pd.read_csv(FRED_PATH, parse_dates=['Timestamp'])

# Resample OHLC to weekly (Tuesday)
ohlc_w = (ohlc.set_index('Timestamp')
               .resample('W-TUE').last()
               .reset_index())

# FRED: keep what we need
fred_sub = fred[['Timestamp', 'T10Y3M', 'T10Y2Y', 'DGS10',
                  'FEDFUNDS', 'WALCL', 'WTREGEN']].copy()
fred_sub['FEDFUNDS'] = fred_sub['FEDFUNDS'].ffill()

# Merge COT + OHLC + FRED on weekly Tuesday timestamps
df = pd.merge(cot, ohlc_w[['Timestamp', 'ZN_Close', 'US10YR_Close']],
              on='Timestamp', how='inner')
df = pd.merge(df, fred_sub, on='Timestamp', how='inner')
df = df.sort_values('Timestamp').reset_index(drop=True)

print(f"Merged dataset: {len(df)} weekly obs | "
      f"{df['Timestamp'].min().date()} -> {df['Timestamp'].max().date()}")

# ---------------------------------------------------------------------------
# BUILD SIGNAL FEATURES
# ---------------------------------------------------------------------------

# Rolling percentile rank of LevMoney Net (52-week window)
df['ZN_LevMoney_Rank_52w'] = (
    df['ZN_COT_LevMoney_Net']
    .rolling(52, min_periods=26)
    .rank(pct=True)
)

# Rolling z-score (104-week = 2yr window)
roll = df['ZN_COT_LevMoney_Net'].rolling(104, min_periods=52)
df['ZN_LevMoney_Z'] = (df['ZN_COT_LevMoney_Net'] - roll.mean()) / roll.std()

# Lev vs AssetMgr divergence
df['ZN_Lev_vs_AM'] = df['ZN_COT_LevMoney_Net'] - df['ZN_COT_AssetMgr_Net']
df['ZN_Lev_vs_AM_Z'] = (
    df['ZN_Lev_vs_AM']
    .rolling(104, min_periods=52)
    .apply(lambda x: (x.iloc[-1] - x.mean()) / x.std() if x.std() > 0 else 0)
)

# 4-week change in positioning
df['ZN_LevMoney_Chg4w'] = df['ZN_COT_LevMoney_Net'].diff(4)

# ---------------------------------------------------------------------------
# REGIME FLAG
# ---------------------------------------------------------------------------

# Prior: T10Y3M > 0 = non-inverted (carry positive), < 0 = inverted
df['Regime'] = np.where(df['T10Y3M'] > 0, 'Non-inverted', 'Inverted')
df['Regime_flag'] = np.where(df['T10Y3M'] > 0, 1, 0)

# Summary of regime
regime_counts = df.groupby('Regime').size()
print(f"\nRegime breakdown:")
print(f"  Non-inverted (T10Y3M > 0): {regime_counts.get('Non-inverted', 0)} weeks "
      f"({regime_counts.get('Non-inverted', 0)/len(df)*100:.1f}%)")
print(f"  Inverted     (T10Y3M < 0): {regime_counts.get('Inverted', 0)} weeks "
      f"({regime_counts.get('Inverted', 0)/len(df)*100:.1f}%)")

# T10Y3M stats by regime
print(f"\n  T10Y3M stats:")
print(f"    Overall  : mean={df['T10Y3M'].mean():.2f}  min={df['T10Y3M'].min():.2f}  max={df['T10Y3M'].max():.2f}")
for regime in ['Non-inverted', 'Inverted']:
    sub = df[df['Regime'] == regime]['T10Y3M']
    print(f"    {regime:15s}: mean={sub.mean():.2f}  min={sub.min():.2f}  max={sub.max():.2f}")

# ---------------------------------------------------------------------------
# FORWARD RETURNS
# ---------------------------------------------------------------------------

# Weekly forward returns on ZN Close
for w in [1, 2, 4, 8, 13, 26]:
    df[f'ZN_Fwd_{w}w'] = df['ZN_Close'].pct_change(w).shift(-w)

# ---------------------------------------------------------------------------
# SIGNAL QUALITY BY REGIME
# ---------------------------------------------------------------------------

signal = 'ZN_LevMoney_Rank_52w'
horizons = [1, 2, 4, 8, 13, 26]

def quintile_analysis(data, sig, fwd_col, label=''):
    d = data[[sig, fwd_col]].dropna()
    if len(d) < 30:
        return None
    d = d.copy()
    d['q'] = pd.qcut(d[sig], 5, labels=['Q1','Q2','Q3','Q4','Q5'])
    grp = d.groupby('q', observed=True)[fwd_col].agg(['mean','count'])
    weeks = int(fwd_col.split('_')[-1].replace('w',''))
    grp['ann'] = grp['mean'] * 252 / weeks
    grp['Q5_minus_Q1'] = grp.loc['Q5','ann'] - grp.loc['Q1','ann']
    return grp

print("\n" + "="*70)
print("TABLE 1: LEVMONEY RANK -> FORWARD RETURNS BY REGIME")
print("Prior: signal should be stronger in Non-inverted regime")
print("="*70)

for regime in ['Full sample', 'Non-inverted', 'Inverted']:
    if regime == 'Full sample':
        sub = df
    else:
        sub = df[df['Regime'] == regime]

    print(f"\n--- {regime} (n={len(sub.dropna(subset=[signal]))}) ---")
    print(f"{'Horizon':<10}", end='')
    for q in ['Q1','Q2','Q3','Q4','Q5','Q5-Q1']:
        print(f"{q:>9}", end='')
    print()
    print("-"*64)

    for w in horizons:
        fwd = f'ZN_Fwd_{w}w'
        d = sub[[signal, fwd]].dropna()
        if len(d) < 30:
            print(f"{w}w{'(insuff data)':>54}")
            continue
        d = d.copy()
        d['q'] = pd.qcut(d[signal], 5, labels=['Q1','Q2','Q3','Q4','Q5'])
        grp = d.groupby('q', observed=True)[fwd].mean() * 252 / w
        spread = grp['Q5'] - grp['Q1']
        print(f"{str(w)+'w':<10}", end='')
        for q in ['Q1','Q2','Q3','Q4','Q5']:
            print(f"{grp[q]*100:>8.1f}%", end='')
        print(f"{spread*100:>8.1f}%")

# ---------------------------------------------------------------------------
# IC (INFORMATION COEFFICIENT) BY REGIME AND YEAR
# ---------------------------------------------------------------------------

print("\n" + "="*70)
print("TABLE 2: ANNUAL IC (RANK CORRELATION) BY REGIME")
print("Signal: ZN_LevMoney_Rank_52w  |  Horizon: 4-week forward return")
print("="*70)

fwd_col = 'ZN_Fwd_4w'
df['Year'] = df['Timestamp'].dt.year

print(f"\n{'Year':<8}{'IC (full)':>12}{'IC (non-inv)':>14}{'IC (inv)':>10}{'Regime%':>10}")
print("-"*55)

for year in sorted(df['Year'].unique()):
    yr = df[df['Year'] == year]
    d_full  = yr[[signal, fwd_col]].dropna()
    d_steep = yr[yr['Regime']=='Non-inverted'][[signal, fwd_col]].dropna()
    d_inv   = yr[yr['Regime']=='Inverted'][[signal, fwd_col]].dropna()

    ic_full = spearmanr(d_full[signal], d_full[fwd_col])[0] if len(d_full) >= 10 else None
    ic_steep = spearmanr(d_steep[signal], d_steep[fwd_col])[0] if len(d_steep) >= 10 else None
    ic_inv = spearmanr(d_inv[signal], d_inv[fwd_col])[0] if len(d_inv) >= 10 else None
    pct_steep = (yr['Regime']=='Non-inverted').mean() * 100

    f = lambda x: f"{x:>+.3f}" if x is not None else f"{'--':>6}"
    print(f"{year:<8}{f(ic_full):>12}{f(ic_steep):>14}{f(ic_inv):>10}{pct_steep:>9.0f}%")

# ---------------------------------------------------------------------------
# REGIME-CONDITIONED BACKTEST SKETCH
# ---------------------------------------------------------------------------

print("\n" + "="*70)
print("TABLE 3: SIMPLE BACKTEST — SIGNAL WITH AND WITHOUT REGIME FILTER")
print("Signal: long if Rank > 0.6, short if Rank < 0.4, else flat")
print("Regime filter: only trade when T10Y3M > 0 (non-inverted)")
print("="*70)

bt = df[['Timestamp', 'ZN_Close', signal, 'Regime', 'ZN_Fwd_1w']].dropna().copy()
bt = bt[bt['Timestamp'] >= '2010-01-01'].reset_index(drop=True)  # enough history for rank

def backtest(data, use_regime_filter=False):
    d = data.copy()
    # Position: +1 long, -1 short, 0 flat
    d['pos'] = 0
    d.loc[d[signal] > 0.6, 'pos'] = 1
    d.loc[d[signal] < 0.4, 'pos'] = -1
    if use_regime_filter:
        d.loc[d['Regime'] == 'Inverted', 'pos'] = 0
    d['ret'] = d['pos'].shift(1) * d['ZN_Fwd_1w']
    d = d.dropna(subset=['ret'])
    total_ret  = (1 + d['ret']).prod() - 1
    ann_ret    = (1 + total_ret) ** (52 / len(d)) - 1
    ann_vol    = d['ret'].std() * np.sqrt(52)
    sharpe     = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd     = (d['ret'].cumsum() - d['ret'].cumsum().cummax()).min()
    trade_pct  = (d['pos'] != 0).mean()
    return {
        'Ann return': f"{ann_ret*100:.2f}%",
        'Ann vol':    f"{ann_vol*100:.2f}%",
        'Sharpe':     f"{sharpe:.3f}",
        'Max DD':     f"{max_dd*100:.2f}%",
        'In market':  f"{trade_pct*100:.1f}%",
        'N weeks':    len(d),
    }

res_base   = backtest(bt, use_regime_filter=False)
res_filter = backtest(bt, use_regime_filter=True)

print(f"\n{'Metric':<15}{'No filter':>15}{'Regime filter':>15}")
print("-"*45)
for k in res_base:
    print(f"{k:<15}{res_base[k]:>15}{res_filter[k]:>15}")

# Era breakdown of filtered vs unfiltered
print(f"\n{'Era':<12}{'SR (no filter)':>16}{'SR (filtered)':>15}{'Regime% non-inv':>17}")
print("-"*60)
for label, start, end in [
    ('2010-2015', '2010', '2015'),
    ('2016-2019', '2016', '2019'),
    ('2020-2022', '2020', '2022'),
    ('2023-2026', '2023', '2027'),
]:
    sub = bt[(bt['Timestamp'] >= start) & (bt['Timestamp'] < end)]
    if len(sub) < 30:
        continue
    r1 = backtest(sub, use_regime_filter=False)
    r2 = backtest(sub, use_regime_filter=True)
    pct = (sub['Regime']=='Non-inverted').mean()*100
    print(f"{label:<12}{r1['Sharpe']:>16}{r2['Sharpe']:>15}{pct:>16.0f}%")

# ---------------------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------------------

df.to_csv(OUT_PATH, index=False)
print(f"\nFull dataset saved to {OUT_PATH}")
print(f"Columns: {list(df.columns)}")
