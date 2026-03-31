"""
position_sizing.py

Tests continuous position sizing using T10Y3M, WALCL_WoW and WTREGEN
percentile ranks as scalars on the ZN COT LevMoney signal.

Prior (documented before running):
    T10Y3M rank  : carry attractiveness scales with curve steepness.
                   Higher rank (steeper) = larger position.
    WALCL_WoW rank: QE/QT flow. Fed expanding = easier funding = larger position.
    WTREGEN rank : TGA balance. Higher = lower net supply = larger position.

Each scalar is tested independently, then the best-performing inputs
are combined into a composite scalar.

Signal  : ZN_LevMoney_Rank_52w  -> position direction (+1/-1)
Scalar  : macro percentile rank  -> position size (0 to 1)
Combined: direction * size, so final position in [-1, +1]

Baseline: unscaled signal (binary ±1 with flat zone, same as regime_filter.py)
"""

import pandas as pd
import numpy as np
import os
from scipy.stats import spearmanr

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR    = os.path.join(PROJECT_DIR, 'data')
IN_PATH     = os.path.join(DATA_DIR, 'merged', 'ZN_regime_analysis.csv')
OUT_DIR     = os.path.join(DATA_DIR, 'merged')
OUT_PATH    = os.path.join(OUT_DIR,  'ZN_position_sizing.csv')
FRED_PATH   = os.path.join(DATA_DIR, 'fred', 'FRED_combined_weekly.csv')

# ---------------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------------

df = pd.read_csv(IN_PATH, parse_dates=['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)



# We need WALCL_WoW from FRED - add it if not already present
fred = pd.read_csv(FRED_PATH, parse_dates=['Timestamp'])
fred_add = fred[['Timestamp', 'WALCL_WoW', 'WTREGEN_WoW', 'WALCL', 'WSHOTSL']].copy()
df = pd.merge(df, fred_add, on='Timestamp', how='left')

# WTREGEN and WALCL already in file from regime_filter - rename _x versions cleanly
if 'WALCL_x' in df.columns:
    df = df.rename(columns={'WALCL_x': 'WALCL', 'WTREGEN_x': 'WTREGEN'})
    df = df.drop(columns=[c for c in df.columns if c.endswith('_y')])

print(f"\nColumns after FRED merge: {list(df.columns)}")
print(f"FRED add columns: {list(fred_add.columns)}")
print(f"Timestamp overlap: {df['Timestamp'].isin(fred_add['Timestamp']).sum()} rows matched")

print(f"Loaded: {len(df)} weekly obs | "
      f"{df['Timestamp'].min().date()} -> {df['Timestamp'].max().date()}")

# ---------------------------------------------------------------------------
# BUILD SCALARS (rolling percentile rank, 104-week window)
# ---------------------------------------------------------------------------

ROLL = 104  # 2yr lookback for all ranks — consistent with signal rank window

def rolling_rank(series, window=ROLL):
    """Rolling percentile rank, range 0-1."""
    return series.rolling(window, min_periods=window//2).rank(pct=True)

# Signal rank (already built in regime_filter, but recompute for consistency)
df['sig_rank'] = rolling_rank(df['ZN_COT_LevMoney_Net'])

# T10Y3M rank
df['t10y3m_rank'] = rolling_rank(df['T10Y3M'])

# WALCL_WoW rank — positive WoW = Fed expanding = supportive
df['walcl_wow_rank'] = rolling_rank(df['WALCL_WoW'])

# WTREGEN rank — higher TGA = lower net supply = supportive
df['wtregen_rank'] = rolling_rank(df['WTREGEN'])

print(f"\nScalar coverage (non-null):")
for col in ['sig_rank', 't10y3m_rank', 'walcl_wow_rank', 'wtregen_rank']:
    n = df[col].notna().sum()
    print(f"  {col:20s}: {n} weeks ({n/len(df)*100:.1f}%)")

# ---------------------------------------------------------------------------
# SIGNAL DIRECTION
# (same logic as regime_filter baseline: +1 above 0.6, -1 below 0.4, else 0)
# ---------------------------------------------------------------------------

df['direction'] = 0.0
df.loc[df['sig_rank'] > 0.6, 'direction'] =  1.0
df.loc[df['sig_rank'] < 0.4, 'direction'] = -1.0

# ---------------------------------------------------------------------------
# POSITION VARIANTS
# ---------------------------------------------------------------------------

# Baseline: unscaled binary ±1
df['pos_baseline'] = df['direction']

# Variant 1: scale by T10Y3M rank
df['pos_t10y3m'] = df['direction'] * df['t10y3m_rank']

# Variant 2: scale by WALCL_WoW rank
df['pos_walcl'] = df['direction'] * df['walcl_wow_rank']

# Variant 3: scale by WTREGEN rank
df['pos_wtregen'] = df['direction'] * df['wtregen_rank']

# Combination variants (built after seeing individual results — flagged clearly)
# Equal-weight mean of the three scalars
df['scalar_combo_equal'] = (
    df['t10y3m_rank'] + df['walcl_wow_rank'] + df['wtregen_rank']
) / 3.0
df['pos_combo_equal'] = df['direction'] * df['scalar_combo_equal']

# T10Y3M + WALCL only (best two — filled in after individual results)
df['scalar_combo_2'] = (df['t10y3m_rank'] + df['walcl_wow_rank']) / 2.0
df['pos_combo_2'] = df['direction'] * df['scalar_combo_2']

# ---------------------------------------------------------------------------
# BACKTEST FUNCTION
# ---------------------------------------------------------------------------

def backtest(data, pos_col, fwd_col='ZN_Fwd_1w', label=''):
    d = data[[pos_col, fwd_col]].dropna().copy()
    d['ret'] = d[pos_col].shift(1) * d[fwd_col]
    d = d.dropna(subset=['ret'])
    if len(d) < 30:
        return None

    cum       = (1 + d['ret']).cumprod()
    total_ret = cum.iloc[-1] - 1
    n_years   = len(d) / 52
    ann_ret   = (1 + total_ret) ** (1 / n_years) - 1
    ann_vol   = d['ret'].std() * np.sqrt(52)
    sharpe    = ann_ret / ann_vol if ann_vol > 0 else 0
    dd        = (cum / cum.cummax() - 1)
    max_dd    = dd.min()
    avg_pos   = d[pos_col].abs().mean()

    return {
        'Ann ret':  ann_ret,
        'Ann vol':  ann_vol,
        'Sharpe':   sharpe,
        'Max DD':   max_dd,
        'Avg |pos|': avg_pos,
        'N weeks':  len(d),
    }

# ---------------------------------------------------------------------------
# RESULTS
# ---------------------------------------------------------------------------

VARIANTS = [
    ('pos_baseline',   'Baseline (binary ±1)'),
    ('pos_t10y3m',     'Scaled by T10Y3M rank'),
    ('pos_walcl',      'Scaled by WALCL WoW rank'),
    ('pos_wtregen',    'Scaled by WTREGEN rank'),
    ('pos_combo_equal','Scaled by equal combo (3)'),
    ('pos_combo_2',    'Scaled by T10Y3M+WALCL'),
]

# Backtest window: from 2010 (enough history for rolling ranks)
bt = df[df['Timestamp'] >= '2010-01-01'].copy()

print("\n" + "="*72)
print("TABLE 1: FULL PERIOD BACKTEST (2010-2026)")
print("="*72)
print(f"{'Variant':<30}{'Ann ret':>9}{'Ann vol':>9}{'Sharpe':>9}"
      f"{'Max DD':>9}{'Avg|pos|':>10}")
print("-"*72)

results = {}
for pos_col, label in VARIANTS:
    r = backtest(bt, pos_col)
    if r:
        results[pos_col] = r
        print(f"{label:<30}{r['Ann ret']*100:>8.2f}%"
              f"{r['Ann vol']*100:>8.2f}%"
              f"{r['Sharpe']:>9.3f}"
              f"{r['Max DD']*100:>8.2f}%"
              f"{r['Avg |pos|']:>9.3f}")

print("\n" + "="*72)
print("TABLE 2: ERA BREAKDOWN")
print("="*72)

ERAS = [
    ('2010-2015', '2010', '2015'),
    ('2016-2019', '2016', '2019'),
    ('2020-2022', '2020', '2022'),
    ('2023-2026', '2023', '2027'),
]

# Header
header = f"{'Era':<12}"
for _, label in VARIANTS:
    short = label.replace('Scaled by ','').replace('Baseline (binary ±1)','Baseline')[:14]
    header += f"{short:>14}"
print(header)
print("-"*72)

for era_label, start, end in ERAS:
    sub = bt[(bt['Timestamp'] >= start) & (bt['Timestamp'] < end)]
    row = f"{era_label:<12}"
    for pos_col, _ in VARIANTS:
        r = backtest(sub, pos_col)
        row += f"{r['Sharpe']:>14.3f}" if r else f"{'--':>14}"
    print(row)

print("\n" + "="*72)
print("TABLE 3: SCALAR CORRELATION WITH FORWARD RETURNS")
print("Prior: each scalar should positively correlate with signal * fwd_ret")
print("(i.e. does the scalar correctly up-weight good signal weeks?)")
print("="*72)

fwd_col = 'ZN_Fwd_4w'
d_ic = bt[['sig_rank', 't10y3m_rank', 'walcl_wow_rank',
           'wtregen_rank', fwd_col]].dropna().copy()

# Signed return: what the signal earns (direction * fwd)
d_ic['direction'] = 0.0
d_ic.loc[d_ic['sig_rank'] > 0.6, 'direction'] =  1.0
d_ic.loc[d_ic['sig_rank'] < 0.4, 'direction'] = -1.0
d_ic['signal_ret'] = d_ic['direction'] * d_ic[fwd_col]

print(f"\n{'Scalar':<25}{'Corr w/ signal ret':>20}{'Corr w/ fwd ret':>18}")
print("-"*65)
for col, label in [
    ('t10y3m_rank',    'T10Y3M rank'),
    ('walcl_wow_rank', 'WALCL WoW rank'),
    ('wtregen_rank',   'WTREGEN rank'),
]:
    c1 = spearmanr(d_ic[col], d_ic['signal_ret'])[0]
    c2 = spearmanr(d_ic[col], d_ic[fwd_col])[0]
    print(f"{label:<25}{c1:>20.3f}{c2:>18.3f}")

print("\n" + "="*72)
print("TABLE 4: ANNUAL SHARPE COMPARISON — BASELINE vs BEST SCALED")
print("="*72)

print(f"\n{'Year':<8}", end='')
for _, label in VARIANTS[:4]:
    short = label.replace('Scaled by ','').replace('Baseline (binary ±1)','Baseline')[:13]
    print(f"{short:>14}", end='')
print()
print("-"*64)

for year in range(2010, 2027):
    sub = bt[bt['Timestamp'].dt.year == year]
    if len(sub) < 20:
        continue
    row = f"{year:<8}"
    for pos_col, _ in VARIANTS[:4]:
        r = backtest(sub, pos_col, fwd_col='ZN_Fwd_1w')
        row += f"{r['Sharpe']:>14.3f}" if r else f"{'--':>14}"
    print(row)

# ---------------------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------------------

save_cols = ['Timestamp', 'ZN_Close', 'sig_rank', 'direction',
             't10y3m_rank', 'walcl_wow_rank', 'wtregen_rank',
             'scalar_combo_equal', 'pos_baseline', 'pos_t10y3m',
             'pos_walcl', 'pos_wtregen', 'pos_combo_equal',
             'ZN_Fwd_1w', 'ZN_Fwd_4w', 'T10Y3M', 'WALCL_WoW', 'WTREGEN',
             'Regime']
save_cols = [c for c in save_cols if c in df.columns]
df[save_cols].to_csv(OUT_PATH, index=False)
print(f"\nSaved to {OUT_PATH}")
