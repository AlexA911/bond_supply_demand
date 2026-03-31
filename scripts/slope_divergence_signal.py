"""
slope_divergence_signal.py

Builds three refined yield curve slope signal constructions and tests
them with the COT Block B confirmation filter.

Signal constructions (all documented as priors before running):

    1. Raw slope momentum
       Direction of 2s10s spread trend over lookback window.
       MA crossover on the spread itself — cleaner than comparing
       two separate yield MA crossovers.

    2. Slope level + momentum
       Combines the direction of slope trend with the level context.
       Steepening from deep inversion is a stronger signal than
       steepening from already-steep. Encoded as:
       slope_mom * slope_level_rank (0-1 percentile of slope level)

    3. Slope change acceleration
       Second derivative — is the steepening/flattening speeding up?
       Acceleration often leads price more than trend direction alone.
       Encoded as rate of change of the slope change.

Lookbacks tested: 4, 6, 8, 13, 17, 26, 39, 52 weeks.
IC across years used to identify most consistent window.

COT filter: Block B — only trade when COT positioning confirms
signal direction (informed flow, not crowding).
"""

import pandas as pd
import numpy as np
import os
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR    = os.path.join(PROJECT_DIR, 'data')
MOM_PATH    = os.path.join(DATA_DIR, 'merged', 'ZN_momentum_cot.csv')
FRED_PATH   = os.path.join(DATA_DIR, 'fred',   'FRED_combined_weekly.csv')
OHLC_PATH   = os.path.join(DATA_DIR, 'ohlc',   'ZN_US10YR_1d.csv')
OUT_PATH    = os.path.join(DATA_DIR, 'merged', 'ZN_slope_signal.csv')

LOOKBACKS = [4, 6, 8, 13, 17, 26, 39, 52]
ERAS = [
    ('2010-2015', '2010', '2015'),
    ('2016-2019', '2016', '2019'),
    ('2020-2022', '2020', '2022'),
    ('2023-2026', '2023', '2027'),
]

# ---------------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------------

mom = pd.read_csv(MOM_PATH, parse_dates=['Timestamp'])
fred = pd.read_csv(FRED_PATH, parse_dates=['Timestamp'])
ohlc = pd.read_csv(OHLC_PATH, parse_dates=['Timestamp'])

# Weekly OHLC
ohlc_w = (ohlc[['Timestamp','ZN_Close']]
          .set_index('Timestamp').resample('W-TUE').last().reset_index())

# FRED: T10Y2Y is the 2s10s spread (10yr minus 2yr)
fred_sub = fred[['Timestamp','T10Y2Y','T10Y3M','DGS10','DGS2']].copy()

# Select only columns that exist in the file
mom_cols = ['Timestamp', 'sig_rank', 'direction', 'ZN_Fwd_1w', 'ZN_Fwd_4w']
optional = ['ZN_Fwd_8w', 'cot_dir']
mom_cols += [c for c in optional if c in mom.columns]
df = pd.merge(mom[mom_cols], fred_sub, on='Timestamp', how='inner')
df = pd.merge(df, ohlc_w, on='Timestamp', how='inner')
df = df.sort_values('Timestamp').reset_index(drop=True)

# Recompute cot_dir and ZN_Fwd_8w if missing
if 'cot_dir' not in df.columns:
    df['cot_dir'] = 0
    df.loc[df['sig_rank'] > 0.6, 'cot_dir'] =  1
    df.loc[df['sig_rank'] < 0.4, 'cot_dir'] = -1

if 'ZN_Fwd_8w' not in df.columns:
    df['ZN_Fwd_8w'] = df['ZN_Close'].pct_change(8).shift(-8)

print(f"Dataset: {len(df)} weekly obs | "
      f"{df['Timestamp'].min().date()} -> {df['Timestamp'].max().date()}")
print(f"T10Y2Y range: {df['T10Y2Y'].min():.2f} to {df['T10Y2Y'].max():.2f}")
print(f"Current T10Y2Y: {df['T10Y2Y'].iloc[-1]:.2f}")

# ---------------------------------------------------------------------------
# BUILD SLOPE SIGNALS
# ---------------------------------------------------------------------------

ROLL_RANK = 104  # 2yr window for all rolling ranks

def rolling_rank(s, w=ROLL_RANK):
    return s.rolling(w, min_periods=w//2).rank(pct=True)

# Slope level rank (where is the curve relative to its history)
df['slope_level_rank'] = rolling_rank(df['T10Y2Y'])

# Week-on-week slope change
df['slope_chg'] = df['T10Y2Y'].diff()

for lb in LOOKBACKS:
    # ------------------------------------------------------------------
    # 1. RAW SLOPE MOMENTUM
    #    Fast MA < Slow MA on T10Y2Y -> spread narrowing (flattening)
    #    Fast MA > Slow MA -> spread widening (steepening) -> long ZN
    #    Signal: +1 steepening, -1 flattening
    # ------------------------------------------------------------------
    fast = max(2, lb // 2)
    slow = lb
    df[f'slope_mom_{lb}w'] = np.where(
        df['T10Y2Y'].rolling(fast).mean() >
        df['T10Y2Y'].rolling(slow).mean(),
        1, -1
    )

    # ------------------------------------------------------------------
    # 2. SLOPE LEVEL + MOMENTUM COMBINED
    #    Momentum direction * slope level rank
    #    Steepening from deep inversion (low rank) -> weak signal
    #    Steepening from normal/steep (high rank)  -> strong signal
    #    Range: -1 to +1 (signed by momentum, scaled by level rank)
    # ------------------------------------------------------------------
    df[f'slope_lev_mom_{lb}w'] = (
        df[f'slope_mom_{lb}w'] * df['slope_level_rank']
    )
    # Rescale to [-1, +1]: level rank is 0-1, so multiply by 2 and subtract 1
    # Then sign it with momentum direction
    # Alternative cleaner: use level rank as confidence, not direction modifier
    # -> position = momentum_dir * level_rank (0 to 1 scaling, same as pos sizing)
    # We keep this as a continuous scalar signal

    # ------------------------------------------------------------------
    # 3. SLOPE CHANGE ACCELERATION
    #    Rate of change of the slope change over lookback
    #    Positive acceleration = steepening speeding up -> long ZN
    #    Uses rolling mean of slope_chg to smooth noise
    # ------------------------------------------------------------------
    df[f'slope_accel_{lb}w'] = df['slope_chg'].rolling(lb).mean()
    # Convert to directional signal: +1 if accelerating steeper, -1 if flattening
    df[f'slope_accel_dir_{lb}w'] = np.where(
        df[f'slope_accel_{lb}w'] > 0, 1, -1
    )
    # Rank-normalise the acceleration for use as a scalar
    df[f'slope_accel_rank_{lb}w'] = rolling_rank(df[f'slope_accel_{lb}w'])

# ---------------------------------------------------------------------------
# BACKTEST FUNCTION
# ---------------------------------------------------------------------------

def backtest(data, pos_col, fwd_col='ZN_Fwd_1w'):
    d = data[[pos_col, fwd_col]].dropna().copy()
    if len(d) < 30: return None
    d['ret'] = d[pos_col].shift(1) * d[fwd_col]
    d = d.dropna(subset=['ret'])
    if len(d) < 30: return None
    cum     = (1 + d['ret']).cumprod()
    n_yrs   = len(d) / 52
    ann_ret = cum.iloc[-1] ** (1/n_yrs) - 1
    ann_vol = d['ret'].std() * np.sqrt(52)
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd  = (cum / cum.cummax() - 1).min()
    return dict(sharpe=sharpe, ann_ret=ann_ret, ann_vol=ann_vol,
                max_dd=max_dd, n=len(d))

def apply_block_b(data, mom_col):
    """Block B: only trade when COT confirms momentum direction."""
    pos = data[mom_col].copy().astype(float)
    cot = data['cot_dir']
    # Block when they disagree (and both are non-zero)
    contradicts = (pos != cot) & (pos != 0) & (cot != 0)
    pos[contradicts] = 0
    return pos

bt = df[df['Timestamp'] >= '2010-01-01'].copy()

# ---------------------------------------------------------------------------
# TABLE 1: IC BY LOOKBACK — ALL THREE CONSTRUCTIONS
# ---------------------------------------------------------------------------

print("\n" + "="*80)
print("TABLE 1: IC BY LOOKBACK — WHICH CONSTRUCTION AND WINDOW IS MOST CONSISTENT?")
print("(Spearman IC with 4-week forward return, full period + annual breakdown)")
print("="*80)

FWD = 'ZN_Fwd_4w'
YEARS = list(range(2010, 2026))

ic_results = {}
for lb in LOOKBACKS:
    for sig_type, col in [
        ('momentum',    f'slope_mom_{lb}w'),
        ('lev+mom',     f'slope_lev_mom_{lb}w'),
        ('accel',       f'slope_accel_dir_{lb}w'),
    ]:
        d = bt[[col, FWD]].dropna()
        if len(d) < 50: continue
        ic_full = spearmanr(d[col], d[FWD])[0]

        annual = []
        for yr in YEARS:
            dy = bt[bt['Timestamp'].dt.year == yr][[col, FWD]].dropna()
            if len(dy) >= 8 and dy[col].std() > 0:
                annual.append(spearmanr(dy[col], dy[FWD])[0])
            else:
                annual.append(np.nan)

        pct_pos = np.nanmean([1 if x > 0 else 0 for x in annual if not np.isnan(x)])
        mean_ann = np.nanmean(annual)
        ic_results[(lb, sig_type)] = {
            'ic_full': ic_full, 'mean_ann_ic': mean_ann,
            'pct_pos': pct_pos, 'annual': annual
        }

# Sort by mean annual IC (most consistent)
sorted_results = sorted(ic_results.items(),
                        key=lambda x: x[1]['mean_ann_ic'], reverse=True)

print(f"\n{'Lookback':<10}{'Type':<12}{'IC full':>9}{'IC mean ann':>12}"
      f"{'% pos yrs':>11}{'Annual ICs (2010-2025)'}")
print("-"*110)

for (lb, sig_type), r in sorted_results[:20]:  # top 20
    annual_str = ' '.join([f"{x:+.2f}" if not np.isnan(x) else '  nan'
                           for x in r['annual']])
    print(f"{str(lb)+'w':<10}{sig_type:<12}"
          f"{r['ic_full']:>9.3f}{r['mean_ann_ic']:>12.3f}"
          f"{r['pct_pos']:>10.0%}  {annual_str}")

# ---------------------------------------------------------------------------
# TABLE 2: BEST SIGNALS — STANDALONE vs COT BLOCK B
# ---------------------------------------------------------------------------

print("\n" + "="*80)
print("TABLE 2: TOP SIGNALS — STANDALONE vs COT BLOCK B")
print("="*80)

# Pick top 8 by mean annual IC
top_signals = [(lb, sig_type) for (lb, sig_type), _ in sorted_results[:8]]

print(f"\n{'Signal':<22}{'SR alone':>10}{'SR+BlockB':>11}{'Delta':>8}"
      f"{'Ann ret':>9}{'Max DD':>9}")
print("-"*72)

best_results = {}
for lb, sig_type in top_signals:
    if sig_type == 'momentum':
        col = f'slope_mom_{lb}w'
    elif sig_type == 'lev+mom':
        col = f'slope_lev_mom_{lb}w'
    else:
        col = f'slope_accel_dir_{lb}w'

    bt[f'{col}_blockB'] = apply_block_b(bt, col)
    r_base = backtest(bt, col)
    r_filt = backtest(bt, f'{col}_blockB')
    best_results[(lb, sig_type)] = {'base': r_base, 'filt': r_filt, 'col': col}

    delta = (r_filt['sharpe'] - r_base['sharpe']) if (r_base and r_filt) else None
    label = f"{sig_type}_{lb}w"
    print(f"{label:<22}"
          f"{r_base['sharpe'] if r_base else 0:>10.3f}"
          f"{r_filt['sharpe'] if r_filt else 0:>11.3f}"
          f"{delta:>+8.3f}"
          f"{r_filt['ann_ret']*100 if r_filt else 0:>8.1f}%"
          f"{r_filt['max_dd']*100 if r_filt else 0:>8.1f}%")

# ---------------------------------------------------------------------------
# TABLE 3: ERA BREAKDOWN FOR TOP COMBINATIONS
# ---------------------------------------------------------------------------

print("\n" + "="*80)
print("TABLE 3: ERA BREAKDOWN — TOP SIGNAL + COT BLOCK B")
print("="*80)

# Select top 5 by filtered Sharpe
top5 = sorted(best_results.items(),
              key=lambda x: x[1]['filt']['sharpe'] if x[1]['filt'] else -99,
              reverse=True)[:5]

labels = [f"{st[:4]}_{lb}w" for (lb, st), _ in top5]
cols_filt = [v['col'] + '_blockB' for _, v in top5]
cols_base = [v['col'] for _, v in top5]

header = f"{'Era':<12}"
for lbl in labels:
    header += f"{lbl:>13}"
print(header + "   (filtered)")
print("-"*80)

for era_label, start, end in ERAS:
    sub = bt[(bt['Timestamp'] >= start) & (bt['Timestamp'] < end)]
    row = f"{era_label:<12}"
    for col in cols_filt:
        r = backtest(sub, col)
        row += f"{r['sharpe']:>13.3f}" if r else f"{'--':>13}"
    print(row)

# ---------------------------------------------------------------------------
# TABLE 4: COMPOSITE SIGNAL — BEST SLOPE + COT
# ---------------------------------------------------------------------------

print("\n" + "="*80)
print("TABLE 4: COMPOSITE SIGNAL — SLOPE MOMENTUM + COT RANK (CONTINUOUS)")
print("Prior: combine slope direction with COT rank as continuous size scalar")
print("="*80)

# Use best standalone slope signal from top5
best_lb, best_type = top5[0][0]
best_col = top5[0][1]['col']

# Composite: slope direction * COT rank (0-1 scale)
# COT rank as size scalar (not binary block)
bt['cot_size'] = bt['sig_rank'].fillna(0.5)

# When slope says long (+1): size = cot_rank (high rank = big long)
# When slope says short (-1): size = 1 - cot_rank (low rank = big short)
bt['composite_pos'] = np.where(
    bt[best_col] == 1,
    bt[best_col] * bt['cot_size'],         # long: scale by COT long rank
    bt[best_col] * (1 - bt['cot_size'])    # short: scale by COT short rank
)

r_comp = backtest(bt, 'composite_pos')
r_base = best_results[(best_lb, best_type)]['base']
r_filt = best_results[(best_lb, best_type)]['filt']

print(f"\n{'Variant':<30}{'Sharpe':>9}{'Ann ret':>9}{'Ann vol':>9}{'Max DD':>9}")
print("-"*60)
for label, r in [
    (f'Slope alone ({best_type}_{best_lb}w)', r_base),
    (f'+ Block B COT',                         r_filt),
    ('+ Continuous COT scalar',                r_comp),
]:
    if r:
        print(f"{label:<30}{r['sharpe']:>9.3f}"
              f"{r['ann_ret']*100:>8.1f}%"
              f"{r['ann_vol']*100:>8.1f}%"
              f"{r['max_dd']*100:>8.1f}%")

print("\nEra breakdown — composite:")
print(f"{'Era':<12}{'Slope alone':>14}{'Block B':>10}{'Composite':>12}")
print("-"*48)
for era_label, start, end in ERAS:
    sub = bt[(bt['Timestamp'] >= start) & (bt['Timestamp'] < end)]
    ra = backtest(sub, best_col)
    rb = backtest(sub, best_col + '_blockB')
    rc = backtest(sub, 'composite_pos')
    def s(r): return f"{r['sharpe']:>10.3f}" if r else f"{'--':>10}"
    print(f"{era_label:<12}{s(ra)}{s(rb)}{s(rc)}")

# ---------------------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------------------

df.to_csv(OUT_PATH, index=False)
print(f"\nSaved: {OUT_PATH}  |  shape: {df.shape}")
