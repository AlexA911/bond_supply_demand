"""
momentum_cot_filter.py

Builds a yield trend momentum signal on ZN using US10YR and US2YR yields,
then tests two COT blocking logics:

    Block A: block when COT confirms momentum (crowding hypothesis)
             - don't trade when positioning is already in the direction of signal
    Block B: block when COT contradicts momentum (confirmation hypothesis)
             - only trade when positioning is aligned with momentum signal

Prior (documented before running):
    Yield trend momentum: rate cycles are persistent (central bank cycles
    overshoot and reverse slowly). Falling yield trend -> long ZN.
    Rising yield trend -> short ZN.

    Yield divergence: 2yr momentum reflects policy expectations,
    10yr momentum reflects growth/inflation/supply. Divergence signals
    curve reshaping and regime transitions.

    Lookbacks: medium (13-26w) expected to be most consistent for ZN.
    Short (4-8w) noisier. Long (52w) slow at inflection points.

    Block A (crowding): COT confirms momentum = crowded trade = lower
    expected return because marginal buyer/seller already acted.

    Block B (confirmation): COT contradicts momentum = don't fight
    positioning = smart money is telling you something.
"""

import pandas as pd
import numpy as np
import os
from scipy.stats import spearmanr
import warnings
from scipy.stats import ConstantInputWarning
warnings.filterwarnings('ignore', category=ConstantInputWarning)

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR    = os.path.join(PROJECT_DIR, 'data')
SIZING_PATH = os.path.join(DATA_DIR, 'merged', 'ZN_position_sizing.csv')
OHLC_PATH   = os.path.join(DATA_DIR, 'ohlc',   'ZN_US10YR_1d.csv')
ZT_PATH     = os.path.join(DATA_DIR, 'ohlc',   'ZT_US2YR_1d.csv')
FRED_PATH   = os.path.join(DATA_DIR, 'fred',   'FRED_combined_weekly.csv')
OUT_PATH    = os.path.join(DATA_DIR, 'merged', 'ZN_momentum_cot.csv')

# ---------------------------------------------------------------------------
# LOAD & BUILD WEEKLY DATASET
# ---------------------------------------------------------------------------

# Position sizing file has ZN weekly + COT signal ranks
ps = pd.read_csv(SIZING_PATH, parse_dates=['Timestamp'])

# Load ZN OHLC daily -> resample to weekly for yield
ohlc_zn = pd.read_csv(OHLC_PATH, parse_dates=['Timestamp'])
ohlc_zn_w = (ohlc_zn[['Timestamp','ZN_Close','US10YR_Close']]
             .set_index('Timestamp').resample('W-TUE').last().reset_index())

# Load ZT OHLC daily -> resample to weekly for 2yr yield
ohlc_zt = pd.read_csv(ZT_PATH, parse_dates=['Timestamp'])
ohlc_zt_w = (ohlc_zt[['Timestamp','US2YR_Close']]
             .set_index('Timestamp').resample('W-TUE').last().reset_index())

# Merge everything
df = pd.merge(ps, ohlc_zn_w, on='Timestamp', how='inner')
df = pd.merge(df, ohlc_zt_w, on='Timestamp', how='left')
df = df.sort_values('Timestamp').reset_index(drop=True)

print(f"Dataset: {len(df)} weekly obs | "
      f"{df['Timestamp'].min().date()} -> {df['Timestamp'].max().date()}")

# ---------------------------------------------------------------------------
# YIELD TREND MOMENTUM SIGNAL
# MA crossover: fast MA < slow MA on yield -> yields falling -> long ZN
# Using yield directly: falling yield = price rising = positive momentum
# ---------------------------------------------------------------------------

LOOKBACKS = {
    'short_4_8':   (4,  8),
    'short_6_13':  (6,  13),
    'medium_13_26':(13, 26),
    'medium_26_52':(26, 52),
    'long_26_52':  (26, 52),   # same as above, kept for clarity
    'long_13_52':  (13, 52),
    'long_52_104': (52, 104),
}

# Remove duplicate
LOOKBACKS = {
    '4w_8w':    (4,  8),
    '6w_13w':   (6,  13),
    '13w_26w':  (13, 26),
    '13w_52w':  (13, 52),
    '26w_52w':  (26, 52),
    '52w_104w': (52, 104),
}

for name, (fast, slow) in LOOKBACKS.items():
    # 10yr yield MA crossover: fast < slow means yields falling -> bullish ZN
    df[f'mom10_{name}'] = np.where(
        df['US10YR_Close'].rolling(fast).mean() <
        df['US10YR_Close'].rolling(slow).mean(), 1, -1
    )
    # 2yr yield MA crossover
    df[f'mom2_{name}'] = np.where(
        df['US2YR_Close'].rolling(fast).mean() <
        df['US2YR_Close'].rolling(slow).mean(), 1, -1
    )
    # Combined: both yields trending same direction
    df[f'mom_both_{name}'] = np.where(
        (df[f'mom10_{name}'] == df[f'mom2_{name}']),
        df[f'mom10_{name}'],   # both agree: use that direction
        0                       # diverging: flat
    )
    # Divergence signal: 10yr and 2yr moving differently
    # +1 = 10yr falling faster (bull steepener / long-end rally)
    # -1 = 2yr falling faster (bull flattener / front-end rally)
    df[f'mom_div_{name}'] = df[f'mom10_{name}'] - df[f'mom2_{name}']
    # -2 = 10yr rising, 2yr falling (bear steepener, worst for ZN)
    # +2 = 10yr falling, 2yr rising (bull steepener, best for ZN)
    #  0 = both same direction

# COT signal: use sig_rank from position sizing file
# Already have: sig_rank, direction (±1/0)

# ---------------------------------------------------------------------------
# BACKTEST FUNCTION
# ---------------------------------------------------------------------------

def backtest(data, pos_col, fwd_col='ZN_Fwd_1w'):
    d = data[[pos_col, fwd_col]].dropna().copy()
    d['ret'] = d[pos_col].shift(1) * d[fwd_col]
    d = d.dropna(subset=['ret'])
    if len(d) < 30:
        return None
    cum     = (1 + d['ret']).cumprod()
    n_yrs   = len(d) / 52
    ann_ret = (cum.iloc[-1]) ** (1/n_yrs) - 1
    ann_vol = d['ret'].std() * np.sqrt(52)
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd  = (cum / cum.cummax() - 1).min()
    n_trades= (d[pos_col] != 0).sum()
    return dict(ann_ret=ann_ret, ann_vol=ann_vol, sharpe=sharpe,
                max_dd=max_dd, n_trades=n_trades, n=len(d))

def fmt(r, key):
    if r is None: return '--'
    if key in ('ann_ret','ann_vol','max_dd'): return f"{r[key]*100:.1f}%"
    if key == 'sharpe': return f"{r[key]:.3f}"
    return str(r[key])

# Backtest window
bt = df[df['Timestamp'] >= '2010-01-01'].copy()

# ---------------------------------------------------------------------------
# TABLE 1: MOMENTUM SIGNAL STANDALONE — ALL LOOKBACKS, BOTH YIELDS
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 1: MOMENTUM SIGNAL STANDALONE")
print("(yield MA crossover — no COT filter)")
print("="*72)
print(f"{'Lookback':<14}{'10yr SR':>9}{'2yr SR':>9}{'Both SR':>9}"
      f"{'Div SR':>9}{'10yr Ann':>10}{'Both Ann':>10}")
print("-"*72)

momentum_results = {}
for name in LOOKBACKS:
    r10  = backtest(bt, f'mom10_{name}')
    r2   = backtest(bt, f'mom2_{name}')
    rb   = backtest(bt, f'mom_both_{name}')
    rd   = backtest(bt, f'mom_div_{name}')
    momentum_results[name] = {'10yr': r10, '2yr': r2, 'both': rb, 'div': rd}
    print(f"{name:<14}"
          f"{fmt(r10,'sharpe'):>9}{fmt(r2,'sharpe'):>9}"
          f"{fmt(rb,'sharpe'):>9}{fmt(rd,'sharpe'):>9}"
          f"{fmt(r10,'ann_ret'):>10}{fmt(rb,'ann_ret'):>10}")

# ---------------------------------------------------------------------------
# TABLE 2: COT FILTER APPLIED TO BEST MOMENTUM SIGNALS
# Block A: block when COT confirms momentum (crowding)
# Block B: block when COT contradicts momentum (confirmation)
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 2: COT FILTER ON MOMENTUM SIGNAL")
print("Block A = skip trade when COT agrees with momentum (crowded)")
print("Block B = skip trade when COT disagrees with momentum (contradicts)")
print("="*72)

# COT direction: +1 if sig_rank > 0.6, -1 if sig_rank < 0.4, else 0
bt['cot_dir'] = 0
bt.loc[bt['sig_rank'] > 0.6, 'cot_dir'] =  1
bt.loc[bt['sig_rank'] < 0.4, 'cot_dir'] = -1

def apply_filter(data, mom_col, block_type):
    d = data.copy()
    mom = d[mom_col]
    cot = d['cot_dir']
    agrees     = (mom == cot) & (cot != 0)
    contradicts= (mom != cot) & (mom != 0) & (cot != 0)
    pos = mom.copy().astype(float)
    if block_type == 'A':
        pos[agrees] = 0      # block crowded trades
    elif block_type == 'B':
        pos[contradicts] = 0  # block contradicted trades — only trade when aligned
    return pos

# Test best looking momentum variants across the two blocking logics
TEST_MOM = ['13w_26w', '26w_52w', '13w_52w', '6w_13w']
TEST_YIELDS = ['mom10', 'mom_both']

print(f"\n{'Signal':<20}{'No filter':>11}{'Block A (crowd)':>16}{'Block B (confirm)':>18}"
      f"{'A-base':>8}{'B-base':>8}")
print("-"*84)

filter_results = {}
for yld in TEST_YIELDS:
    for lb in TEST_MOM:
        col = f'{yld}_{lb}'
        if col not in bt.columns:
            continue
        r_base = backtest(bt, col)

        bt[f'{col}_blockA'] = apply_filter(bt, col, 'A')
        bt[f'{col}_blockB'] = apply_filter(bt, col, 'B')
        r_a = backtest(bt, f'{col}_blockA')
        r_b = backtest(bt, f'{col}_blockB')

        filter_results[col] = {'base': r_base, 'A': r_a, 'B': r_b}

        diff_a = (r_a['sharpe'] - r_base['sharpe']) if (r_a and r_base) else None
        diff_b = (r_b['sharpe'] - r_base['sharpe']) if (r_b and r_base) else None

        label = f"{yld}_{lb}"
        print(f"{label:<20}"
              f"{fmt(r_base,'sharpe'):>11}"
              f"{fmt(r_a,'sharpe'):>16}"
              f"{fmt(r_b,'sharpe'):>18}"
              f"{diff_a:>+8.3f}" if diff_a is not None else f"{'--':>8}",
              end='')
        print(f"{diff_b:>+8.3f}" if diff_b is not None else f"{'--':>8}")

# ---------------------------------------------------------------------------
# TABLE 3: ERA BREAKDOWN FOR BEST COMBINATION
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 3: ERA BREAKDOWN — BEST MOMENTUM + COT FILTER COMBINATIONS")
print("="*72)

ERAS = [
    ('2010-2015', '2010', '2015'),
    ('2016-2019', '2016', '2019'),
    ('2020-2022', '2020', '2022'),
    ('2023-2026', '2023', '2027'),
]

# Show key variants side by side
SHOW_COLS = [
    ('mom10_13w_26w',        'Mom10 13-26w'),
    ('mom_both_13w_26w',     'MomBoth 13-26w'),
    ('mom10_26w_52w',        'Mom10 26-52w'),
    ('mom10_13w_26w_blockA', 'Mom10+BlockA'),
    ('mom10_13w_26w_blockB', 'Mom10+BlockB'),
    ('mom_both_13w_26w_blockA','Both+BlockA'),
    ('mom_both_13w_26w_blockB','Both+BlockB'),
]

header = f"{'Era':<12}"
for col, label in SHOW_COLS:
    header += f"{label[:12]:>13}"
print(header)
print("-"*104)

for era_label, start, end in ERAS:
    sub = bt[(bt['Timestamp'] >= start) & (bt['Timestamp'] < end)]
    row = f"{era_label:<12}"
    for col, _ in SHOW_COLS:
        if col in sub.columns:
            r = backtest(sub, col)
            row += f"{fmt(r,'sharpe'):>13}"
        else:
            row += f"{'--':>13}"
    print(row)

# ---------------------------------------------------------------------------
# TABLE 4: IC OF MOMENTUM SIGNAL BY LOOKBACK
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 4: MOMENTUM SIGNAL IC — WHICH LOOKBACK IS MOST CONSISTENT?")
print("(Spearman rank correlation with 4-week forward return)")
print("="*72)

fwd = 'ZN_Fwd_4w'
print(f"\n{'Lookback':<14}{'IC 10yr':>10}{'IC 2yr':>10}{'IC both':>10}  Annual IC 10yr (consistency check)")
print("-"*80)

for name in LOOKBACKS:
    col10  = f'mom10_{name}'
    col2   = f'mom2_{name}'
    colb   = f'mom_both_{name}'
    d = bt[[col10, col2, colb, fwd]].dropna()
    if len(d) < 50: continue
    ic10 = spearmanr(d[col10], d[fwd])[0]
    ic2  = spearmanr(d[col2],  d[fwd])[0]
    icb  = spearmanr(d[colb],  d[fwd])[0]

    # Annual IC for 10yr
    annual_ics = []
    for yr in range(2010, 2026):
        dy = d[d.index.isin(bt[bt['Timestamp'].dt.year==yr].index)]
        if len(dy) >= 10:
            annual_ics.append(f"{spearmanr(dy[col10], dy[fwd])[0]:+.2f}")
    print(f"{name:<14}{ic10:>10.3f}{ic2:>10.3f}{icb:>10.3f}  {' '.join(annual_ics)}")


# ---------------------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------------------

# Ensure cot_dir is saved for downstream scripts
if 'cot_dir' not in df.columns:
    df['cot_dir'] = 0
    df.loc[df['sig_rank'] > 0.6, 'cot_dir'] =  1
    df.loc[df['sig_rank'] < 0.4, 'cot_dir'] = -1

# Add ZN_Fwd_8w from OHLC if not present
if 'ZN_Fwd_8w' not in df.columns:
    ohlc_zn = pd.read_csv(os.path.join(PROJECT_DIR, 'data', 'ohlc', 'ZN_US10YR_1d.csv'),
                          parse_dates=['Timestamp'])
    ohlc_w = (ohlc_zn[['Timestamp','ZN_Close']]
              .set_index('Timestamp').resample('W-TUE').last().reset_index())
    ohlc_w['ZN_Fwd_8w'] = ohlc_w['ZN_Close'].pct_change(8).shift(-8)
    df = pd.merge(df, ohlc_w[['Timestamp','ZN_Fwd_8w']], on='Timestamp', how='left')

df.to_csv(OUT_PATH, index=False)
print(f"\nSaved: {OUT_PATH}")
print(f"Shape: {df.shape}")