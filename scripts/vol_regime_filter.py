"""
vol_regime_filter.py

Tests volatility regime as a continuous position scalar on the ZN refined signal.

Two measures tested independently:
    1. VIX (implied vol proxy for MOVE) — forward-looking
    2. Realised yield vol — rolling std of weekly US10YR changes — backward-looking

Scaling method: percentile rank (0 to 1) over rolling 104w window
    High vol rank -> large position (signal has room to earn)
    Low vol rank  -> small position (trend signals fail in quiet markets)

Final position = signal_direction (+1/0/-1) * vol_rank (0 to 1)

Prior:
    Gap period 2013-2019 = suppressed vol environment
    Vol filter should naturally reduce exposure in those years
    without needing to identify a positive alternative signal
    High vol regimes: 2008-09, 2020 COVID, 2022 hike cycle
    Low vol regimes:  2013-2019 ZIRP, 2017 melt-up

Script is built to accept MOVE index as drop-in replacement for VIX
when that data becomes available — swap VIX_PATH and VOL_COL.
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
VIX_PATH    = os.path.join(DATA_DIR, 'fred', 'VIXCLS.csv')
REFINED_PATH= os.path.join(DATA_DIR, 'merged', 'ZN_refined_signal.csv')
OHLC_PATH   = os.path.join(DATA_DIR, 'ohlc',  'ZN_US10YR_1d.csv')
OUT_PATH    = os.path.join(DATA_DIR, 'merged', 'ZN_vol_filter.csv')

ROLL_RANK   = 104   # 2yr rolling window for vol percentile rank
REAL_VOL_W  = 13    # Weeks for realised vol calculation
START_DATE  = '2010-01-01'

ERAS = [
    ('2010-2012', '2010', '2012'),
    ('2013-2019', '2013', '2020'),   # gap period
    ('2020-2022', '2020', '2023'),
    ('2023-2026', '2023', '2027'),
]

# ---------------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------------

# VIX — daily, resample to weekly
vix = pd.read_csv(VIX_PATH, parse_dates=['Timestamp'])
vix_w = (vix.set_index('Timestamp')['VIXCLS']
            .resample('W-TUE').last()
            .reset_index()
            .rename(columns={'VIXCLS': 'VIX'}))

# ZN OHLC — for realised yield vol
ohlc = pd.read_csv(OHLC_PATH, parse_dates=['Timestamp'])
ohlc_w = (ohlc[['Timestamp', 'ZN_Close', 'US10YR_Close']]
          .set_index('Timestamp').resample('W-TUE').last().reset_index())
ohlc_w['US10YR_Chg'] = ohlc_w['US10YR_Close'].diff()
ohlc_w['ZN_Fwd_1w']  = ohlc_w['ZN_Close'].pct_change(1).shift(-1)
ohlc_w['ZN_Fwd_4w']  = ohlc_w['ZN_Close'].pct_change(4).shift(-4)

# Realised vol: rolling std of weekly yield changes
ohlc_w['RealVol'] = ohlc_w['US10YR_Chg'].rolling(REAL_VOL_W).std()

# Refined signal
refined = pd.read_csv(REFINED_PATH, parse_dates=['Timestamp'])

# Merge everything
df = pd.merge(ohlc_w, vix_w, on='Timestamp', how='left')
df = pd.merge(df, refined[['Timestamp', 'signal']].rename(
    columns={'signal': 'zn_sig'}), on='Timestamp', how='inner')
df = df.sort_values('Timestamp').reset_index(drop=True)

# Forward-fill VIX over any gaps
df['VIX'] = df['VIX'].ffill()

print(f"Dataset: {len(df)} weekly obs | "
      f"{df['Timestamp'].min().date()} -> {df['Timestamp'].max().date()}")
print(f"VIX range    : {df['VIX'].min():.1f} - {df['VIX'].max():.1f}")
print(f"RealVol range: {df['RealVol'].min():.3f} - {df['RealVol'].max():.3f}")
print(f"Current VIX  : {df['VIX'].iloc[-1]:.1f}")
print(f"Current RealVol: {df['RealVol'].iloc[-1]:.3f}")

# ---------------------------------------------------------------------------
# BUILD VOL SCALARS
# ---------------------------------------------------------------------------

# Rolling percentile rank — high vol = high rank = large position
df['vix_rank']     = df['VIX'].rolling(ROLL_RANK, min_periods=52).rank(pct=True)
df['realvol_rank'] = df['RealVol'].rolling(ROLL_RANK, min_periods=52).rank(pct=True)

# Scaled positions: signal direction * vol scalar
df['pos_unscaled']    = df['zn_sig']                              # baseline
df['pos_vix']         = df['zn_sig'] * df['vix_rank']            # VIX scaled
df['pos_realvol']     = df['zn_sig'] * df['realvol_rank']        # RealVol scaled
df['pos_avg']         = df['zn_sig'] * ((df['vix_rank'] +
                                         df['realvol_rank']) / 2) # Average of both

# Also test inverted scaling (high vol = small position) to confirm direction
df['pos_vix_inv']     = df['zn_sig'] * (1 - df['vix_rank'])

print(f"\nVol rank stats (post-2010):")
bt_check = df[df['Timestamp'] >= START_DATE]
print(f"  VIX rank     : mean={bt_check['vix_rank'].mean():.3f}  "
      f"std={bt_check['vix_rank'].std():.3f}")
print(f"  RealVol rank : mean={bt_check['realvol_rank'].mean():.3f}  "
      f"std={bt_check['realvol_rank'].std():.3f}")
print(f"  Corr VIX vs RealVol rank: "
      f"{bt_check['vix_rank'].corr(bt_check['realvol_rank']):.3f}")

# ---------------------------------------------------------------------------
# BACKTEST FUNCTION
# ---------------------------------------------------------------------------

def backtest(data, pos_col, fwd_col='ZN_Fwd_1w', min_obs=20):
    d = data[[pos_col, fwd_col]].dropna().copy()
    d['ret'] = d[pos_col].shift(1) * d[fwd_col]
    d = d.dropna(subset=['ret'])
    if len(d) < min_obs: return None
    cum     = (1 + d['ret']).cumprod()
    n_yrs   = len(d) / 52
    ann_ret = cum.iloc[-1] ** (1/n_yrs) - 1
    ann_vol = d['ret'].std() * np.sqrt(52)
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd  = (cum / cum.cummax() - 1).min()
    avg_pos = d[pos_col].abs().mean()
    return dict(sharpe=sharpe, ann_ret=ann_ret, ann_vol=ann_vol,
                max_dd=max_dd, avg_pos=avg_pos, n=len(d))

def f(r, k):
    if r is None: return '--'
    v = r[k]
    if k in ('ann_ret','ann_vol','max_dd'): return f"{v*100:.1f}%"
    if k == 'sharpe': return f"{v:.3f}"
    if k == 'avg_pos': return f"{v:.3f}"
    return str(v)

bt = df[df['Timestamp'] >= START_DATE].copy()

# ---------------------------------------------------------------------------
# TABLE 1: FULL PERIOD — ALL VARIANTS
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 1: FULL PERIOD PERFORMANCE (2010-2026)")
print("="*72)
print(f"\n{'Signal':<30}{'Sharpe':>9}{'Ann ret':>9}{'Ann vol':>9}"
      f"{'Max DD':>9}{'Avg|pos|':>10}")
print("-"*72)

VARIANTS = [
    ('pos_unscaled',  'ZN refined (unscaled)'),
    ('pos_vix',       'ZN × VIX rank'),
    ('pos_realvol',   'ZN × RealVol rank'),
    ('pos_avg',       'ZN × avg(VIX, RealVol)'),
    ('pos_vix_inv',   'ZN × (1-VIX rank) [inverted]'),
]

for col, label in VARIANTS:
    r = backtest(bt, col)
    print(f"{label:<30}{f(r,'sharpe'):>9}{f(r,'ann_ret'):>9}"
          f"{f(r,'ann_vol'):>9}{f(r,'max_dd'):>9}{f(r,'avg_pos'):>10}")

# ---------------------------------------------------------------------------
# TABLE 2: ERA BREAKDOWN
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 2: ERA BREAKDOWN — UNSCALED vs VIX vs REALVOL")
print("="*72)

show_variants = [
    ('pos_unscaled', 'Unscaled'),
    ('pos_vix',      'VIX scaled'),
    ('pos_realvol',  'RealVol scaled'),
    ('pos_avg',      'Avg scaled'),
]

header = f"{'Era':<14}"
for _, lbl in show_variants:
    header += f"{lbl:>13}"
print(header)
print("-"*70)

for era_label, start, end in ERAS:
    sub = bt[(bt['Timestamp'] >= start) & (bt['Timestamp'] < end)]
    row = f"{era_label:<14}"
    for col, _ in show_variants:
        r = backtest(sub, col, min_obs=10)
        row += f"{f(r,'sharpe'):>13}"
    print(row)

# ---------------------------------------------------------------------------
# TABLE 3: ANNUAL BREAKDOWN — KEY COMPARISON
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 3: ANNUAL BREAKDOWN")
print("="*72)
print(f"\n{'Year':<8}{'Unscaled':>10}{'VIX scaled':>12}{'RealVol':>10}"
      f"{'VIX rank':>10}{'Gap yr?':>10}")
print("-"*62)

bt['year'] = bt['Timestamp'].dt.year
for yr in sorted(bt['year'].unique()):
    sub = bt[bt['year'] == yr]
    if len(sub) < 20: continue
    r_un = backtest(sub, 'pos_unscaled', min_obs=8)
    r_vx = backtest(sub, 'pos_vix',      min_obs=8)
    r_rv = backtest(sub, 'pos_realvol',  min_obs=8)
    vix_mean = sub['vix_rank'].mean()
    gap = '*** GAP' if 2013 <= yr <= 2019 else ''
    print(f"{yr:<8}{f(r_un,'sharpe'):>10}{f(r_vx,'sharpe'):>12}"
          f"{f(r_rv,'sharpe'):>10}{vix_mean:>10.2f}{gap:>10}")

# ---------------------------------------------------------------------------
# TABLE 4: VIX REGIME — SIGNAL QUALITY BY VOL QUINTILE
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 4: SIGNAL QUALITY BY VIX RANK QUINTILE")
print("Prior: Q5 (high vol) should earn more than Q1 (low vol)")
print("="*72)

d_q = bt[['vix_rank', 'pos_unscaled', 'ZN_Fwd_1w',
           'ZN_Fwd_4w']].dropna().copy()
d_q['q'] = pd.qcut(d_q['vix_rank'], 5,
                    labels=['Q1\n(low vol)','Q2','Q3','Q4','Q5\n(high vol)'])

print(f"\n{'Quintile':<14}{'SR 1w':>9}{'SR 4w':>9}"
      f"{'Ann ret 1w':>12}{'Avg VIX rank':>14}")
print("-"*60)

for q in ['Q1\n(low vol)','Q2','Q3','Q4','Q5\n(high vol)']:
    sub = d_q[d_q['q'] == q]
    r1 = backtest(sub, 'pos_unscaled', fwd_col='ZN_Fwd_1w', min_obs=20)
    r4 = backtest(sub, 'pos_unscaled', fwd_col='ZN_Fwd_4w', min_obs=20)
    vr = sub['vix_rank'].mean()
    print(f"{q.replace(chr(10),' '):<14}"
          f"{f(r1,'sharpe'):>9}{f(r4,'sharpe'):>9}"
          f"{f(r1,'ann_ret'):>12}{vr:>14.2f}")

# ---------------------------------------------------------------------------
# TABLE 5: SENSITIVITY — ROLLING WINDOW FOR VOL RANK
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 5: SENSITIVITY — ROLLING RANK WINDOW (VIX)")
print("Does the result hold across different lookback windows?")
print("="*72)
print(f"\n{'Window':<10}{'SR full':>9}{'SR gap':>9}{'SR 2023+':>10}"
      f"{'Ann ret':>9}{'vs 104w':>9}")
print("-"*58)

anchor_sr = None
gap_sub  = bt[(bt['Timestamp'] >= '2013-01-01') &
              (bt['Timestamp'] < '2020-01-01')]
post_sub = bt[bt['Timestamp'] >= '2023-01-01']

for w in [26, 39, 52, 78, 104, 156, 208]:
    bt[f'vix_r_{w}'] = bt['VIX'].rolling(w, min_periods=w//2).rank(pct=True)
    bt[f'pos_v_{w}'] = bt['zn_sig'] * bt[f'vix_r_{w}']
    r_full = backtest(bt, f'pos_v_{w}')
    r_gap  = backtest(bt[(bt['Timestamp'] >= '2013-01-01') &
                         (bt['Timestamp'] < '2020-01-01')], f'pos_v_{w}', min_obs=10)
    r_post = backtest(bt[bt['Timestamp'] >= '2023-01-01'], f'pos_v_{w}', min_obs=10)
    if w == ROLL_RANK:
        anchor_sr = r_full['sharpe'] if r_full else None
        marker = ' <-- anchor'
    else:
        marker = ''
    delta = f"{r_full['sharpe']-anchor_sr:+.3f}" \
            if (r_full and anchor_sr) else '--'
    print(f"{str(w)+'w':<10}{f(r_full,'sharpe'):>9}"
          f"{f(r_gap,'sharpe'):>9}{f(r_post,'sharpe'):>10}"
          f"{f(r_full,'ann_ret'):>9}{delta:>9}{marker}")


# ---------------------------------------------------------------------------
# CURRENT STATE
# ---------------------------------------------------------------------------

latest = df.iloc[-1]
print(f"\n{'='*72}")
print(f"CURRENT STATE ({df['Timestamp'].iloc[-1].date()})")
print(f"{'='*72}")
print(f"  VIX              : {latest['VIX']:.1f}")
print(f"  VIX rank (104w)  : {latest['vix_rank']:.3f}  "
      f"({'high' if latest['vix_rank']>0.7 else 'low' if latest['vix_rank']<0.3 else 'mid'} vol)")
print(f"  RealVol rank     : {latest['realvol_rank']:.3f}")
print(f"  ZN signal        : {latest['zn_sig']:+.0f}")
print(f"  Scaled pos (VIX) : {latest['zn_sig']*latest['vix_rank']:+.3f}")
print(f"  Scaled pos (RV)  : {latest['zn_sig']*latest['realvol_rank']:+.3f}")

# ---------------------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------------------

save_cols = ['Timestamp', 'ZN_Close', 'US10YR_Close', 'VIX', 'RealVol',
             'vix_rank', 'realvol_rank', 'zn_sig', 'pos_unscaled',
             'pos_vix', 'pos_realvol', 'pos_avg', 'ZN_Fwd_1w', 'ZN_Fwd_4w']
save_cols = [c for c in save_cols if c in df.columns]
df[save_cols].to_csv(OUT_PATH, index=False)
print(f"\nSaved: {OUT_PATH}")
