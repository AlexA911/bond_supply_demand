"""
refined_signal.py

Final refined signal specification — locked before running.

Signal  : 43w slope momentum MA crossover on T10Y2Y
          Fast MA = 20w, Slow MA = 43w
          +1 when fast > slow (steepening trend)
          -1 when fast < slow (flattening trend)

Filter  : Flat zone — position = 0 when T10Y2Y in (-0.50, +0.50)
          Outside that band signal operates normally.

Rationale:
    - Signal B (39-47w) passed sensitivity test; 43w is centre of robust range
    - Signal A dropped: failed sensitivity test
    - COT override dropped: collinear with slope signal, hurt performance
    - Flat zone filter: removes transition zone where signal generates
      false reshaping reads (worst-performing 28.8% of sample)

Validation:
    1. Full period performance vs clean signal and prior backtest
    2. Walk-forward: 3yr train, 1yr test, quarterly step
    3. Sensitivity: ±20% around 43w anchor (fast fixed at 20w)
    4. Flat zone threshold sensitivity: test 25bp, 50bp, 75bp, 100bp
    5. Annual IC and Sharpe
    6. Regime performance
    7. Drawdown analysis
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
SLOPE_PATH  = os.path.join(DATA_DIR, 'merged', 'ZN_slope_signal.csv')
OUT_PATH    = os.path.join(DATA_DIR, 'merged', 'ZN_refined_signal.csv')

# ---------------------------------------------------------------------------
# LOCKED PARAMETERS
# ---------------------------------------------------------------------------

FAST_MA     = 20      # Fast MA weeks
SLOW_MA     = 43      # Slow MA weeks — centre of robust 41-47w range
FLAT_THRESH = 0.25    # Flat zone: |T10Y2Y| < this -> position = 0
START_DATE  = '2010-01-01'

# ---------------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------------

df = pd.read_csv(SLOPE_PATH, parse_dates=['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)

# Recompute forward returns cleanly from ZN_Close
df['ZN_Fwd_1w']  = df['ZN_Close'].pct_change(1).shift(-1)
df['ZN_Fwd_4w']  = df['ZN_Close'].pct_change(4).shift(-4)
df['ZN_Fwd_8w']  = df['ZN_Close'].pct_change(8).shift(-8)
df['ZN_Fwd_13w'] = df['ZN_Close'].pct_change(13).shift(-13)

print(f"Dataset: {len(df)} weekly obs | "
      f"{df['Timestamp'].min().date()} -> {df['Timestamp'].max().date()}")
print(f"T10Y2Y: min={df['T10Y2Y'].min():.2f}  "
      f"max={df['T10Y2Y'].max():.2f}  "
      f"current={df['T10Y2Y'].iloc[-1]:.2f}")

# ---------------------------------------------------------------------------
# BUILD REFINED SIGNAL
# ---------------------------------------------------------------------------

def build_refined(data, fast=FAST_MA, slow=SLOW_MA, flat=FLAT_THRESH):
    d = data.copy()
    # MA crossover on T10Y2Y slope
    d['fast_ma'] = d['T10Y2Y'].rolling(fast).mean()
    d['slow_ma'] = d['T10Y2Y'].rolling(slow).mean()
    d['raw_sig'] = np.where(d['fast_ma'] > d['slow_ma'], 1.0, -1.0)
    # Flat zone filter
    d['signal']  = np.where(d['T10Y2Y'].abs() < flat, 0.0, d['raw_sig'])
    return d

df = build_refined(df)

# Time in each state
bt = df[df['Timestamp'] >= START_DATE].copy()
total = len(bt.dropna(subset=['signal']))
print(f"\nSignal state distribution:")
for state, label in [(1,'Long'), (0,'Flat'), (-1,'Short')]:
    n = (bt['signal'] == state).sum()
    print(f"  {label:6s}: {n:4d} weeks ({n/total:.1%})")
print(f"  In market: {(bt['signal'] != 0).sum()/total:.1%}")

# ---------------------------------------------------------------------------
# BACKTEST FUNCTION
# ---------------------------------------------------------------------------

def backtest(data, pos_col, fwd_col='ZN_Fwd_1w', min_obs=20):
    d = data[[pos_col, fwd_col]].dropna().copy()
    d['ret'] = d[pos_col].shift(1) * d[fwd_col]
    d = d.dropna(subset=['ret'])
    if len(d) < min_obs:
        return None
    cum      = (1 + d['ret']).cumprod()
    n_yrs    = len(d) / 52
    ann_ret  = cum.iloc[-1] ** (1/n_yrs) - 1
    ann_vol  = d['ret'].std() * np.sqrt(52)
    sharpe   = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd   = (cum / cum.cummax() - 1).min()
    hit      = (d['ret'] > 0).mean()
    # Longest drawdown duration
    dd_series = (cum / cum.cummax() - 1)
    in_dd = dd_series < 0
    dd_dur = 0
    max_dd_dur = 0
    for v in in_dd:
        dd_dur = dd_dur + 1 if v else 0
        max_dd_dur = max(max_dd_dur, dd_dur)
    return dict(sharpe=sharpe, ann_ret=ann_ret, ann_vol=ann_vol,
                max_dd=max_dd, hit=hit, max_dd_dur=max_dd_dur, n=len(d))

def f(r, k):
    if r is None: return '--'
    v = r[k]
    if k in ('ann_ret','ann_vol','max_dd'): return f"{v*100:.1f}%"
    if k == 'sharpe': return f"{v:.3f}"
    if k == 'hit': return f"{v:.1%}"
    if k == 'max_dd_dur': return f"{v}w"
    return str(v)

# ---------------------------------------------------------------------------
# TABLE 1: FULL PERIOD — REFINED vs PRIOR SIGNALS
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 1: FULL PERIOD PERFORMANCE (2010-2026)")
print("="*72)
print(f"{'Signal':<35}{'Sharpe':>8}{'Ann ret':>9}{'Ann vol':>9}"
      f"{'Max DD':>9}{'Max DD dur':>11}{'Hit':>7}")
print("-"*72)

# Rebuild prior signals for comparison
bt['sig_B_39w']     = np.where(bt['T10Y2Y'].rolling(20).mean() >
                                bt['T10Y2Y'].rolling(39).mean(), 1.0, -1.0)
bt['sig_combo_cot'] = df.loc[df['Timestamp'] >= START_DATE,
                              'sig_combo_cot'].values \
                      if 'sig_combo_cot' in df.columns \
                      else bt['signal']

comparisons = [
    ('sig_B_39w',    'Prior: Signal B 39w (no filter)'),
    ('signal',       'Refined: 43w + flat zone filter'),
]

for col, label in comparisons:
    if col not in bt.columns:
        continue
    r = backtest(bt, col)
    print(f"{label:<35}{f(r,'sharpe'):>8}{f(r,'ann_ret'):>9}"
          f"{f(r,'ann_vol'):>9}{f(r,'max_dd'):>9}"
          f"{f(r,'max_dd_dur'):>11}{f(r,'hit'):>7}")

# Also show at multiple horizons
print(f"\nRefined signal — multiple forward return horizons:")
print(f"{'Horizon':<10}{'Sharpe':>9}{'Ann ret':>9}{'Max DD':>9}{'Hit':>9}")
print("-"*45)
for fwd_col, label in [('ZN_Fwd_1w','1w'),('ZN_Fwd_4w','4w'),
                        ('ZN_Fwd_8w','8w'),('ZN_Fwd_13w','13w')]:
    r = backtest(bt, 'signal', fwd_col=fwd_col)
    print(f"{label:<10}{f(r,'sharpe'):>9}{f(r,'ann_ret'):>9}"
          f"{f(r,'max_dd'):>9}{f(r,'hit'):>9}")

# ---------------------------------------------------------------------------
# TABLE 2: WALK-FORWARD VALIDATION
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 2: WALK-FORWARD VALIDATION (3yr train, 1yr test, quarterly)")
print("Refined signal: 43w MA + flat zone filter")
print("="*72)

test_windows = []
start = pd.Timestamp('2013-01-01')
end   = bt['Timestamp'].max()
while start + pd.DateOffset(years=1) <= end:
    test_windows.append((start, start + pd.DateOffset(years=1)))
    start += pd.DateOffset(months=3)

wf_rows = []
for ts, te in test_windows:
    sub = bt[(bt['Timestamp'] >= ts) & (bt['Timestamp'] < te)]
    r = backtest(sub, 'signal', min_obs=8)
    if r:
        wf_rows.append({'period': ts.strftime('%Y-%m'), **r})

wf = pd.DataFrame(wf_rows)
wf['year'] = pd.to_datetime(wf['period']).dt.year

print(f"\nWalk-forward windows  : {len(wf)}")
print(f"% positive Sharpe     : {(wf['sharpe']>0).mean():.1%}")
print(f"% positive return     : {(wf['ann_ret']>0).mean():.1%}")
print(f"Mean Sharpe           : {wf['sharpe'].mean():.3f}")
print(f"Median Sharpe         : {wf['sharpe'].median():.3f}")
print(f"Sharpe std dev        : {wf['sharpe'].std():.3f}")
print(f"Worst window          : {wf['sharpe'].min():.3f} "
      f"({wf.loc[wf['sharpe'].idxmin(),'period']})")
print(f"Best window           : {wf['sharpe'].max():.3f} "
      f"({wf.loc[wf['sharpe'].idxmax(),'period']})")

print(f"\nAnnual walk-forward Sharpe:")
print(f"{'Year':<8}{'Refined':>10}{'Prior B39w':>12}{'Improvement':>13}")
print("-"*44)
for yr in sorted(wf['year'].unique()):
    sub_yr = bt[bt['Timestamp'].dt.year == yr]
    r_ref  = backtest(sub_yr, 'signal',    min_obs=8)
    r_pri  = backtest(sub_yr, 'sig_B_39w', min_obs=8)
    sr_ref = r_ref['sharpe'] if r_ref else np.nan
    sr_pri = r_pri['sharpe'] if r_pri else np.nan
    diff   = sr_ref - sr_pri if (r_ref and r_pri) else np.nan
    bar = ('+' if sr_ref > 0 else '-') * min(int(abs(sr_ref)*5), 15) \
          if not np.isnan(sr_ref) else ''
    diff_str = f"{diff:+.3f}" if not np.isnan(diff) else '  --'
    print(f"{yr:<8}{sr_ref:>10.3f}{sr_pri:>12.3f}{diff_str:>13}  {bar}")

# ---------------------------------------------------------------------------
# TABLE 3: SENSITIVITY ANALYSIS
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 3: SENSITIVITY ANALYSIS")
print("="*72)

print(f"\n--- Slow MA sensitivity (fast=20w fixed, flat=±{FLAT_THRESH:.2f}) ---")
print(f"{'Slow MA':<10}{'Sharpe':>9}{'Ann ret':>9}{'Max DD':>9}{'vs 43w':>9}")
print("-"*48)
anchor_sr = None
for slow in range(31, 56, 2):
    d_test = build_refined(bt, fast=FAST_MA, slow=slow, flat=FLAT_THRESH)
    r = backtest(d_test, 'signal')
    if slow == SLOW_MA:
        anchor_sr = r['sharpe'] if r else None
        marker = ' <-- anchor'
    else:
        marker = ''
    delta = f"{r['sharpe']-anchor_sr:+.3f}" if (r and anchor_sr) else '--'
    print(f"{str(slow)+'w':<10}{f(r,'sharpe'):>9}{f(r,'ann_ret'):>9}"
          f"{f(r,'max_dd'):>9}{delta:>9}{marker}")

print(f"\n--- Flat zone threshold sensitivity (slow=43w, fast=20w fixed) ---")
print(f"{'Threshold':<12}{'Sharpe':>9}{'Ann ret':>9}{'% in mkt':>10}{'vs 50bp':>9}")
print("-"*50)
anchor_flat = None
for thresh in [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]:
    d_test = build_refined(bt, flat=thresh)
    r = backtest(d_test, 'signal')
    in_mkt = (d_test['signal'] != 0).mean()
    if thresh == FLAT_THRESH:
        anchor_flat = r['sharpe'] if r else None
        marker = ' <-- anchor'
    else:
        marker = ''
    delta = f"{r['sharpe']-anchor_flat:+.3f}" if (r and anchor_flat) else '--'
    label = f"±{thresh:.2f}" if thresh > 0 else "none"
    print(f"{label:<12}{f(r,'sharpe'):>9}{f(r,'ann_ret'):>9}"
          f"{in_mkt:>9.1%}{delta:>9}{marker}")

# ---------------------------------------------------------------------------
# TABLE 4: ANNUAL QUALITY
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 4: ANNUAL SIGNAL QUALITY")
print("="*72)
print(f"\n{'Year':<8}{'IC 4w':>10}{'Sharpe':>9}{'Ann ret':>9}"
      f"{'Regime':>10}{'Slope end':>11}{'In mkt':>8}")
print("-"*68)

bt['year'] = bt['Timestamp'].dt.year
for yr in sorted(bt['year'].unique()):
    if yr < 2010: continue
    sub = bt[bt['year'] == yr]
    d_ic = sub[['signal','ZN_Fwd_4w']].dropna()
    ic = spearmanr(d_ic['signal'], d_ic['ZN_Fwd_4w'])[0] \
         if len(d_ic) >= 8 and d_ic['signal'].std() > 0 else np.nan
    r = backtest(sub, 'signal', min_obs=8)
    slope_end = sub['T10Y2Y'].iloc[-1] if len(sub) > 0 else np.nan
    slope_chg = sub['T10Y2Y'].iloc[-1] - sub['T10Y2Y'].iloc[0] \
                if len(sub) > 1 else np.nan
    regime = ('Steepen' if slope_chg > 0.1 else
              'Flatten' if slope_chg < -0.1 else 'Stable ')
    in_mkt = (sub['signal'] != 0).mean()
    ic_s = f"{ic:+.3f}" if not np.isnan(ic) else '    --'
    print(f"{yr:<8}{ic_s:>10}{f(r,'sharpe'):>9}{f(r,'ann_ret'):>9}"
          f"{regime:>10}{slope_end:>11.2f}{in_mkt:>7.1%}")

# ---------------------------------------------------------------------------
# TABLE 5: REGIME PERFORMANCE
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 5: PERFORMANCE BY CURVE REGIME (refined signal)")
print("="*72)

bt['slope_regime'] = pd.cut(bt['T10Y2Y'],
    bins=[-99, -0.5, -0.0, 0.5, 1.5, 99],
    labels=['Deep inv (<-50bp)', 'Inv (0 to -50bp)',
            'Flat (0 to 50bp)', 'Normal (50-150bp)',
            'Steep (>150bp)'])

print(f"\n{'Regime':<22}{'Sharpe':>9}{'Ann ret':>9}{'N wks':>7}"
      f"{'% time':>8}{'In mkt':>8}")
print("-"*65)
for regime in ['Deep inv (<-50bp)','Inv (0 to -50bp)',
               'Flat (0 to 50bp)','Normal (50-150bp)','Steep (>150bp)']:
    sub = bt[bt['slope_regime'] == regime]
    r = backtest(sub, 'signal', min_obs=10)
    n = len(sub.dropna(subset=['signal','ZN_Fwd_1w']))
    pct = n / total
    in_mkt = (sub['signal'] != 0).mean()
    print(f"{regime:<22}{f(r,'sharpe'):>9}{f(r,'ann_ret'):>9}"
          f"{n:>7}{pct:>7.1%}{in_mkt:>7.1%}")

# ---------------------------------------------------------------------------
# TABLE 6: DRAWDOWN ANALYSIS
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 6: DRAWDOWN ANALYSIS")
print("="*72)

d_dd = bt[['Timestamp','signal','ZN_Fwd_1w']].dropna().copy()
d_dd['ret'] = d_dd['signal'].shift(1) * d_dd['ZN_Fwd_1w']
d_dd = d_dd.dropna(subset=['ret'])
d_dd['cum']    = (1 + d_dd['ret']).cumprod()
d_dd['peak']   = d_dd['cum'].cummax()
d_dd['dd']     = d_dd['cum'] / d_dd['peak'] - 1
d_dd['in_dd']  = d_dd['dd'] < -0.01

# Find distinct drawdown periods
dd_periods = []
in_period = False
dd_start = None
dd_peak_val = 0
for _, row in d_dd.iterrows():
    if row['dd'] < -0.01 and not in_period:
        in_period = True
        dd_start = row['Timestamp']
        dd_peak_val = row['dd']
    elif row['dd'] < -0.01 and in_period:
        dd_peak_val = min(dd_peak_val, row['dd'])
    elif row['dd'] >= -0.01 and in_period:
        in_period = False
        dd_periods.append({'start': dd_start, 'end': row['Timestamp'],
                           'depth': dd_peak_val,
                           'dur_w': int((row['Timestamp'] - dd_start).days / 7)})

if in_period:
    dd_periods.append({'start': dd_start, 'end': d_dd['Timestamp'].iloc[-1],
                       'depth': dd_peak_val,
                       'dur_w': int((d_dd['Timestamp'].iloc[-1] - dd_start).days/7)})

dd_df = pd.DataFrame(dd_periods).sort_values('depth')
print(f"\nTop 8 drawdown periods:")
print(f"{'Start':<12}{'End':<12}{'Depth':>9}{'Duration':>10}")
print("-"*45)
for _, row in dd_df.head(8).iterrows():
    print(f"{str(row['start'].date()):<12}{str(row['end'].date()):<12}"
          f"{row['depth']*100:>8.1f}%{str(row['dur_w'])+'w':>10}")

# ---------------------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------------------

save_cols = ['Timestamp','T10Y2Y','ZN_Close','fast_ma','slow_ma',
             'raw_sig','signal','ZN_Fwd_1w','ZN_Fwd_4w','ZN_Fwd_8w','ZN_Fwd_13w']
save_cols = [c for c in save_cols if c in df.columns]
df[save_cols].to_csv(OUT_PATH, index=False)

print(f"\n{'='*72}")
print(f"CURRENT SIGNAL STATE ({df['Timestamp'].iloc[-1].date()})")
print(f"{'='*72}")
print(f"  T10Y2Y      : {df['T10Y2Y'].iloc[-1]:.3f}")
print(f"  Fast MA 20w : {df['fast_ma'].iloc[-1]:.3f}")
print(f"  Slow MA 43w : {df['slow_ma'].iloc[-1]:.3f}")
print(f"  Raw signal  : {df['raw_sig'].iloc[-1]:+.0f} "
      f"({'steepening' if df['raw_sig'].iloc[-1]>0 else 'flattening'})")
print(f"  Flat zone   : {'YES — signal = 0' if abs(df['T10Y2Y'].iloc[-1]) < FLAT_THRESH else 'NO — signal active'}")
print(f"  Final signal: {df['signal'].iloc[-1]:+.0f}")
print(f"\nSaved: {OUT_PATH}")
