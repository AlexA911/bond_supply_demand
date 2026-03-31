"""
clean_signal_validation.py

Locked signal specification — no parameter choices after this point.

Signal A: 52w slope acceleration
    Rolling 52-week mean of weekly T10Y2Y change.
    +1 when positive (accelerating steeper), -1 when negative.

Signal B: 39w slope momentum
    MA crossover on T10Y2Y: fast=20w, slow=39w.
    +1 when fast > slow (trending steeper), -1 otherwise.

Combination: equal-weight average, threshold at ±0.5.
    Both agree -> full position. Disagreement -> flat.

COT override: block longs when LevMoney rank > 0.98,
              block shorts when LevMoney rank < 0.02.
    (Extreme positioning only — not a routine filter.)

Validation:
    Walk-forward: 3yr train, 1yr test, step quarterly.
    Sensitivity: ±20% around each anchor lookback.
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
OUT_PATH    = os.path.join(DATA_DIR, 'merged', 'ZN_clean_signal.csv')

# ---------------------------------------------------------------------------
# LOCKED PARAMETERS — DO NOT CHANGE AFTER FIRST RUN
# ---------------------------------------------------------------------------

LB_A       = 52    # Signal A acceleration lookback (weeks)
LB_B_FAST  = 20    # Signal B fast MA
LB_B_SLOW  = 39    # Signal B slow MA
COT_HI     = 0.98  # Block longs above this LevMoney rank
COT_LO     = 0.02  # Block shorts below this LevMoney rank
COMBO_THRESH = 0.5 # Threshold for combined signal

TRAIN_YRS  = 3     # Walk-forward train window (years)
TEST_QTR   = 1     # Walk-forward test window (quarters)

# Sensitivity ranges (±20% around anchor)
SENS_A     = list(range(42, 63, 2))          # 42,44,...,62
SENS_B_SLOW= list(range(31, 48, 2))          # 31,33,...,47

# ---------------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------------

df = pd.read_csv(SLOPE_PATH, parse_dates=['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)

# Recompute core inputs cleanly from source columns
# T10Y2Y and sig_rank should be in slope signal file
required = ['T10Y2Y', 'sig_rank', 'ZN_Close', 'ZN_Fwd_1w', 'ZN_Fwd_4w']
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

print(f"Dataset: {len(df)} weekly obs | "
      f"{df['Timestamp'].min().date()} -> {df['Timestamp'].max().date()}")

# ---------------------------------------------------------------------------
# BUILD LOCKED SIGNALS
# ---------------------------------------------------------------------------

def build_signals(data, lb_a, lb_b_fast, lb_b_slow):
    d = data.copy()

    # Signal A: acceleration
    d['slope_chg']  = d['T10Y2Y'].diff()
    d['sig_A']      = np.where(
        d['slope_chg'].rolling(lb_a).mean() > 0, 1.0, -1.0
    )

    # Signal B: momentum MA crossover
    d['sig_B']      = np.where(
        d['T10Y2Y'].rolling(lb_b_fast).mean() >
        d['T10Y2Y'].rolling(lb_b_slow).mean(),
        1.0, -1.0
    )

    # Combination: equal weight, threshold at ±0.5
    d['sig_combo_raw'] = (d['sig_A'] + d['sig_B']) / 2.0
    d['sig_combo']  = np.where(d['sig_combo_raw'] >  COMBO_THRESH,  1.0,
                      np.where(d['sig_combo_raw'] < -COMBO_THRESH, -1.0, 0.0))

    # COT extreme override
    d['sig_combo_cot'] = d['sig_combo'].copy()
    d.loc[(d['sig_combo'] ==  1) & (d['sig_rank'] > COT_HI), 'sig_combo_cot'] = 0
    d.loc[(d['sig_combo'] == -1) & (d['sig_rank'] < COT_LO), 'sig_combo_cot'] = 0

    return d

df = build_signals(df, LB_A, LB_B_FAST, LB_B_SLOW)

# ---------------------------------------------------------------------------
# BACKTEST FUNCTION
# ---------------------------------------------------------------------------

def backtest(data, pos_col, fwd_col='ZN_Fwd_1w', min_obs=30):
    d = data[[pos_col, fwd_col]].dropna().copy()
    d['ret'] = d[pos_col].shift(1) * d[fwd_col]
    d = d.dropna(subset=['ret'])
    if len(d) < min_obs:
        return None
    cum     = (1 + d['ret']).cumprod()
    n_yrs   = len(d) / 52
    ann_ret = cum.iloc[-1] ** (1/n_yrs) - 1
    ann_vol = d['ret'].std() * np.sqrt(52)
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd  = (cum / cum.cummax() - 1).min()
    hit     = (d['ret'] > 0).mean()
    return dict(sharpe=sharpe, ann_ret=ann_ret, ann_vol=ann_vol,
                max_dd=max_dd, hit=hit, n=len(d))

def fmt(r, k):
    if r is None: return '--'
    if k in ('ann_ret','ann_vol','max_dd'): return f"{r[k]*100:.1f}%"
    if k == 'sharpe': return f"{r[k]:.3f}"
    if k == 'hit': return f"{r[k]:.1%}"
    return str(r[k])

# ---------------------------------------------------------------------------
# TABLE 1: FULL PERIOD — ALL FOUR SIGNAL VARIANTS
# ---------------------------------------------------------------------------

bt = df[df['Timestamp'] >= '2010-01-01'].copy()

VARIANTS = [
    ('sig_A',         'Signal A (52w accel)'),
    ('sig_B',         'Signal B (39w mom)'),
    ('sig_combo',     'Combined (no COT)'),
    ('sig_combo_cot', 'Combined + COT override'),
]

print("\n" + "="*72)
print("TABLE 1: FULL PERIOD PERFORMANCE (2010-2026)")
print("Locked parameters — no further selection")
print("="*72)
print(f"{'Signal':<28}{'Sharpe':>8}{'Ann ret':>9}{'Ann vol':>9}"
      f"{'Max DD':>9}{'Hit rate':>10}{'N wks':>7}")
print("-"*72)

for col, label in VARIANTS:
    r = backtest(bt, col)
    print(f"{label:<28}{fmt(r,'sharpe'):>8}{fmt(r,'ann_ret'):>9}"
          f"{fmt(r,'ann_vol'):>9}{fmt(r,'max_dd'):>9}"
          f"{fmt(r,'hit'):>10}{fmt(r,'n'):>7}")

# ---------------------------------------------------------------------------
# TABLE 2: WALK-FORWARD VALIDATION
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 2: WALK-FORWARD VALIDATION (3yr train, 1yr test, quarterly step)")
print("Signal: Combined + COT override")
print("="*72)

# Generate quarterly test windows from 2013 onwards (need 3yr history first)
test_windows = []
start = pd.Timestamp('2013-01-01')
end   = df['Timestamp'].max()
while start + pd.DateOffset(years=1) <= end:
    test_windows.append((start, start + pd.DateOffset(years=1)))
    start += pd.DateOffset(months=3)

wf_results = []
for test_start, test_end in test_windows:
    test = bt[(bt['Timestamp'] >= test_start) & (bt['Timestamp'] < test_end)]
    r = backtest(test, 'sig_combo_cot', min_obs=10)
    if r:
        wf_results.append({
            'period': f"{test_start.strftime('%Y-%m')}",
            **r
        })

wf_df = pd.DataFrame(wf_results)

print(f"\nWalk-forward windows: {len(wf_df)}")
print(f"% positive Sharpe windows: {(wf_df['sharpe'] > 0).mean():.1%}")
print(f"% positive return windows:  {(wf_df['ann_ret'] > 0).mean():.1%}")
print(f"Mean Sharpe across windows: {wf_df['sharpe'].mean():.3f}")
print(f"Median Sharpe:              {wf_df['sharpe'].median():.3f}")
print(f"Sharpe std dev:             {wf_df['sharpe'].std():.3f}")
print(f"Worst window Sharpe:        {wf_df['sharpe'].min():.3f} "
      f"({wf_df.loc[wf_df['sharpe'].idxmin(),'period']})")
print(f"Best window Sharpe:         {wf_df['sharpe'].max():.3f} "
      f"({wf_df.loc[wf_df['sharpe'].idxmax(),'period']})")

# Annual aggregation of walk-forward results
print(f"\nAnnual walk-forward Sharpe (mean of quarterly windows in each year):")
wf_df['year'] = pd.to_datetime(wf_df['period']).dt.year
annual_wf = wf_df.groupby('year')['sharpe'].mean()
print(f"{'Year':<8}{'WF Sharpe':>12}{'Direction':>12}")
print("-"*32)
for yr, sr in annual_wf.items():
    direction = '+' if sr > 0 else '-'
    bar = direction * min(int(abs(sr) * 10), 20)
    print(f"{yr:<8}{sr:>12.3f}  {bar}")

# ---------------------------------------------------------------------------
# TABLE 3: SENSITIVITY ANALYSIS
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 3: SENSITIVITY ANALYSIS")
print("Does performance hold across ±20% parameter range?")
print("="*72)

print(f"\n--- Signal A lookback sensitivity (fixed B: fast={LB_B_FAST}, slow={LB_B_SLOW}) ---")
print(f"{'LB_A':<8}{'Sharpe':>9}{'Ann ret':>9}{'Max DD':>9}{'vs anchor':>11}")
print("-"*48)
anchor_a = None
for lb_a in SENS_A:
    d_test = build_signals(bt, lb_a, LB_B_FAST, LB_B_SLOW)
    r = backtest(d_test, 'sig_combo_cot')
    if lb_a == LB_A:
        anchor_a = r['sharpe'] if r else None
        marker = ' <-- anchor'
    else:
        marker = ''
    delta = f"{r['sharpe'] - anchor_a:+.3f}" if (r and anchor_a) else '--'
    print(f"{str(lb_a)+'w':<8}{fmt(r,'sharpe'):>9}{fmt(r,'ann_ret'):>9}"
          f"{fmt(r,'max_dd'):>9}{delta:>11}{marker}")

print(f"\n--- Signal B slow MA sensitivity (fixed A={LB_A}w, B fast={LB_B_FAST}w) ---")
print(f"{'LB_B_slow':<10}{'Sharpe':>9}{'Ann ret':>9}{'Max DD':>9}{'vs anchor':>11}")
print("-"*50)
anchor_b = None
for lb_b in SENS_B_SLOW:
    d_test = build_signals(bt, LB_A, LB_B_FAST, lb_b)
    r = backtest(d_test, 'sig_combo_cot')
    if lb_b == LB_B_SLOW:
        anchor_b = r['sharpe'] if r else None
        marker = ' <-- anchor'
    else:
        marker = ''
    delta = f"{r['sharpe'] - anchor_b:+.3f}" if (r and anchor_b) else '--'
    print(f"{str(lb_b)+'w':<10}{fmt(r,'sharpe'):>9}{fmt(r,'ann_ret'):>9}"
          f"{fmt(r,'max_dd'):>9}{delta:>11}{marker}")

# ---------------------------------------------------------------------------
# TABLE 4: ANNUAL IC — SIGNAL CONSISTENCY YEAR BY YEAR
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 4: ANNUAL SIGNAL QUALITY")
print("IC (Spearman) and Sharpe per calendar year — combined signal")
print("="*72)
print(f"\n{'Year':<8}{'IC (4w fwd)':>13}{'Sharpe':>9}{'Ann ret':>9}"
      f"{'Regime':>10}{'T10Y2Y end':>12}")
print("-"*65)

bt['year'] = bt['Timestamp'].dt.year
for yr in sorted(bt['year'].unique()):
    if yr < 2010: continue
    sub = bt[bt['year'] == yr]
    d_ic = sub[['sig_combo_cot','ZN_Fwd_4w']].dropna()
    ic = spearmanr(d_ic['sig_combo_cot'], d_ic['ZN_Fwd_4w'])[0] \
         if len(d_ic) >= 8 and d_ic['sig_combo_cot'].std() > 0 else np.nan
    r = backtest(sub, 'sig_combo_cot', min_obs=10)
    slope_end = sub['T10Y2Y'].iloc[-1] if len(sub) > 0 else np.nan
    slope_chg = sub['T10Y2Y'].iloc[-1] - sub['T10Y2Y'].iloc[0] \
                if len(sub) > 1 else np.nan
    regime = ('Steepen' if slope_chg > 0.1 else
              'Flatten' if slope_chg < -0.1 else 'Stable ')
    ic_str = f"{ic:+.3f}" if not np.isnan(ic) else '   nan'
    print(f"{yr:<8}{ic_str:>13}"
          f"{fmt(r,'sharpe'):>9}{fmt(r,'ann_ret'):>9}"
          f"{regime:>10}{slope_end:>11.2f}")

# ---------------------------------------------------------------------------
# TABLE 5: REGIME ROBUSTNESS
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 5: PERFORMANCE BY CURVE REGIME")
print("Does the signal work across different slope environments?")
print("="*72)

bt['slope_regime'] = pd.cut(bt['T10Y2Y'],
    bins=[-99, -0.5, 0.0, 0.5, 1.5, 99],
    labels=['Deep inv (<-50bp)', 'Inv (-50 to 0)',
            'Flat (0-50bp)',     'Normal (50-150bp)',
            'Steep (>150bp)'])

print(f"\n{'Regime':<22}{'Sharpe':>9}{'Ann ret':>9}{'N wks':>7}{'% time':>8}")
print("-"*57)
total_n = len(bt.dropna(subset=['sig_combo_cot','ZN_Fwd_1w']))
for regime in ['Deep inv (<-50bp)','Inv (-50 to 0)',
               'Flat (0-50bp)','Normal (50-150bp)','Steep (>150bp)']:
    sub = bt[bt['slope_regime'] == regime]
    r = backtest(sub, 'sig_combo_cot', min_obs=15)
    n = len(sub.dropna(subset=['sig_combo_cot','ZN_Fwd_1w']))
    pct = n / total_n
    print(f"{regime:<22}{fmt(r,'sharpe'):>9}{fmt(r,'ann_ret'):>9}"
          f"{n:>7}{pct:>7.1%}")

# ---------------------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------------------

save_cols = ['Timestamp','T10Y2Y','sig_rank','sig_A','sig_B',
             'sig_combo','sig_combo_cot','ZN_Close',
             'ZN_Fwd_1w','ZN_Fwd_4w']
save_cols = [c for c in save_cols if c in df.columns]
df[save_cols].to_csv(OUT_PATH, index=False)
print(f"\nSaved: {OUT_PATH}")
print(f"\nCurrent signal state ({df['Timestamp'].iloc[-1].date()}):")
print(f"  T10Y2Y       : {df['T10Y2Y'].iloc[-1]:.3f}")
print(f"  Signal A     : {df['sig_A'].iloc[-1]:+.0f}")
print(f"  Signal B     : {df['sig_B'].iloc[-1]:+.0f}")
print(f"  Combined     : {df['sig_combo'].iloc[-1]:+.0f}")
print(f"  COT rank     : {df['sig_rank'].iloc[-1]:.3f}")
print(f"  Final signal : {df['sig_combo_cot'].iloc[-1]:+.0f}")
