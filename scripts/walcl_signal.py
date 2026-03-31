"""
walcl_signal.py

Tests WALCL (Fed balance sheet) trend momentum as a ZN signal.

Three constructions tested independently:
    1. Level MA crossover: fast/slow MA on WALCL level
       +1 when fast > slow (expanding), -1 when fast < slow (contracting)

    2. Flow MA crossover: fast/slow MA on WALCL WoW change
       +1 when avg flow positive (expanding), -1 when negative (contracting)

    3. Combined: equal weight of both, threshold at ±0.5

Flat zone: signal = 0 when fast MA is within ±X% of slow MA
           (analogous to ±25bp yield flat zone)
           Tested at 0%, 0.5%, 1%, 2%, 3% thresholds

Prior (documented before running):
    WALCL expansion (QE) -> Fed buying Treasuries -> ZN long
    WALCL contraction (QT) -> Fed selling/rolling off -> ZN short
    Flat balance sheet -> no directional flow -> flat signal
    Expected to cover gap period 2013-2019 via QE tapering / QT1 dynamics

Lookbacks tested: same range as yield signal (20-55w)
IC used to identify most consistent window.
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
FRED_PATH   = os.path.join(DATA_DIR, 'fred',   'FRED_combined_weekly.csv')
OHLC_PATH   = os.path.join(DATA_DIR, 'ohlc',   'ZN_US10YR_1d.csv')
REFINED_PATH= os.path.join(DATA_DIR, 'merged', 'ZN_refined_signal.csv')
OUT_PATH    = os.path.join(DATA_DIR, 'merged', 'ZN_walcl_signal.csv')

# ---------------------------------------------------------------------------
# LOCKED PARAMETERS FOR REFINED ZN SIGNAL (for comparison)
# ---------------------------------------------------------------------------
ZN_FAST     = 20
ZN_SLOW     = 43
ZN_FLAT     = 0.25

# WALCL flat zone threshold (% difference between fast and slow MA)
WALCL_FLAT_DEFAULT = 0.01   # 1% — starting anchor, tested in sensitivity

LOOKBACKS = [13, 17, 20, 26, 33, 39, 43, 52, 65]

# ---------------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------------

fred = pd.read_csv(FRED_PATH, parse_dates=['Timestamp'])
ohlc = pd.read_csv(OHLC_PATH, parse_dates=['Timestamp'])

ohlc_w = (ohlc[['Timestamp','ZN_Close']]
          .set_index('Timestamp').resample('W-TUE').last().reset_index())

# WALCL weekly — already in FRED combined
walcl = fred[['Timestamp','WALCL','WALCL_WoW']].copy()
walcl['WALCL_WoW'] = walcl['WALCL_WoW'].fillna(0)

df = pd.merge(walcl, ohlc_w, on='Timestamp', how='inner')
df = df.sort_values('Timestamp').reset_index(drop=True)
df['ZN_Fwd_1w'] = df['ZN_Close'].pct_change(1).shift(-1)
df['ZN_Fwd_4w'] = df['ZN_Close'].pct_change(4).shift(-4)

# Also load refined ZN signal for combination testing
refined = pd.read_csv(REFINED_PATH, parse_dates=['Timestamp'])
df = pd.merge(df, refined[['Timestamp','signal']].rename(
    columns={'signal':'zn_refined'}), on='Timestamp', how='left')

print(f"Dataset: {len(df)} weekly obs | "
      f"{df['Timestamp'].min().date()} -> {df['Timestamp'].max().date()}")
print(f"WALCL range: ${df['WALCL'].min()/1e6:.1f}T -> ${df['WALCL'].max()/1e6:.1f}T")
print(f"Current WALCL: ${df['WALCL'].iloc[-1]/1e6:.2f}T")

# ---------------------------------------------------------------------------
# BUILD WALCL SIGNALS
# ---------------------------------------------------------------------------

def build_walcl_signals(data, fast, slow, flat_pct=WALCL_FLAT_DEFAULT):
    d = data.copy()

    # 1. Level MA crossover
    d['walcl_fast'] = d['WALCL'].rolling(fast).mean()
    d['walcl_slow'] = d['WALCL'].rolling(slow).mean()
    d['raw_level']  = np.where(d['walcl_fast'] > d['walcl_slow'], 1.0, -1.0)

    # Flat zone: when fast is within flat_pct% of slow
    pct_diff = (d['walcl_fast'] - d['walcl_slow']).abs() / d['walcl_slow'].abs()
    d['sig_level'] = np.where(pct_diff < flat_pct, 0.0, d['raw_level'])

    # 2. Flow MA crossover (on WoW change)
    d['flow_fast'] = d['WALCL_WoW'].rolling(fast).mean()
    d['flow_slow'] = d['WALCL_WoW'].rolling(slow).mean()
    d['raw_flow']  = np.where(d['flow_fast'] > d['flow_slow'], 1.0, -1.0)

    # Flat zone for flow: when avg flow near zero (within 1% of WALCL)
    flow_mag = d['flow_fast'].abs() / d['WALCL'].abs()
    d['sig_flow'] = np.where(flow_mag < flat_pct, 0.0, d['raw_flow'])

    # 3. Combined
    d['sig_combo_raw'] = (d['sig_level'] + d['sig_flow']) / 2.0
    d['sig_combo'] = np.where(d['sig_combo_raw'] >  0.5,  1.0,
                     np.where(d['sig_combo_raw'] < -0.5, -1.0, 0.0))
    return d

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
    in_mkt  = (d[pos_col] != 0).mean()
    return dict(sharpe=sharpe, ann_ret=ann_ret, ann_vol=ann_vol,
                max_dd=max_dd, in_mkt=in_mkt, n=len(d))

def f(r, k):
    if r is None: return '--'
    v = r[k]
    if k in ('ann_ret','ann_vol','max_dd'): return f"{v*100:.1f}%"
    if k == 'sharpe': return f"{v:.3f}"
    if k == 'in_mkt': return f"{v:.1%}"
    return str(v)

bt = df[df['Timestamp'] >= '2010-01-01'].copy()
gap = bt[(bt['Timestamp'] >= '2012-01-01') & (bt['Timestamp'] < '2022-07-01')]

# ---------------------------------------------------------------------------
# TABLE 1: IC BY LOOKBACK — FIND BEST WINDOW
# ---------------------------------------------------------------------------

print("\n" + "="*80)
print("TABLE 1: IC BY LOOKBACK — LEVEL, FLOW AND COMBINED")
print("(Spearman IC with 4w forward return — full period and gap period)")
print("="*80)
print(f"\n{'LB':<6}{'Lev IC':>9}{'Flow IC':>9}{'Comb IC':>9}"
      f"{'Lev IC gap':>12}{'Flow IC gap':>13}{'Comb IC gap':>13}")
print("-"*72)

ic_results = {}
for lb in LOOKBACKS:
    d = build_walcl_signals(bt, lb, lb*2)
    d_gap = build_walcl_signals(gap, lb, lb*2)

    def ic(data, col):
        d2 = data[[col,'ZN_Fwd_4w']].dropna()
        if len(d2) < 30 or d2[col].std() == 0: return np.nan
        return spearmanr(d2[col], d2['ZN_Fwd_4w'])[0]

    il = ic(d,'sig_level'); ifl = ic(d,'sig_flow'); ic_ = ic(d,'sig_combo')
    ilg= ic(d_gap,'sig_level'); iflg=ic(d_gap,'sig_flow'); icg=ic(d_gap,'sig_combo')
    ic_results[lb] = {'level':il,'flow':ifl,'combo':ic_,'level_gap':ilg,
                      'flow_gap':iflg,'combo_gap':icg}

    def fs(v): return f"{v:.3f}" if not np.isnan(v) else '  --'
    print(f"{str(lb)+'w':<6}{fs(il):>9}{fs(ifl):>9}{fs(ic_):>9}"
          f"{fs(ilg):>12}{fs(iflg):>13}{fs(icg):>13}")

# Best lookback by gap-period IC
best_lb_level = max(ic_results, key=lambda x: ic_results[x].get('level_gap', -99)
                    if not np.isnan(ic_results[x].get('level_gap',-99)) else -99)
best_lb_flow  = max(ic_results, key=lambda x: ic_results[x].get('flow_gap', -99)
                    if not np.isnan(ic_results[x].get('flow_gap',-99)) else -99)
print(f"\nBest lookback by gap-period IC: level={best_lb_level}w, flow={best_lb_flow}w")

# ---------------------------------------------------------------------------
# TABLE 2: FLAT ZONE SENSITIVITY — LEVEL SIGNAL (best lookback)
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print(f"TABLE 2: FLAT ZONE SENSITIVITY — LEVEL SIGNAL ({best_lb_level}w lookback)")
print("="*72)
print(f"\n{'Flat %':<10}{'SR full':>9}{'SR gap':>9}{'Ann ret':>9}{'In mkt':>9}")
print("-"*48)

for flat in [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]:
    d = build_walcl_signals(bt,  best_lb_level, best_lb_level*2, flat_pct=flat)
    dg= build_walcl_signals(gap, best_lb_level, best_lb_level*2, flat_pct=flat)
    r  = backtest(d,  'sig_level')
    rg = backtest(dg, 'sig_level')
    label = f"{flat*100:.1f}%"
    marker = ' <-- default' if flat == WALCL_FLAT_DEFAULT else ''
    print(f"{label:<10}{f(r,'sharpe'):>9}{f(rg,'sharpe'):>9}"
          f"{f(r,'ann_ret'):>9}{f(r,'in_mkt'):>9}{marker}")

# ---------------------------------------------------------------------------
# TABLE 3: FULL PERIOD PERFORMANCE — ALL THREE CONSTRUCTIONS
# ---------------------------------------------------------------------------

# Use best lookbacks
LEVEL_LB = best_lb_level
FLOW_LB  = best_lb_flow

df_sigs = build_walcl_signals(bt, LEVEL_LB, LEVEL_LB*2)

print("\n" + "="*72)
print(f"TABLE 3: FULL PERIOD PERFORMANCE (level={LEVEL_LB}w, flow={FLOW_LB}w)")
print("="*72)
print(f"\n{'Signal':<28}{'SR full':>9}{'SR gap':>10}{'Ann ret':>9}"
      f"{'Max DD':>9}{'In mkt':>9}")
print("-"*72)

df_gap_sigs = build_walcl_signals(gap, LEVEL_LB, LEVEL_LB*2)
df_flow     = build_walcl_signals(bt,  FLOW_LB, FLOW_LB*2)
df_gap_flow = build_walcl_signals(gap, FLOW_LB, FLOW_LB*2)
df_comb     = build_walcl_signals(bt,  LEVEL_LB, LEVEL_LB*2)

for sig_col, label, d_full, d_gap_v in [
    ('sig_level', f'WALCL level {LEVEL_LB}w',   df_sigs,     df_gap_sigs),
    ('sig_flow',  f'WALCL flow {FLOW_LB}w',      df_flow,     df_gap_flow),
    ('sig_combo', f'WALCL combined',              df_comb,     df_gap_sigs),
    ('zn_refined','ZN refined (baseline)',         bt,          gap),
]:
    r  = backtest(d_full, sig_col)
    rg = backtest(d_gap_v, sig_col)
    print(f"{label:<28}{f(r,'sharpe'):>9}{f(rg,'sharpe'):>10}"
          f"{f(r,'ann_ret'):>9}{f(r,'max_dd'):>9}{f(r,'in_mkt'):>9}")

# ---------------------------------------------------------------------------
# TABLE 4: ANNUAL BREAKDOWN — WALCL vs ZN REFINED
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 4: ANNUAL BREAKDOWN — WALCL LEVEL vs ZN REFINED vs COMBINED")
print("="*72)

# Build combination: equal weight WALCL level + ZN refined
df_sigs = df_sigs.copy()
df_sigs['sig_walcl_zn'] = (df_sigs['sig_level'] + df_sigs['zn_refined'].fillna(0)) / 2
df_sigs['sig_walcl_zn_thresh'] = np.where(
    df_sigs['sig_walcl_zn'] >  0.4,  1.0,
    np.where(df_sigs['sig_walcl_zn'] < -0.4, -1.0, 0.0))

print(f"\n{'Year':<8}{'WALCL lev':>11}{'ZN refined':>12}{'Combined':>10}"
      f"{'Gap yr?':>10}")
print("-"*52)

df_sigs['year'] = df_sigs['Timestamp'].dt.year
for yr in sorted(df_sigs['year'].unique()):
    if yr < 2010: continue
    sub = df_sigs[df_sigs['year'] == yr]
    r_w  = backtest(sub, 'sig_level',         min_obs=8)
    r_zn = backtest(sub, 'zn_refined',        min_obs=8)
    r_cb = backtest(sub, 'sig_walcl_zn_thresh', min_obs=8)
    gap_marker = '*** GAP' if 2012 <= yr < 2022 else ''
    print(f"{yr:<8}{f(r_w,'sharpe'):>11}{f(r_zn,'sharpe'):>12}"
          f"{f(r_cb,'sharpe'):>10}{gap_marker:>10}")

# ---------------------------------------------------------------------------
# TABLE 5: COMBINATION SIGNAL — FULL VALIDATION
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 5: COMBINATION SIGNAL — WALCL LEVEL + ZN REFINED")
print("="*72)

COMBOS = [
    ('zn_refined',           'ZN refined alone'),
    ('sig_level',            f'WALCL level alone'),
    ('sig_walcl_zn_thresh',  'Equal combo (threshold)'),
]

print(f"\n{'Signal':<28}{'SR full':>9}{'SR gap':>10}{'Ann ret':>9}"
      f"{'Max DD':>9}{'In mkt':>9}")
print("-"*68)
for col, label in COMBOS:
    r  = backtest(df_sigs, col)
    rg = backtest(df_sigs[(df_sigs['Timestamp']>='2012-01-01') &
                           (df_sigs['Timestamp']<'2022-07-01')], col)
    print(f"{label:<28}{f(r,'sharpe'):>9}{f(rg,'sharpe'):>10}"
          f"{f(r,'ann_ret'):>9}{f(r,'max_dd'):>9}{f(r,'in_mkt'):>9}")

# ---------------------------------------------------------------------------
# TABLE 6: SIGNAL CORRELATION
# ---------------------------------------------------------------------------

print("\n" + "="*72)
print("TABLE 6: SIGNAL CORRELATION — INDEPENDENCE CHECK")
print("="*72)

corr = df_sigs[['sig_level','sig_flow','zn_refined']].corr()
print(f"\n{'':25}{'WALCL level':>13}{'WALCL flow':>12}{'ZN refined':>12}")
print("-"*64)
for row in ['sig_level','sig_flow','zn_refined']:
    label = {'sig_level':'WALCL level','sig_flow':'WALCL flow',
             'zn_refined':'ZN refined'}[row]
    print(f"{label:<25}"+"".join(f"{corr.loc[row,c]:>12.3f}"
          for c in ['sig_level','sig_flow','zn_refined']))

# ---------------------------------------------------------------------------
# CURRENT STATE
# ---------------------------------------------------------------------------

latest = df_sigs.iloc[-1]
print(f"\n{'='*72}")
print(f"CURRENT SIGNAL STATE ({df_sigs['Timestamp'].iloc[-1].date()})")
print(f"{'='*72}")
print(f"  WALCL level     : ${df['WALCL'].iloc[-1]/1e6:.2f}T")
print(f"  WALCL WoW trend : ${df['WALCL_WoW'].iloc[-1]/1e3:.1f}B")
print(f"  WALCL sig level : {latest['sig_level']:+.0f}")
print(f"  WALCL sig flow  : {latest['sig_flow']:+.0f}")
print(f"  ZN refined      : {latest['zn_refined']:+.0f}")
print(f"  Combined        : {latest['sig_walcl_zn_thresh']:+.0f}")

# ---------------------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------------------

save_cols = ['Timestamp','WALCL','WALCL_WoW','ZN_Close','ZN_Fwd_1w','ZN_Fwd_4w',
             'sig_level','sig_flow','sig_combo','zn_refined',
             'sig_walcl_zn_thresh']
save_cols = [c for c in save_cols if c in df_sigs.columns]
df_sigs[save_cols].to_csv(OUT_PATH, index=False)
print(f"\nSaved: {OUT_PATH}")
