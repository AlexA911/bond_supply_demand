"""
cross_duration_correlation.py

Cross-duration COT correlation analysis across all Treasury futures instruments.
Merges COT + OHLC + FRED weekly data per instrument, then runs a consistent
correlation framework so results are directly comparable across the curve.

Instruments : ZT (2yr), ZF (5yr), ZN (10yr), TN (10yr ultra), ZB (30yr)
Output      : data/merged/cross_duration_correlations.csv
              Console summary tables
"""

import pandas as pd
import numpy as np
import os

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR    = os.path.join(PROJECT_DIR, 'data')
COT_DIR     = os.path.join(DATA_DIR, 'cot')
OHLC_DIR    = os.path.join(DATA_DIR, 'ohlc')
FRED_PATH   = os.path.join(DATA_DIR, 'fred', 'FRED_combined_weekly.csv')
OUT_DIR     = os.path.join(DATA_DIR, 'merged')
OUT_PATH    = os.path.join(OUT_DIR, 'cross_duration_correlations.csv')
os.makedirs(OUT_DIR, exist_ok=True)

# Each instrument: (cot_file, ohlc_file, yield_col)
INSTRUMENTS = {
    'ZT': ('ZT_COT_TFF.csv', 'ZT_US2YR_1d.csv',  'US2YR_Close',  'DGS2'),
    'ZF': ('ZF_COT_TFF.csv', 'ZF_US5YR_1d.csv',  'US5YR_Close',  'DGS5'),
    'ZN': ('ZN_COT_TFF.csv', 'ZN_US10YR_1d.csv', 'US10YR_Close', 'DGS10'),
    'TN': ('TN_COT_TFF.csv', 'TN_US10YR_1d.csv', 'US10YR_Close', 'DGS10'),
    'ZB': ('ZB_COT_TFF.csv', 'ZB_US30YR_1d.csv', 'US30YR_Close', 'DGS30'),
}

# FRED columns to merge in (all weekly after resample)
FRED_COLS = [
    'Timestamp', 'DGS2', 'DGS5', 'DGS10', 'DGS30',
    'FEDFUNDS', 'T2YFF', 'T10Y2Y', 'T10Y3M', 'SLOPE_2s10s',
    'SOFR', 'WSHOTSL', 'WALCL', 'WALCL_WoW',
    'WTREGEN', 'WTREGEN_WoW', 'WRESBAL', 'RRPONTSYD',
    'HQMCB1YR', 'MTSO133FMS', 'MTSDS133FMS',
]

# Macro variables to correlate against
MACRO_VARS = [
    ('DGS2',        'US2YR yield'),
    ('DGS5',        'US5YR yield'),
    ('DGS10',       'US10YR yield'),
    ('DGS30',       'US30YR yield'),
    ('FEDFUNDS',    'Fed Funds'),
    ('SOFR',        'SOFR'),
    ('T2YFF',       '2yr minus FF (carry)'),
    ('T10Y2Y',      '2s10s slope'),
    ('T10Y3M',      '3m10y slope'),
    ('WALCL',       'Fed total assets'),
    ('WALCL_WoW',   'Fed assets WoW chg'),
    ('WTREGEN',     'TGA balance'),
    ('WTREGEN_WoW', 'TGA WoW chg'),
    ('WRESBAL',     'Reserve balances'),
    ('RRPONTSYD',   'Overnight RRP'),
    ('HQMCB1YR',    'Bills outstanding'),
    ('MTSO133FMS',  'Total mktable debt'),
]

ERAS = [
    ('2006-2010', '2006-01-01', '2011-01-01'),
    ('2011-2015', '2011-01-01', '2016-01-01'),
    ('2016-2019', '2016-01-01', '2020-01-01'),
    ('2020-2022', '2020-01-01', '2023-01-01'),
    ('2023-2026', '2023-01-01', '2027-01-01'),
]

# ---------------------------------------------------------------------------
# LOAD FRED
# ---------------------------------------------------------------------------

fred = pd.read_csv(FRED_PATH, parse_dates=['Timestamp'])
fred_sub = fred[[c for c in FRED_COLS if c in fred.columns]].copy()

# Forward-fill monthly series to weekly
for col in ['FEDFUNDS', 'HQMCB1YR', 'MTSO133FMS', 'MTSDS133FMS']:
    if col in fred_sub.columns:
        fred_sub[col] = fred_sub[col].ffill()

print(f"FRED loaded: {len(fred_sub)} weekly obs, "
      f"{fred_sub['Timestamp'].min().date()} -> {fred_sub['Timestamp'].max().date()}")

# ---------------------------------------------------------------------------
# BUILD PER-INSTRUMENT WEEKLY DATASET
# ---------------------------------------------------------------------------

def build_instrument(inst, cot_file, ohlc_file, yield_col_ohlc, yield_col_fred):
    cot  = pd.read_csv(os.path.join(COT_DIR,  cot_file),  parse_dates=['Timestamp'])
    ohlc = pd.read_csv(os.path.join(OHLC_DIR, ohlc_file), parse_dates=['Timestamp'])

    # Resample OHLC to weekly (Tuesday) - take last value of week
    ohlc_w = (ohlc.set_index('Timestamp')
                   .resample('W-TUE').last()
                   .reset_index())

    # Merge COT + OHLC weekly
    merged = pd.merge(cot, ohlc_w[['Timestamp', yield_col_ohlc]], 
                      on='Timestamp', how='inner')

    # Merge FRED
    merged = pd.merge(merged, fred_sub, on='Timestamp', how='inner')

    # Forward-fill FEDFUNDS post-merge (monthly -> weekly)
    merged['FEDFUNDS'] = merged['FEDFUNDS'].ffill()
    if 'DGS2' in merged.columns and 'FEDFUNDS' in merged.columns:
        merged['T2YFF'] = merged['DGS2'] - merged['FEDFUNDS']

    # Derived COT columns
    merged = merged.sort_values('Timestamp').reset_index(drop=True)
    lev  = f'{inst}_COT_LevMoney_Net'
    am   = f'{inst}_COT_AssetMgr_Net'
    deal = f'{inst}_COT_Dealer_Net'
    oi   = f'{inst}_COT_OpenInterest'

    merged[f'{inst}_LevMoney_WoW']  = merged[lev].diff()
    merged[f'{inst}_AssetMgr_WoW']  = merged[am].diff()
    merged[f'{inst}_Dealer_WoW']    = merged[deal].diff()
    merged[f'{inst}_LevMoney_PctOI'] = merged[lev] / merged[oi]

    # 2yr rolling z-score
    roll = merged[lev].rolling(104)
    merged[f'{inst}_LevMoney_Z_2yr'] = (merged[lev] - roll.mean()) / roll.std()

    print(f"  {inst}: {len(merged)} weekly obs | "
          f"{merged['Timestamp'].min().date()} -> {merged['Timestamp'].max().date()}")
    return merged

print("\nBuilding per-instrument datasets...")
datasets = {}
for inst, (cot_f, ohlc_f, yld_ohlc, yld_fred) in INSTRUMENTS.items():
    datasets[inst] = build_instrument(inst, cot_f, ohlc_f, yld_ohlc, yld_fred)

# ---------------------------------------------------------------------------
# CORRELATION ANALYSIS
# ---------------------------------------------------------------------------

def run_correlations(inst, df):
    lev = f'{inst}_COT_LevMoney_Net'
    am  = f'{inst}_COT_AssetMgr_Net'
    oi  = f'{inst}_COT_OpenInterest'
    results = {}

    # --- Macro correlations ---
    for col, label in MACRO_VARS:
        if col in df.columns:
            corr = df[lev].corr(df[col])
            results[f'macro_{col}'] = round(corr, 3)

    # --- Internal COT relationships ---
    results['internal_AssetMgr']   = round(df[lev].corr(df[am]), 3)
    results['internal_OI']         = round(df[lev].corr(df[oi]), 3)

    # --- Partial correlation: yield controlling for OI ---
    d = df[[lev, oi, 'DGS10']].dropna()
    if len(d) > 50:
        from numpy.linalg import lstsq
        X = np.column_stack([d[oi], np.ones(len(d))])
        coefs, _, _, _ = lstsq(X, d[lev].values, rcond=None)
        resid = d[lev].values - X @ coefs
        results['partial_yield_vs_OI'] = round(
            pd.Series(resid).corr(d['DGS10'].reset_index(drop=True)), 3)

    # --- Era stability: yield vs LevMoney ---
    inst_yield = {
        'ZT': 'DGS2', 'ZF': 'DGS5', 'ZN': 'DGS10',
        'TN': 'DGS10', 'ZB': 'DGS30'
    }
    yld = inst_yield[inst]
    for era_label, era_start, era_end in ERAS:
        sub = df[(df['Timestamp'] >= era_start) & 
                 (df['Timestamp'] < era_end)].dropna(subset=[lev, yld])
        if len(sub) >= 20:
            results[f'era_{era_label}_yield'] = round(sub[lev].corr(sub[yld]), 3)
            results[f'era_{era_label}_n']     = len(sub)
        else:
            results[f'era_{era_label}_yield'] = None
            results[f'era_{era_label}_n']     = len(sub)

    # --- Lead-lag: own yield WoW change -> LevMoney WoW change ---
    wow_lev = f'{inst}_LevMoney_WoW'
    d2 = df[[wow_lev, yld]].copy()
    d2['yld_wow'] = d2[yld].diff()
    d2 = d2.dropna()
    for lag, lag_label in [(-1,'lev+1w'), (0,'same'), (1,'yld+1w'), (2,'yld+2w')]:
        corr = d2[wow_lev].corr(d2['yld_wow'].shift(lag))
        results[f'leadlag_{lag_label}'] = round(corr, 3)

    # --- Forward return predictability from LevMoney rank ---
    # Use percentile rank of LevMoney as signal
    df['_rank'] = df[lev].rank(pct=True)
    price_col = f'{inst}_Close'
    if price_col in df.columns:
        df['_fwd5']  = df[price_col].pct_change(5).shift(-5)
        df['_fwd20'] = df[price_col].pct_change(20).shift(-20)
        d3 = df[['_rank','_fwd5','_fwd20']].dropna()
        results['fwd_corr_5w']  = round(d3['_rank'].corr(d3['_fwd5']), 3)
        results['fwd_corr_20w'] = round(d3['_rank'].corr(d3['_fwd20']), 3)

        # Q1 vs Q5 mean fwd return spread (annualised)
        d3['q'] = pd.qcut(d3['_rank'], 5, labels=False)
        q1 = d3[d3['q']==0]['_fwd20'].mean()
        q5 = d3[d3['q']==4]['_fwd20'].mean()
        results['fwd20_Q5_minus_Q1_ann'] = round((q5 - q1) * 252/20, 4)

    return results

print("\nRunning correlation analysis...")
all_results = {}
for inst, df in datasets.items():
    all_results[inst] = run_correlations(inst, df)

# ---------------------------------------------------------------------------
# PRINT SUMMARY TABLES
# ---------------------------------------------------------------------------

insts = list(INSTRUMENTS.keys())

print("\n" + "="*70)
print("TABLE 1: MACRO CORRELATIONS WITH LEVMONEY NET")
print("="*70)
print(f"{'Variable':<22}" + "".join(f"{i:>10}" for i in insts))
print("-"*70)
for col, label in MACRO_VARS:
    key = f'macro_{col}'
    row = f"{label:<22}"
    for inst in insts:
        val = all_results[inst].get(key)
        row += f"{val:>10}" if val is not None else f"{'n/a':>10}"
    print(row)

print("\n" + "="*70)
print("TABLE 2: INTERNAL COT RELATIONSHIPS")
print("="*70)
print(f"{'Metric':<30}" + "".join(f"{i:>10}" for i in insts))
print("-"*70)
for key, label in [
    ('internal_AssetMgr',   'vs AssetMgr Net'),
    ('internal_OI',         'vs Open Interest'),
    ('partial_yield_vs_OI', 'Partial: yield ctrl OI'),
]:
    row = f"{label:<30}"
    for inst in insts:
        val = all_results[inst].get(key)
        row += f"{val:>10}" if val is not None else f"{'n/a':>10}"
    print(row)

print("\n" + "="*70)
print("TABLE 3: ERA STABILITY — OWN YIELD VS LEVMONEY")
print("="*70)
print(f"{'Era':<15}" + "".join(f"{i:>10}" for i in insts))
print("-"*70)
for era_label, _, _ in ERAS:
    key = f'era_{era_label}_yield'
    n_key = f'era_{era_label}_n'
    row = f"{era_label:<15}"
    for inst in insts:
        val = all_results[inst].get(key)
        n   = all_results[inst].get(n_key, 0)
        if val is not None and n >= 20:
            row += f"{val:>10}"
        else:
            row += f"{'--':>10}"
    print(row)

print("\n" + "="*70)
print("TABLE 4: LEAD-LAG — OWN YIELD WoW CHANGE vs LEVMONEY WoW CHANGE")
print("="*70)
print(f"{'Lag':<15}" + "".join(f"{i:>10}" for i in insts))
print("-"*70)
for lag_key, lag_label in [
    ('leadlag_lev+1w', 'Lev leads 1w'),
    ('leadlag_same',   'Same week'),
    ('leadlag_yld+1w', 'Yield leads 1w'),
    ('leadlag_yld+2w', 'Yield leads 2w'),
]:
    row = f"{lag_label:<15}"
    for inst in insts:
        val = all_results[inst].get(lag_key)
        row += f"{val:>10}" if val is not None else f"{'n/a':>10}"
    print(row)

print("\n" + "="*70)
print("TABLE 5: SIGNAL QUALITY — LEVMONEY RANK vs FORWARD RETURNS")
print("="*70)
print(f"{'Metric':<25}" + "".join(f"{i:>10}" for i in insts))
print("-"*70)
for key, label in [
    ('fwd_corr_5w',          'Rank-fwd corr 5w'),
    ('fwd_corr_20w',         'Rank-fwd corr 20w'),
    ('fwd20_Q5_minus_Q1_ann','Q5-Q1 spread ann'),
]:
    row = f"{label:<25}"
    for inst in insts:
        val = all_results[inst].get(key)
        row += f"{val:>10}" if val is not None else f"{'n/a':>10}"
    print(row)

# ---------------------------------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------------------------------

results_df = pd.DataFrame(all_results).T
results_df.index.name = 'Instrument'
results_df.to_csv(OUT_PATH)
print(f"\nResults saved to {OUT_PATH}")
