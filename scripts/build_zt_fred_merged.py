"""
build_zt_fred_merged.py
Merges ZT COT weekly data with FRED macro series into a single analysis file.

Output: data/merged/ZT_COT_FRED_weekly.csv
"""

import pandas as pd
import os

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
COT_PATH    = os.path.join(PROJECT_DIR, 'data', 'cot',    'ZT_COT_TFF.csv')
FRED_PATH   = os.path.join(PROJECT_DIR, 'data', 'fred',   'FRED_combined_weekly.csv')
OUT_DIR     = os.path.join(PROJECT_DIR, 'data', 'merged')
OUT_PATH    = os.path.join(OUT_DIR, 'ZT_COT_FRED_weekly.csv')
os.makedirs(OUT_DIR, exist_ok=True)

# --- Load ---
cot  = pd.read_csv(COT_PATH,  parse_dates=['Timestamp'])
fred = pd.read_csv(FRED_PATH, parse_dates=['Timestamp'])

# --- Add derived COT columns ---
cot = cot.sort_values('Timestamp').reset_index(drop=True)
cot['ZT_LevMoney_WoW']  = cot['ZT_COT_LevMoney_Net'].diff()
cot['ZT_AssetMgr_WoW']  = cot['ZT_COT_AssetMgr_Net'].diff()
cot['ZT_Dealer_WoW']    = cot['ZT_COT_Dealer_Net'].diff()
cot['ZT_OI_WoW']        = cot['ZT_COT_OpenInterest'].diff()

# Pct of OI (normalised positioning)
cot['ZT_LevMoney_PctOI'] = cot['ZT_COT_LevMoney_Net'] / cot['ZT_COT_OpenInterest']
cot['ZT_AssetMgr_PctOI'] = cot['ZT_COT_AssetMgr_Net'] / cot['ZT_COT_OpenInterest']
cot['ZT_Dealer_PctOI']   = cot['ZT_COT_Dealer_Net']   / cot['ZT_COT_OpenInterest']

# Rolling z-scores (2yr window = ~104 weeks)
for col, zname in [
    ('ZT_COT_LevMoney_Net', 'ZT_LevMoney_Z_2yr'),
    ('ZT_COT_AssetMgr_Net', 'ZT_AssetMgr_Z_2yr'),
    ('ZT_COT_Dealer_Net',   'ZT_Dealer_Z_2yr'),
]:
    roll = cot[col].rolling(104)
    cot[zname] = (cot[col] - roll.mean()) / roll.std()

# --- FRED: select columns to keep ---
FRED_KEEP = [
    'Timestamp',
    'DGS2',            # 2yr yield
    'FEDFUNDS',        # Fed Funds
    'T2YFF',           # 2yr minus FF (policy premium)
    'T10Y2Y',          # 2s10s spread
    'T10Y3M',          # 3m10y spread
    'SLOPE_2s10s',     # derived slope
    'SOFR',            # SOFR
    'WSHOTSL',         # Fed SOMA Treasury holdings
    'WALCL',           # Fed total assets
    'WALCL_WoW',       # QT/QE flow
    'WTREGEN',         # TGA balance
    'WTREGEN_WoW',     # TGA weekly change
    'WRESBAL',         # Reserve balances
    'RRPONTSYD',       # Overnight RRP
    'HQMCB1YR',        # Bills outstanding < 1yr
    'MTSO133FMS',      # Total marketable securities
    'MTSDS133FMS',     # Federal surplus/deficit
    'HQMCB1YR_MoM',   # Bills supply change
]
fred_sub = fred[[c for c in FRED_KEEP if c in fred.columns]].copy()

# --- Align timestamps ---
# COT is Tuesday. FRED combined is also W-TUE. Merge on exact date.
merged = pd.merge(cot, fred_sub, on='Timestamp', how='inner')
merged = merged.sort_values('Timestamp').reset_index(drop=True)

# Forward-fill monthly/quarterly FRED series (they'll have NaN most weeks)
ffill_cols = ['FEDFUNDS', 'HQMCB1YR', 'MTSO133FMS', 'MTSDS133FMS', 'HQMCB1YR_MoM']
for col in ffill_cols:
    if col in merged.columns:
        merged[col] = merged[col].ffill()

# Re-derive T2YFF after ffill (FEDFUNDS now populated every week)
if 'DGS2' in merged.columns and 'FEDFUNDS' in merged.columns:
    merged['T2YFF'] = merged['DGS2'] - merged['FEDFUNDS']

# --- Save ---
merged.to_csv(OUT_PATH, index=False)

print(f'ZT COT rows  : {len(cot)}')
print(f'FRED rows    : {len(fred_sub)}')
print(f'Merged rows  : {len(merged)}')
print(f'Merged cols  : {len(merged.columns)}')
print(f'Date range   : {merged["Timestamp"].iloc[0].date()} -> {merged["Timestamp"].iloc[-1].date()}')
print(f'Saved to     : {OUT_PATH}')
print(f'\nColumns:\n{list(merged.columns)}')

# --- Quick correlation summary ---
print('\n=== Correlations with ZT_COT_LevMoney_Net ===')
target = 'ZT_COT_LevMoney_Net'
candidates = [
    'DGS2', 'T2YFF', 'T10Y2Y', 'T10Y3M',
    'WALCL', 'WALCL_WoW', 'WTREGEN', 'WTREGEN_WoW',
    'WRESBAL', 'RRPONTSYD', 'HQMCB1YR', 'MTSO133FMS',
    'SOFR', 'FEDFUNDS',
]
for col in candidates:
    if col in merged.columns:
        corr = merged[target].corr(merged[col].ffill())
        print(f'  {col:20s}: {corr:+.3f}')
