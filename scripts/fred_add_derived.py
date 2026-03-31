"""
fred_add_derived.py
Adds derived columns to FRED_combined_weekly.csv and saves an updated version.

Derived series added:
    T2YFF   - 2yr Treasury yield minus Effective Fed Funds rate
              (proxy for the short-end carry / policy premium)
"""

import pandas as pd
import os


# Resolve paths relative to this script's location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)  # one level up from scripts/
FRED_DIR    = os.path.join(PROJECT_DIR, 'data', 'fred')
INPUT       = os.path.join(FRED_DIR, 'FRED_combined_weekly.csv')
OUTPUT      = os.path.join(FRED_DIR, 'FRED_combined_weekly.csv')
# --- Load ---
df = pd.read_csv(INPUT, parse_dates=['Timestamp'])
print(f'Loaded {INPUT}')
print(f'  Shape before : {df.shape}')

# --- Derive T2YFF: 2yr yield minus Fed Funds ---
# FEDFUNDS is monthly, forward-filled to weekly cadence after resample
# DGS2 is daily, last value of each week after resample
# Both are already weekly in this file, so we can subtract directly
df['T2YFF'] = df['DGS2'] - df['FEDFUNDS']

# --- Derive yield curve slopes ---
df['SLOPE_2s10s'] = df['DGS10'] - df['DGS2']   # already have T10Y2Y but this is explicit
df['SLOPE_3m10y'] = df['DGS10'] - df['DGS3MO']  # already have T10Y3M

# --- Derive QT/QE flow: week-on-week change in Fed total assets ---
df = df.sort_values('Timestamp').reset_index(drop=True)
df['WALCL_WoW']   = df['WALCL'].diff()    # weekly change in Fed balance sheet ($bn)
df['WTREGEN_WoW'] = df['WTREGEN'].diff()  # weekly change in TGA balance

# --- Derive bills outstanding change (supply pressure proxy) ---
df['HQMCB1YR_MoM'] = df['HQMCB1YR'].diff()  # monthly series, will be 0 most weeks

# --- Save ---
df.to_csv(OUTPUT, index=False)
print(f'  Shape after  : {df.shape}')
print(f'  New columns  : T2YFF, SLOPE_2s10s, SLOPE_3m10y, WALCL_WoW, WTREGEN_WoW, HQMCB1YR_MoM')
print(f'Saved to {OUTPUT}')

# --- Quick sanity check on T2YFF ---
sample = df[['Timestamp', 'DGS2', 'FEDFUNDS', 'T2YFF']].dropna().tail(10)
print(f'\nT2YFF sample (last 10 weeks):')
print(sample.to_string(index=False))

# --- Stats ---
t2yff = df['T2YFF'].dropna()
print(f'\nT2YFF stats:')
print(f'  Mean   : {t2yff.mean():.3f}')
print(f'  Median : {t2yff.median():.3f}')
print(f'  Min    : {t2yff.min():.3f}  ({df.loc[t2yff.idxmin(), "Timestamp"].date()})')
print(f'  Max    : {t2yff.max():.3f}  ({df.loc[t2yff.idxmax(), "Timestamp"].date()})')
print(f'  Current: {t2yff.iloc[-1]:.3f}')
