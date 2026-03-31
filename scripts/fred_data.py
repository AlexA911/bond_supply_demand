import requests
import pandas as pd
import os

API_KEY = '053ffa6945f51dfba32c60f25637a312'
BASE = 'https://api.stlouisfed.org/fred/series/observations'
OUTPUT_DIR = r'C:\Users\alex.alcock.CORP\source\bond_supply_demand\data\fred'
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_DATE = '2006-01-01'

# --- All series to fetch ---
SERIES = {

    # Yields
    'DGS2':     '2yr Treasury yield (daily)',
    'DGS5':     '5yr Treasury yield (daily)',
    'DGS10':    '10yr Treasury yield (daily)',
    'DGS30':    '30yr Treasury yield (daily)',
    'DGS1MO':   '1m Treasury yield (daily)',
    'DGS3MO':   '3m Treasury yield (daily)',
    'DGS6MO':   '6m Treasury yield (daily)',
    'DGS1':     '1yr Treasury yield (daily)',
    'T2YFF':    '2yr minus Fed Funds spread (daily)',
    'T10Y2Y':   '10yr minus 2yr spread (daily)',
    'T10Y3M':   '10yr minus 3m spread (daily)',
    'FEDFUNDS': 'Effective Fed Funds rate (monthly)',
    'SOFR':     'SOFR (daily)',

    # Fed balance sheet / QE / QT
    'WSHOTSL':  'Fed total SOMA Treasury holdings (weekly)',
    'WSHOMCB':  'Fed MBS holdings (weekly)',
    'WALCL':    'Fed total assets (weekly)',
    'WRESBAL':  'Reserve balances at Fed (weekly)',
    'WTREGEN':  'Treasury General Account balance (weekly)',
    'RRPONTSYD':'Overnight reverse repo (daily)',

    # Debt outstanding by maturity
    'HQMCB1YR': 'Treasury bills outstanding < 1yr (monthly)',
    'MTSO133FMS':'Marketable Treasury securities outstanding (monthly)',
    'TMBACBW027SBOG': 'Treasury & agency securities - commercial banks (weekly)',

    # Net borrowing / issuance estimates
    'MTSDS133FMS': 'Federal surplus/deficit (monthly)',
    'FYFSD':    'Federal surplus/deficit annual (annual)',
    'MVGFD027MNFRBDAL': 'Federal debt held by public (monthly)',
    'GFDEBTN':  'Total federal debt (quarterly)',
    'GFDEGDQ188S': 'Federal debt as % GDP (quarterly)',

    # Run this in fred_data.py or as a standalone fetch
    # Add to your SERIES dict and re-run fred_data.py:

    'VIXCLS':   'CBOE VIX index (daily)',
    'BAMLMOVE': 'ICE BofA MOVE index (daily)',
}

def fetch_series(series_id, description, start=START_DATE):
    try:
        r = requests.get(BASE, params={
            'api_key': API_KEY,
            'series_id': series_id,
            'observation_start': start,
            'file_type': 'json'
        }, timeout=15)
        r.raise_for_status()
        obs = r.json().get('observations', [])
        if not obs:
            print(f'  NO DATA : {series_id}')
            return None
        df = pd.DataFrame(obs)[['date', 'value']]
        df['date'] = pd.to_datetime(df['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df = df.rename(columns={'date': 'Timestamp', 'value': series_id})
        df = df.dropna().reset_index(drop=True)
        print(f'  OK  {series_id:25s} | {len(df):5d} obs | {df["Timestamp"].iloc[0].date()} -> {df["Timestamp"].iloc[-1].date()} | {description}')
        return df
    except Exception as e:
        print(f'  ERR {series_id:25s} | {e}')
        return None

# --- Fetch everything ---
print(f'\nFetching {len(SERIES)} series from FRED...\n')
results = {}
for sid, desc in SERIES.items():
    df = fetch_series(sid, desc)
    if df is not None:
        results[sid] = df

# --- Save each as individual CSV ---
print(f'\nSaving to {OUTPUT_DIR}...')
for sid, df in results.items():
    path = os.path.join(OUTPUT_DIR, f'{sid}.csv')
    df.to_csv(path, index=False)

# --- Also save a combined weekly file aligned to COT cadence ---
# Resample everything to weekly (Tuesday, matching COT report day)
print('\nBuilding combined weekly file...')
weekly_frames = []
for sid, df in results.items():
    df_w = df.set_index('Timestamp').resample('W-TUE').last().reset_index()
    df_w = df_w.rename(columns={sid: sid})
    weekly_frames.append(df_w.set_index('Timestamp'))

combined = pd.concat(weekly_frames, axis=1).reset_index()
combined = combined[combined['Timestamp'] >= '2006-01-01'].reset_index(drop=True)

path_combined = os.path.join(OUTPUT_DIR, 'FRED_combined_weekly.csv')
combined.to_csv(path_combined, index=False)

print(f'\nDone.')
print(f'  Individual CSVs : {len(results)} files in {OUTPUT_DIR}')
print(f'  Combined weekly : {path_combined}')
print(f'  Combined shape  : {combined.shape}')
print(f'  Date range      : {combined["Timestamp"].iloc[0].date()} -> {combined["Timestamp"].iloc[-1].date()}')
print(f'\nColumns in combined:\n{list(combined.columns)}')