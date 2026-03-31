import pandas as pd
import os

ROOT = r"C:\Users\alex.alcock.CORP\source\bond_supply_demand"
df = pd.read_csv(os.path.join(ROOT, "data", "merged", "ZN_backtest.csv"),
                 parse_dates=["Timestamp"])

# Get trade entry points
entries = df[df["trade"]].copy().reset_index()

results = []
for i in range(len(entries) - 1):
    entry_idx   = entries.loc[i, "index"]
    exit_idx    = entries.loc[i+1, "index"]
    entry_price = df.loc[entry_idx, "ZN_Close"]
    exit_price  = df.loc[exit_idx, "ZN_Close"]
    position    = df.loc[entry_idx, "position"]
    entry_date  = df.loc[entry_idx, "Timestamp"]
    exit_date   = df.loc[exit_idx, "Timestamp"]
    duration    = (exit_date - entry_date).days

    pnl_points  = position * (exit_price - entry_price)
    pnl_ticks   = pnl_points * 64   # ZN: 64 ticks per point

    results.append({
        "Entry"     : entry_date.date(),
        "Exit"      : exit_date.date(),
        "Duration"  : duration,
        "Position"  : "Long" if position == 1 else "Short",
        "Entry Px"  : entry_price,
        "Exit Px"   : exit_price,
        "Ticks"     : round(pnl_ticks),
    })

trades = pd.DataFrame(results)
winners = trades[trades["Ticks"] > 0]
losers  = trades[trades["Ticks"] < 0]

print(trades.to_string(index=False))
print(f"\nTotal trades      : {len(trades)}")
print(f"Winners           : {len(winners)} ({len(winners)/len(trades)*100:.1f}%)")
print(f"Losers            : {len(losers)} ({len(losers)/len(trades)*100:.1f}%)")
print(f"\nMean ticks/trade  : {trades['Ticks'].mean():.1f}")
print(f"Median ticks/trade: {trades['Ticks'].median():.1f}")
print(f"Mean winner ticks : {winners['Ticks'].mean():.1f}")
print(f"Mean loser ticks  : {losers['Ticks'].mean():.1f}")
print(f"Win/loss ratio    : {abs(winners['Ticks'].mean()/losers['Ticks'].mean()):.2f}")
print(f"Mean duration     : {trades['Duration'].mean():.1f} days")
print(f"Max winner        : {trades['Ticks'].max():.0f} ticks")
print(f"Max loser         : {trades['Ticks'].min():.0f} ticks")