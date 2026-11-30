import numpy as np
import pandas as pd

df = pd.read_csv("data/weather.csv", parse_dates=["date"])
df = df.sort_values(["city", "date"]).reset_index(drop=True)

# Group by city so we never mix one city's days into another's
g = df.groupby("city")["temp"]

# Past temperatures: lag0 = today, lag1 = yesterday, ... lag6 = 6 days ago
for k in range(7):
    df[f"lag{k}"] = g.shift(k)

# Future temperatures: the answers we want to predict (1 to 7 days ahead)
for h in range(1, 8):
    df[f"target_{h}"] = g.shift(-h)

# Time of year as a circle so Dec 31 and Jan 1 are neighbors
doy = df["date"].dt.dayofyear
df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

# The first 6 days of each city have no full history, and the last 7 have
# no full future, so those rows can't be used
df = df.dropna().reset_index(drop=True)

df.to_csv("data/features.csv", index=False)
print(df.shape)
print(df.iloc[0])