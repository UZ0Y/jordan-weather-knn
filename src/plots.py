import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor

os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/features.csv", parse_dates=["date"])
FEATURES = ["lat", "lon", "elevation", "doy_sin", "doy_cos"] + [f"lag{k}" for k in range(7)]
TARGETS = [f"target_{h}" for h in range(1, 8)]

train = df[df["date"] < "2025-12-24"]
test = df[df["date"] >= "2026-01-01"]
y_test = test[TARGETS].values

# Final KNN
scaler = StandardScaler().fit(train[FEATURES])
knn = KNeighborsRegressor(n_neighbors=50, weights="distance")
knn.fit(scaler.transform(train[FEATURES]), train[TARGETS].values)
knn_pred = knn.predict(scaler.transform(test[FEATURES]))

# Baselines
persist_pred = np.tile(test[["lag0"]].values, (1, 7))

def week_of(dates):
    return dates.dt.isocalendar().week.astype(int).clip(upper=52)

clim = (train.assign(week=week_of(train["date"]))
        .groupby(["city", "week"])["temp"].mean())
clim_pred = np.zeros_like(y_test)
for h in range(1, 8):
    idx = pd.MultiIndex.from_arrays(
        [test["city"], week_of(test["date"] + pd.Timedelta(days=h))])
    clim_pred[:, h - 1] = clim.reindex(idx).values

preds = {"KNN": knn_pred, "Persistence": persist_pred, "Climatology": clim_pred}

# Chart 1: MAE by forecast day
by_day = pd.DataFrame(
    {name: np.abs(p - y_test).mean(axis=0) for name, p in preds.items()},
    index=range(1, 8))
by_day.round(3).to_csv("results/mae_by_day.csv", index_label="day")

plt.figure(figsize=(8, 5))
for name in by_day.columns:
    plt.plot(by_day.index, by_day[name], marker="o", label=name)
plt.xlabel("Forecast horizon (days ahead)")
plt.ylabel("Mean absolute error (°C)")
plt.title("Jordan temperature forecast: KNN vs baselines (2026 test set)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/mae_by_day.png", dpi=200)

# Chart 2: MAE by city
by_city = pd.DataFrame(
    {name: np.abs(p - y_test).mean(axis=1) for name, p in preds.items()})
by_city["city"] = test["city"].values
by_city = by_city.groupby("city").mean().sort_values("KNN")
by_city.round(3).to_csv("results/mae_by_city.csv")

by_city.plot(kind="bar", figsize=(10, 5))
plt.ylabel("Mean absolute error (°C)")
plt.title("Error by City (average over 7-day horizon)")
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/mae_by_city.png", dpi=200)

print(by_day.round(2))
print()
print(by_city.round(2))