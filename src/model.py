import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor

df = pd.read_csv("data/features.csv", parse_dates=["date"])

FEATURES = ["lat", "lon", "elevation", "doy_sin", "doy_cos"] + [f"lag{k}" for k in range(7)]
TARGETS = [f"target_{h}" for h in range(1, 8)]

# Time-based split (gap of 7 days so no future leakage)
train = df[df["date"] < "2025-12-24"].copy()
test = df[df["date"] >= "2026-01-01"].copy()
print("train rows:", len(train), "| test rows:", len(test))

y_test = test[TARGETS].values

# --- KNN ---
scaler = StandardScaler().fit(train[FEATURES])  # learn scaling from train only
X_train = scaler.transform(train[FEATURES])
X_test = scaler.transform(test[FEATURES])

knn = KNeighborsRegressor(n_neighbors=10)
knn.fit(X_train, train[TARGETS].values)
knn_pred = knn.predict(X_test)

# --- Baseline 1: persistence (tomorrow = today) ---
persist_pred = np.tile(test[["lag0"]].values, (1, 7))

# --- Baseline 2: climatology (avg temp for that city + week of year) ---
def week_of(dates):
    return dates.dt.isocalendar().week.astype(int).clip(upper=52)

clim = (
    train.assign(week=week_of(train["date"]))
    .groupby(["city", "week"])["temp"]
    .mean()
)
clim_pred = np.zeros_like(y_test)
for h in range(1, 8):
    target_dates = test["date"] + pd.Timedelta(days=h)
    idx = pd.MultiIndex.from_arrays([test["city"], week_of(target_dates)])
    clim_pred[:, h - 1] = clim.reindex(idx).values

# --- Compare: MAE per forecast day ---
def mae(pred):
    return np.abs(pred - y_test).mean(axis=0)

results = pd.DataFrame(
    {
        "KNN": mae(knn_pred),
        "Persistence": mae(persist_pred),
        "Climatology": mae(clim_pred),
    },
    index=[f"day +{h}" for h in range(1, 8)],
).round(2)
print(results)
print("\nOverall MAE:\n", results.mean().round(2))