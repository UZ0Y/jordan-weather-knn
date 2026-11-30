import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor

df = pd.read_csv("data/features.csv", parse_dates=["date"])
FEATURES = ["lat", "lon", "elevation", "doy_sin", "doy_cos"] + [f"lag{k}" for k in range(7)]
TARGETS = [f"target_{h}" for h in range(1, 8)]

# Tune on 2025 only; the 2026 test set stays untouched until the end
sub_train = df[df["date"] < "2024-12-24"]
val = df[(df["date"] >= "2025-01-01") & (df["date"] < "2025-12-24")]

def fit_eval(train, test, k, weights):
    scaler = StandardScaler().fit(train[FEATURES])
    model = KNeighborsRegressor(n_neighbors=k, weights=weights)
    model.fit(scaler.transform(train[FEATURES]), train[TARGETS].values)
    pred = model.predict(scaler.transform(test[FEATURES]))
    return np.abs(pred - test[TARGETS].values).mean()

rows = []
for weights in ["uniform", "distance"]:
    for k in [3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150]:
        rows.append((weights, k, fit_eval(sub_train, val, k, weights)))

grid = pd.DataFrame(rows, columns=["weights", "k", "val_MAE"]).round(3)
print(grid.to_string(index=False))

best = grid.sort_values("val_MAE").iloc[0]
print("\nBest on validation:", best["weights"], "k =", int(best["k"]))

# Final check on the untouched 2026 test set
train = df[df["date"] < "2025-12-24"]
test = df[df["date"] >= "2026-01-01"]
print("Test MAE with best settings:",
      round(fit_eval(train, test, int(best["k"]), best["weights"]), 3))