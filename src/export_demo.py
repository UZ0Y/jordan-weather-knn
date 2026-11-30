import json
import os
import pandas as pd

df = pd.read_csv("data/features.csv", parse_dates=["date"])

FEATURES = ["lat", "lon", "elevation", "doy_sin", "doy_cos"] + [f"lag{k}" for k in range(7)]
TARGETS = [f"target_{h}" for h in range(1, 8)]

train = df[df["date"] < "2025-12-24"]
test = df[df["date"] >= "2026-01-01"].reset_index(drop=True)

# Same scaling StandardScaler uses (population std, ddof=0)
mean = train[FEATURES].mean()
std = train[FEATURES].std(ddof=0)

cities = sorted(df["city"].unique())
city_index = {c: i for i, c in enumerate(cities)}
city_info = (df.groupby("city")[["lat", "lon", "elevation"]].first()
               .loc[cities].reset_index())

out = {
    "k": 50,
    "features": FEATURES,
    "mean": mean.round(6).tolist(),
    "std": std.round(6).tolist(),
    "cities": city_info.to_dict(orient="records"),
    "train_x": train[FEATURES].round(3).values.tolist(),
    "train_y": train[TARGETS].round(1).values.tolist(),
    "train_meta": [[city_index[c], d.strftime("%Y-%m-%d")]
                   for c, d in zip(train["city"], train["date"])],
    "test_x": test[FEATURES].round(3).values.tolist(),
    "test_y": test[TARGETS].round(1).values.tolist(),
    "test_meta": [[city_index[c], d.strftime("%Y-%m-%d")]
                  for c, d in zip(test["city"], test["date"])],
}

os.makedirs("docs", exist_ok=True)
with open("docs/model_data.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))

print("train rows:", len(train), "| test rows:", len(test))
print("file size (MB):", round(os.path.getsize("docs/model_data.json") / 1e6, 2))