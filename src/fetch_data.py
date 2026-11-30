import time
import requests
import pandas as pd

# name: (latitude, longitude)
PLACES = {
    "Amman": (31.95, 35.93),
    "Aqaba": (29.53, 35.01),
    "Tafila": (30.84, 35.60),
    "Irbid": (32.56, 35.85),
    "Maan": (30.19, 35.73),
    "Dead Sea": (31.56, 35.47),
    "Zarqa": (32.07, 36.09),
    "Karak": (31.18, 35.70),
    "Mafraq": (32.34, 36.21),
    "Wadi Rum": (29.57, 35.42),
}

URL = "https://archive-api.open-meteo.com/v1/archive"
frames = []

for name, (lat, lon) in PLACES.items():
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": "2022-01-01",
        "end_date": "2026-11-20",
        "daily": "temperature_2m_mean",
        "timezone": "auto",
    }
    resp = requests.get(URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    # data["daily"] looks like {"time": [...dates], "temperature_2m_mean": [...temps]}
    df = pd.DataFrame(data["daily"])
    df = df.rename(columns={"time": "date", "temperature_2m_mean": "temp"})
    df["city"] = name
    df["lat"] = lat
    df["lon"] = lon
    df["elevation"] = data["elevation"]  # meters, provided by the API
    frames.append(df)

    print(f"{name}: {len(df)} rows, elevation {data['elevation']} m")
    time.sleep(1)  # be polite to the free API

all_data = pd.concat(frames, ignore_index=True)
all_data["date"] = pd.to_datetime(all_data["date"])
all_data.to_csv("data/weather.csv", index=False)
print(all_data.shape)