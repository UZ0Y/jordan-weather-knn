# Jordan Temperature Forecasting with K-Nearest Neighbors

A 7-day-ahead daily temperature forecaster for 10 locations across Jordan, built with KNN as a course project for Introduction to AI.

**Result:** KNN reaches an overall MAE of **1.91 °C** on a held-out 2026 test set, compared with 2.22 °C for persistence ("tomorrow = today") and 2.32 °C for climatology (the seasonal average). It beats both baselines from day +2 onward and in all 10 locations.

![Error by forecast day](results/mae_by_day.png)
![Error by city](results/mae_by_city.png)

## Problem

Given the last week of temperatures at a location, plus where it is and what time of year it is, predict the daily mean temperature for each of the next 7 days.

## Data

- Source: [Open-Meteo Historical Weather API](https://open-meteo.com/) (free, no key).
- 10 locations: Amman, Aqaba, Tafila, Irbid, Ma'an, Dead Sea, Zarqa, Karak, Mafraq, Wadi Rum.
- Daily mean temperature (`temperature_2m_mean`), 2022-01-01 to 2026-11-20.
- About 17,700 usable rows (one row = one location on one day).

## Method

**Features (12):** latitude, longitude, elevation, day of year encoded as sin/cos (so Dec 31 and Jan 1 are neighbors), and temperatures for today and the previous 6 days.

**Targets (7):** temperature 1 to 7 days ahead. One KNN regressor predicts all 7 at once.

**Model:** `StandardScaler` followed by `KNeighborsRegressor`. All features are standardized so elevation (hundreds of meters) doesn't swamp temperature (tens of degrees).

**Validation:** strictly chronological, to avoid leaking the future into training.
- Train: 2022 to 2025-12-23
- Test: 2026 (a 7-day gap keeps training targets from overlapping the test period)
- Hyperparameters (k, neighbor weighting) were tuned on a 2025 validation year, not on the test set. Validation error was lowest at **k = 50 with distance weighting** and rose again for larger k. The curve is fairly flat: going from k=20 to k=150 changes validation MAE by under 0.02 °C.

**Baselines:**
- *Persistence:* every future day equals today's temperature.
- *Climatology:* the training-set average for that location and week of the year.

## Results (2026 test set, MAE in °C)

| Horizon | KNN | Persistence | Climatology |
|---|---|---|---|
| day +1 | 1.45 | **1.28** | 2.32 |
| day +2 | **1.81** | 1.98 | 2.32 |
| day +3 | **1.93** | 2.30 | 2.32 |
| day +4 | **1.98** | 2.43 | 2.32 |
| day +5 | **2.05** | 2.49 | 2.32 |
| day +6 | **2.09** | 2.50 | 2.31 |
| day +7 | **2.09** | 2.53 | 2.31 |
| **Overall** | **1.91** | 2.22 | 2.32 |

By location (average over the 7-day horizon): KNN has the lowest error in all 10 locations, from 1.39 °C (Dead Sea) to 2.14 °C (Tafila). See `results/mae_by_city.csv`.

### What the results show

- Persistence is hard to beat for tomorrow's temperature (day +1). KNN averages 50 neighbors, which smooths out a signal that is already very strong.
- From day +2 on, KNN is the best of the three, and persistence degrades fast, falling behind plain climatology around day +3.
- The hot, low-lying sites (Dead Sea, Aqaba) were easiest to predict, and the highland sites (Amman, Karak, Tafila) hardest. A plausible explanation is that highland weather changes more abruptly with fronts and storms, but this was not tested here.

## Limitations

- **One test year.** The test set is only 2026, so small differences between methods should be read as indicative, not statistically established.
- **Reanalysis data, not station readings.** Open-Meteo's archive is model-based, and each point snaps to a coarse grid cell. The reported elevation is the grid cell's, which can differ from the real elevation of the city.
- **Only 10 locations**, and temperature only (no humidity, pressure, wind, or rainfall).
- **No comparison with real weather forecasts.** Operational numerical weather models are far more accurate; this project only compares KNN against simple baselines.

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (use source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

python src/fetch_data.py        # download data  -> data/weather.csv
python src/features.py          # build features -> data/features.csv
python src/model.py             # KNN vs baselines (k=10)
python src/tune.py              # tune k on the 2025 validation year
python src/plots.py             # final model, charts -> results/
```

## Repository layout

```
src/fetch_data.py   download daily temperatures for 10 locations
src/features.py     lag features, seasonal encoding, 7-day targets
src/model.py        first KNN model and baselines
src/tune.py         choose k and weighting on a validation year
src/plots.py        final evaluation and charts
results/            charts and CSV tables
```

## Author

Iyad dawoud · Intro to AI @ TTU · Nov 2026