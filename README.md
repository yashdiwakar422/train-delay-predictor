# 🚆 Indian Railways Train Delay Predictor

AI/ML in Transportation group project. A Streamlit app with five pages:

| Page | What it does |
|---|---|
| **Delay predictor** | Predicted arrival delay at every stop of a train, with an **80% likely range**. Works before departure (planning) or while the train is running (live: enter the last station passed and its delay). Includes a SHAP explanation, station context (congestion, network connections, on-time record) and a route map. |
| **Which train?** | Every direct train between two stations, ranked by on-time record, predicted delay, journey time or departure. |
| **Delay hotspots** | Stations and track sections where trains *gain* the most delay, filterable by zone and shown on a map. |
| **Model performance** | Model comparison, before/after effect of the new features, range coverage, error vs distance ahead, confusion matrix and zone patterns. |
| **About & ethics** | Data, method, limitations, privacy. |

**Live app:** https://indian-train-delay-predictor.streamlit.app

**Notebook in Colab:** [Open 01_eda_and_modelling.ipynb](https://colab.research.google.com/github/yashdiwakar422/train-delay-predictor/blob/main/notebooks/01_eda_and_modelling.ipynb)

## Data

| Dataset | Use | Link |
|---|---|---|
| RSTGCN – Indian Railway Network and Delays (Sep 2024): 1.28 M stop-level records, 3,892 trains, 4,735 stations, 17 zones, network edges | Training data, congestion, network features | [GitHub repo](https://github.com/KoyenaChowdhury/RSTGCN) · [direct ZIP (24 MB)](https://raw.githubusercontent.com/KoyenaChowdhury/RSTGCN/main/Indian-Railway-Network-and-Delays.zip) |
| datameet/railways: station coordinates (CC0) | Maps, rainfall lookup | [stations.json](https://raw.githubusercontent.com/datameet/railways/master/stations.json) |
| Open-Meteo: daily rainfall (free, no API key) | Rain feature (optional) | [historical archive](https://open-meteo.com/en/docs/historical-weather-api) for training · [forecast](https://open-meteo.com/en/docs) in the app |

`src/prepare_data.py` downloads all of them automatically.

Please cite: Chowdhury, K., Koley, P., Chakraborty, A., Ghosh, S. *RSTGCN: Railway-centric spatio-temporal graph convolutional network for train delay prediction.* IEEE Transactions on Intelligent Transportation Systems, 2026.

### About the rain feature

The shipped models were trained **without** rain, because the build machine could not reach Open-Meteo. To add it, run the two scripts on your laptop or in Colab:

```bash
python src/prepare_data.py    # downloads rain for ~2,100 grid cells (about 1 min)
python src/train_model.py     # detects rain_mm and adds it to the models
```

The app then shows a **"Rain along the route"** selector. "Auto" uses the live forecast for journeys up to 16 days ahead; the other options are dry / moderate / heavy rain scenarios.

## Features

| Group | Features |
|---|---|
| History (target-encoded on training dates only) | train's usual delay, station's usual delay, this train at this station, usual delay gained at this stop |
| Train & route | zone, train type (Rajdhani, Vande Bharat, Superfast, MEMU…), stop number, share of route done, distance |
| Time | scheduled hour, weekday, weekend |
| **Congestion** | trains scheduled at the station in the same hour; trains per day at the station |
| **Network / junction** | connected stations (network degree), trains on adjoining sections, hub flag (≥12 connections) |
| Timetable slack | scheduled run time and speed from the previous stop, km since previous stop |
| **Weather** (optional) | daily rainfall at the station (mm) |
| Live only | delay at previous stop, delay at origin |

## Results (test week 24–30 Sep 2024, never seen in training)

| Model | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| **XGBoost – live** | **6.60** | **22.39** | **0.892** |
| XGBoost – live, without congestion/network/slack features | 6.91 | 22.81 | 0.888 |
| Random Forest – live | 7.65 | 23.41 | 0.882 |
| Lasso / Linear / Ridge – live | 8.69–8.75 | 24.4 | 0.872 |
| Naive: same delay as previous stop | 9.64 | 27.44 | 0.838 |
| XGBoost – planning (before departure) | 25.63 | 61.47 | 0.185 |
| Naive: historical mean | 31.68 | 60.90 | 0.200 |

- **80% delay ranges:** the actual delay fell inside the range for 82.7% of stops (planning, quantile regression) and 79.8% (live, back-tested error quantiles). Both are close to the 80% target.
- **Live error grows with distance ahead:** 6.7 min within 50 km, 18 min at 200–400 km, 38 min at 800–1,500 km.
- **Delay-band classifier:** accuracy 88.4%, macro F1 0.868.

## Project structure

```
train-delay-predictor/
├── app.py                       # Streamlit app (5 pages)
├── requirements.txt
├── src/
│   ├── prepare_data.py          # download, clean, features, hotspot & reliability tables
│   └── train_model.py           # baselines, RF, XGBoost, quantile ranges, classifier
├── notebooks/
│   └── 01_eda_and_modelling.ipynb   # EDA, new features, hotspots, PCA/K-means, results
└── artifacts/                   # small files the app needs (committed, ~10 MB)
    ├── model_live.ubj.gz, model_plan.ubj.gz, model_plan_quantile.ubj.gz, model_band.ubj.gz  (XGBoost binary, gzipped)
    ├── encodings_*.csv.gz, routes.csv.gz, station_coords.csv.gz
    ├── station_hour_congestion.csv.gz, station_context.csv.gz, train_days.csv.gz
    ├── reliability.csv.gz, hotspot_stations.csv.gz, hotspot_segments.csv.gz
    └── metrics.json
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py              # works straight away: trained artifacts are included

# to rebuild everything from the raw data
python src/prepare_data.py        # ~1 min
python src/train_model.py         # ~6 min on 2 CPUs  (add --quick for a 1-min test run)
```

## Deploy (GitHub + Streamlit Community Cloud, free)

1. Create a new public repo on GitHub, e.g. `train-delay-predictor`.
2. Push this folder:
   ```bash
   git init && git add . && git commit -m "Train delay predictor"
   git branch -M main
   git remote add origin https://github.com/yashdiwakar422/train-delay-predictor.git
   git push -u origin main
   ```
3. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app**, pick the repo, branch `main` and main file `app.py`, then click **Deploy**.
4. The app is live at https://indian-train-delay-predictor.streamlit.app (Python 3.13).

## Method in brief

- **Split:** by date (train 1–23 Sep, test 24–30 Sep), which avoids leakage.
- **Live model:** predicts delay *gained* since the previous stop (absolute-error XGBoost), then rolls forward stop by stop.
- **Ranges:** planning uses XGBoost quantile regression (P10/P90). Live uses P10/P90 of roll-forward errors measured on the test week, grouped by km ahead; it is calibrated on half the runs and checked on the other half.
- **Hotspots:** delay gained on each section (previous stop → station), × runs per day = train-minutes of delay added per day.
- **Explainability:** `pred_contribs=True` (TreeSHAP) gives per-feature contributions in minutes.

## Limitations & ethics

- One month of data (monsoon). Fog-season delays (Dec–Feb) are not represented.
- No maintenance-block, crew or rake data. Early arrivals are recorded as 0. Delays are capped at 600 min.
- Network edges join consecutive *stops* (not physical track), so "connections" is a traffic-network measure, not a count of physical lines.
- The trip planner's running days are inferred from September 2024 runs.
- The data is train-level with no passenger data. The app is decision support, not official NTES information.
