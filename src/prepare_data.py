"""
Step 1 - Download and prepare the Indian Railways delay data.

Sources
  * RSTGCN dataset (Chowdhury et al., IEEE T-ITS 2026) - delays, routes, zones, network
        https://github.com/KoyenaChowdhury/RSTGCN
  * datameet/railways (CC0) - station coordinates
        https://github.com/datameet/railways
  * Open-Meteo historical weather archive (free, no key) - daily rainfall, OPTIONAL
        https://open-meteo.com/en/docs/historical-weather-api

Run:  python src/prepare_data.py
Output: data/processed/stops.parquet  (one row = one train at one station on one day)
        artifacts/*.csv.gz            (small lookup tables used by the Streamlit app)
"""
import json
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen, urlretrieve

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"

ZIP_URL = ("https://raw.githubusercontent.com/KoyenaChowdhury/RSTGCN/main/"
           "Indian-Railway-Network-and-Delays.zip")
STATIONS_URL = "https://raw.githubusercontent.com/datameet/railways/master/stations.json"
RAIN_URL = "https://archive-api.open-meteo.com/v1/archive"
SUB = "Indian-Railway-Network-and-Delays"

# Delay is capped for training: a handful of runs are 1-3 days late (max 4,336 min)
# and would dominate the loss. 600 min = 10 hours.
DELAY_CAP = 600
ON_TIME = 15          # minutes - Indian Railways counts <=15 min late as on time
GRID = 0.25           # rainfall grid (degrees) - ERA5 resolution, ~28 km


# ----------------------------------------------------------------- download
def download():
    RAW.mkdir(parents=True, exist_ok=True)
    zip_path = RAW / "rstgcn.zip"
    if not zip_path.exists():
        print("Downloading RSTGCN dataset (24 MB) ...")
        urlretrieve(ZIP_URL, zip_path)
    if not (RAW / SUB).exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(RAW)
    st_path = RAW / "stations.json"
    if not st_path.exists():
        try:
            print("Downloading station coordinates ...")
            urlretrieve(STATIONS_URL, st_path)
        except Exception as e:  # map + rainfall are optional
            print("  could not download stations.json:", e)


def load_coords():
    st_path = RAW / "stations.json"
    if not st_path.exists():
        return None
    feats = json.load(open(st_path))["features"]
    rows = [(f["properties"]["code"], f["geometry"]["coordinates"][1],
             f["geometry"]["coordinates"][0]) for f in feats if f.get("geometry")]
    return pd.DataFrame(rows, columns=["station", "lat", "lon"]).drop_duplicates("station")


def grid_of(lat, lon):
    return (np.round(np.asarray(lat) / GRID) * GRID).round(2), \
           (np.round(np.asarray(lon) / GRID) * GRID).round(2)


def download_rain(coords, start, end):
    """Daily rainfall (mm) for every 0.25-degree grid cell that has a station.
    Saved to data/raw/rain.csv. Skipped quietly if Open-Meteo cannot be reached."""
    out = RAW / "rain.csv"
    if out.exists():
        return pd.read_csv(out)
    if coords is None:
        return None
    glat, glon = grid_of(coords["lat"], coords["lon"])
    cells = pd.DataFrame({"glat": glat, "glon": glon}).drop_duplicates().reset_index(drop=True)
    print(f"Downloading daily rainfall for {len(cells):,} grid cells from Open-Meteo ...")
    frames = []
    try:
        for i in range(0, len(cells), 100):           # 100 locations per request
            part = cells.iloc[i:i + 100]
            url = (f"{RAIN_URL}?latitude={','.join(map(str, part.glat))}"
                   f"&longitude={','.join(map(str, part.glon))}"
                   f"&start_date={start}&end_date={end}"
                   f"&daily=precipitation_sum&timezone=Asia%2FKolkata")
            res = json.load(urlopen(url, timeout=60))
            res = res if isinstance(res, list) else [res]
            for (_, cell), r in zip(part.iterrows(), res):
                frames.append(pd.DataFrame({"glat": cell.glat, "glon": cell.glon,
                                            "date": r["daily"]["time"],
                                            "rain_mm": r["daily"]["precipitation_sum"]}))
            time.sleep(1.0)                            # be polite to the free API
    except Exception as e:
        print("  Rainfall download failed - continuing WITHOUT rain feature:", e)
        return None
    rain = pd.concat(frames, ignore_index=True)
    rain.to_csv(out, index=False)
    return rain


# ----------------------------------------------------------------- helpers
def train_type(name: str, number: int) -> str:
    n = str(name).lower()
    for key, label in [("vande", "Vande Bharat"), ("rajdhani", "Rajdhani"),
                       ("shatabdi", "Shatabdi"), ("duronto", "Duronto"),
                       ("garib", "Garib Rath"), ("humsafar", "Humsafar"),
                       ("tejas", "Tejas"), ("memu", "MEMU/DEMU"), ("demu", "MEMU/DEMU"),
                       ("passenger", "Passenger"), ("special", "Special")]:
        if key in n:
            return label
    num = f"{int(number):05d}"
    if num[0] == "0":
        return "Special"
    if num[:2] in ("12", "22", "20"):
        return "Superfast"
    if num[0] in ("5", "6", "7"):
        return "Passenger"
    return "Mail/Express"


def to_minutes(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s, format="%I:%M %p", errors="coerce")
    return t.dt.hour * 60 + t.dt.minute


def network_features(d: Path) -> pd.DataFrame:
    """Junction features from the rail network graph (station = node, track section = edge)."""
    e = pd.read_csv(d / "IRN_edges.csv")
    both = pd.concat([e.rename(columns={"from": "station", "to": "nbr"}),
                      e.rename(columns={"to": "station", "from": "nbr"})])
    net = both.groupby("station").agg(degree=("nbr", "nunique"),
                                      section_trains=("ntrains", "sum")).reset_index()
    # edges join consecutive STOPS, so degree counts directly-linked stations.
    # A "hub" is a station in the top quarter of connections (>= 12 linked stations).
    net["is_hub"] = (net["degree"] >= 12).astype(int)
    return net


# ----------------------------------------------------------------- build
def build():
    d = RAW / SUB
    delays = pd.read_csv(d / "train_routes_delays_Sep2024.csv")
    routes = pd.read_csv(d / "train_routes_Sep2024.csv")
    zones = json.load(open(d / "stations_zones_mapping.json"))

    routes = routes.rename(columns={"trainNumber": "train", "station_code": "station",
                                    "stnSerialNumber": "stop_seq", "trainName": "train_name",
                                    "distance": "distance_km"})
    routes = routes.drop_duplicates(["train", "station"])
    total = routes.groupby("train").agg(route_km=("distance_km", "max"),
                                        n_stops=("stop_seq", "max"))
    routes = routes.join(total, on="train")

    df = delays.merge(routes[["train", "station", "stop_seq", "train_name", "station_name",
                              "distance_km", "route_km", "n_stops"]],
                      on=["train", "station"], how="inner")
    df["date"] = pd.to_datetime(df["date"])
    df["zone"] = df["station"].map(zones).fillna("UNK")
    df["train_type"] = [train_type(n, t) for n, t in zip(df.train_name, df.train)]
    df["sch_min"] = to_minutes(df["sch_arr"])
    df["sch_dep_min"] = to_minutes(df["sch_dep"])
    df["sch_hour"] = df["sch_min"] // 60
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["route_frac"] = (df["distance_km"] / df["route_km"].replace(0, np.nan)).fillna(0)
    df["stop_frac"] = df["stop_seq"] / df["n_stops"]

    # --- 4. Congestion: trains scheduled at the station in the same hour (avg per day)
    n_days = df["date"].nunique()
    cong = (df.groupby(["station", "sch_hour"]).size() / n_days).rename("trains_same_hour")
    daily = (df.groupby("station").size() / n_days).rename("station_daily_trains")
    df = df.join(cong, on=["station", "sch_hour"]).join(daily, on="station")

    # --- 5. Junction / network features
    net = network_features(d)
    df = df.merge(net, on="station", how="left")
    for c in ["degree", "section_trains", "is_hub"]:
        df[c] = df[c].fillna(0)

    # --- Live features: previous stop, origin delay and the scheduled run between stops
    df = df.sort_values(["train", "date", "stop_seq"])
    g = df.groupby(["train", "date"])
    df["prev_delay"] = g["arr_delay"].shift(1)
    df["prev_station"] = g["station"].shift(1)
    df["origin_dep_delay"] = g["dep_delay"].transform("first")
    df["km_since_prev"] = df["distance_km"] - g["distance_km"].shift(1)
    # scheduled running time since departing the previous stop (wraps past midnight)
    df["sch_run_min"] = (df["sch_min"] - g["sch_dep_min"].shift(1)) % 1440
    df = df[df["prev_delay"].notna()].copy()   # drop the origin row of each run
    df["prev_delay"] = df["prev_delay"].clip(upper=DELAY_CAP)
    df["origin_dep_delay"] = df["origin_dep_delay"].clip(upper=DELAY_CAP)
    df["km_since_prev"] = df["km_since_prev"].clip(lower=0).fillna(0)
    df["sched_speed"] = (df["km_since_prev"] / (df["sch_run_min"].replace(0, np.nan) / 60)) \
        .clip(upper=160).fillna(0)

    df["target"] = df["arr_delay"].clip(upper=DELAY_CAP)
    df["delay_band"] = pd.cut(df["arr_delay"], [-1, ON_TIME, 60, np.inf],
                              labels=["On time (<=15 min)", "Moderate (15-60)", "Severe (>60)"])

    # --- 6. Rainfall (optional)
    coords = load_coords()
    rain = download_rain(coords, df["date"].min().date(), df["date"].max().date())
    if rain is not None and coords is not None:
        c = coords.copy()
        c["glat"], c["glon"] = grid_of(c["lat"], c["lon"])
        rain["date"] = pd.to_datetime(rain["date"])
        df = df.merge(c[["station", "glat", "glon"]], on="station", how="left") \
               .merge(rain, on=["glat", "glon", "date"], how="left") \
               .drop(columns=["glat", "glon"])
        print(f"Rainfall attached to {df['rain_mm'].notna().mean():.0%} of rows "
              "(stations without coordinates get that day's median)")
        df["rain_mm"] = df["rain_mm"].fillna(df.groupby("date")["rain_mm"].transform("median")) \
            .fillna(0)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "stops.parquet", index=False)

    # ================= small lookup files for the Streamlit app (committed) ============
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    routes["zone"] = routes["station"].map(zones).fillna("UNK")
    routes["train_type"] = [train_type(n, t) for n, t in zip(routes.train_name, routes.train)]
    routes["sch_min"] = to_minutes(routes["arrivalTime"])
    routes["sch_dep_min"] = to_minutes(routes["departureTime"])
    keep = routes[routes.train.isin(df.train.unique())]
    keep[["train", "train_name", "train_type", "stop_seq", "station", "station_name", "zone",
          "distance_km", "route_km", "n_stops", "arrivalTime", "departureTime", "sch_min",
          "sch_dep_min"]].sort_values(["train", "stop_seq"]) \
        .to_csv(ARTIFACTS / "routes.csv.gz", index=False)

    # station context: congestion + network (lookup at prediction time)
    cong.reset_index().to_csv(ARTIFACTS / "station_hour_congestion.csv.gz", index=False)
    daily.reset_index().merge(net, on="station", how="outer") \
        .to_csv(ARTIFACTS / "station_context.csv.gz", index=False)

    # days of week each train ran in September (for the trip planner)
    days = df.groupby("train")["day_of_week"].agg(lambda s: "".join(map(str, sorted(set(s)))))
    days.rename("run_days").reset_index().to_csv(ARTIFACTS / "train_days.csv.gz", index=False)

    # --- 2. reliability of each train at each station (trip planner) - includes origin rows
    full = delays.copy()
    rel = full.groupby(["train", "station"])["arr_delay"].agg(
        runs="count", median_delay="median",
        on_time_pct=lambda s: (s <= ON_TIME).mean() * 100,
        p90_delay=lambda s: s.quantile(0.9)).round(1).reset_index()
    rel.to_csv(ARTIFACTS / "reliability.csv.gz", index=False)

    # --- 3. delay hotspots: where delay is GAINED (approach segment prev_station -> station)
    df["gain"] = df["target"] - df["prev_delay"]
    seg = df.groupby(["prev_station", "station"]).agg(
        runs=("gain", "size"), mean_gain=("gain", "mean"),
        share_runs_losing_10=("gain", lambda s: (s >= 10).mean() * 100),
        km=("km_since_prev", "median")).reset_index()
    seg["gain_min_per_day"] = seg["runs"] * seg["mean_gain"].clip(lower=0) / n_days
    seg = seg[seg["runs"] >= 30]
    seg["zone"] = seg["station"].map(zones).fillna("UNK")
    seg.round(2).sort_values("gain_min_per_day", ascending=False) \
        .to_csv(ARTIFACTS / "hotspot_segments.csv.gz", index=False)

    stn = df.groupby("station").agg(
        runs=("gain", "size"), mean_gain=("gain", "mean"),
        mean_delay=("arr_delay", "mean"),
        on_time_pct=("arr_delay", lambda s: (s <= ON_TIME).mean() * 100)).reset_index()
    stn["gain_min_per_day"] = stn["runs"] * stn["mean_gain"].clip(lower=0) / n_days
    stn = stn[stn["runs"] >= 30].merge(net, on="station", how="left")
    stn["zone"] = stn["station"].map(zones).fillna("UNK")
    names = routes.drop_duplicates("station").set_index("station")["station_name"]
    stn["station_name"] = stn["station"].map(names)
    stn.round(2).sort_values("gain_min_per_day", ascending=False) \
        .to_csv(ARTIFACTS / "hotspot_stations.csv.gz", index=False)

    if coords is not None:
        coords.to_csv(ARTIFACTS / "station_coords.csv.gz", index=False)

    print(f"Rows: {len(df):,} | trains: {df.train.nunique():,} | stations: {df.station.nunique():,}")
    print(f"Dates: {df.date.min().date()} to {df.date.max().date()}")
    print(f"Mean arrival delay: {df.arr_delay.mean():.1f} min | median: {df.arr_delay.median():.0f} min")


if __name__ == "__main__":
    download()
    build()
