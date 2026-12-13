"""
Indian Railways Train Delay Predictor - Streamlit app
Run locally:  streamlit run app.py
Pages: Delay predictor · Which train? · Delay hotspots · Model performance · About
"""
import gzip
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import xgboost as xgb

ART = Path(__file__).parent / "artifacts"
st.set_page_config(page_title="Train Delay Predictor", page_icon="🚆", layout="wide")

FEATURE_LABELS = {
    "train_te": "Train's usual delay", "station_te": "Station's usual delay",
    "train_station_te": "Usual delay of this train here", "zone_code": "Railway zone",
    "type_code": "Train type", "stop_seq": "Stop number", "stop_frac": "Share of stops done",
    "route_frac": "Share of route done", "distance_km": "Distance from origin",
    "sch_hour": "Scheduled hour", "day_of_week": "Day of week", "is_weekend": "Weekend",
    "trains_same_hour": "Trains at station this hour", "station_daily_trains": "Trains/day at station",
    "degree": "Network connections", "section_trains": "Traffic on adjoining sections",
    "is_hub": "Hub station", "km_since_prev": "Km since previous stop",
    "sch_run_min": "Scheduled run time from previous stop", "sched_speed": "Scheduled speed",
    "rain_mm": "Rainfall (mm)",
    "prev_delay": "Delay at previous stop", "origin_dep_delay": "Delay at origin",
    "ts_inc_te": "Usual delay gained at this stop",
}
RAIN_OPTIONS = {"Auto – weather forecast": None, "Dry (0 mm)": 0.0,
                "Moderate rain (15 mm)": 15.0, "Heavy rain (50 mm)": 50.0}


# ================================================================ loading
@st.cache_resource
def load_models():
    out = {}
    for name in ["plan", "live", "band", "plan_quantile"]:
        b = xgb.Booster()
        b.load_model(bytearray(gzip.decompress((ART / f"model_{name}.ubj.gz").read_bytes())))
        out[name] = b
    return out


@st.cache_data
def load_data():
    rd = lambda f: pd.read_csv(ART / f)
    meta = json.load(open(ART / "metrics.json"))
    tables = dict(
        routes=rd("routes.csv.gz"), enc_t=rd("encodings_train.csv.gz"),
        enc_s=rd("encodings_station.csv.gz"), enc_ts=rd("encodings_train_station.csv.gz"),
        cong=rd("station_hour_congestion.csv.gz"), ctx=rd("station_context.csv.gz"),
        days=rd("train_days.csv.gz"), rel=rd("reliability.csv.gz"),
        hot_seg=rd("hotspot_segments.csv.gz"), hot_stn=rd("hotspot_stations.csv.gz"),
        coords=rd("station_coords.csv.gz") if (ART / "station_coords.csv.gz").exists() else None)
    return meta, tables


models = load_models()
meta, T = load_data()
routes, coords = T["routes"], T["coords"]
GM, CATS = meta["global_mean"], meta["categories"]
PLAN_F, LIVE_F, BANDS = meta["plan_features"], meta["live_features"], meta["bands"]
HAS_RAIN = meta.get("has_rain", False)
IV = meta["intervals"]
NAMES = routes.drop_duplicates("station").set_index("station")["station_name"]


# ================================================================ helpers
@st.cache_data(ttl=3 * 3600, show_spinner=False)
def forecast_rain(stations: tuple, run_date: date):
    """Daily rain (mm) per station from the Open-Meteo forecast (free, no key; up to
    16 days ahead). Returns None if the date is out of range or the call fails."""
    if coords is None or not 0 <= (run_date - date.today()).days <= 15:
        return None
    c = coords[coords["station"].isin(stations)].copy()
    if c.empty:
        return None
    c["glat"], c["glon"] = (c["lat"] / .25).round() * .25, (c["lon"] / .25).round() * .25
    cells = c[["glat", "glon"]].drop_duplicates().head(100)
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=15, params={
            "latitude": ",".join(map(str, cells.glat)), "longitude": ",".join(map(str, cells.glon)),
            "daily": "precipitation_sum", "timezone": "Asia/Kolkata",
            "start_date": str(run_date), "end_date": str(run_date)}).json()
        r = r if isinstance(r, list) else [r]
        cells["rain_mm"] = [x["daily"]["precipitation_sum"][0] for x in r]
    except Exception:
        return None
    return c.merge(cells, on=["glat", "glon"]).set_index("station")["rain_mm"].to_dict()


def build_features(route: pd.DataFrame, run_date: date, rain_choice=None) -> pd.DataFrame:
    """Feature table for one or more train routes (sorted by train, stop_seq)."""
    X = route.sort_values(["train", "stop_seq"]).reset_index(drop=True)
    X = X.merge(T["enc_t"], on="train", how="left").merge(T["enc_s"], on="station", how="left") \
         .merge(T["enc_ts"], on=["train", "station"], how="left")
    for c in ["train_te", "station_te", "train_station_te"]:
        X[c] = X[c].fillna(GM)
    X["ts_inc_te"] = X["ts_inc_te"].fillna(0)
    X["zone_code"] = X["zone"].map(CATS["zone"]).fillna(-1)
    X["type_code"] = X["train_type"].map(CATS["train_type"]).fillna(-1)
    X["stop_frac"] = X["stop_seq"] / X["n_stops"]
    X["route_frac"] = (X["distance_km"] / X["route_km"].replace(0, np.nan)).fillna(0)
    X["sch_hour"] = (X["sch_min"].fillna(0) // 60).astype(int)
    X["day_of_week"] = run_date.weekday()
    X["is_weekend"] = int(run_date.weekday() >= 5)
    g = X.groupby("train")
    X["km_since_prev"] = (X["distance_km"] - g["distance_km"].shift(1)).fillna(0).clip(lower=0)
    X["sch_run_min"] = ((X["sch_min"] - g["sch_dep_min"].shift(1)) % 1440).fillna(0)
    X["sched_speed"] = (X["km_since_prev"] / (X["sch_run_min"].replace(0, np.nan) / 60)) \
        .clip(upper=160).fillna(0)
    X = X.merge(T["cong"], on=["station", "sch_hour"], how="left") \
         .merge(T["ctx"], on="station", how="left")
    X[["trains_same_hour", "station_daily_trains", "degree", "section_trains", "is_hub"]] = \
        X[["trains_same_hour", "station_daily_trains", "degree", "section_trains", "is_hub"]].fillna(0)
    X["rain_mm"] = 0.0
    if HAS_RAIN:
        if rain_choice is None:
            fc = forecast_rain(tuple(X["station"].unique()), run_date)
            X["rain_mm"] = X["station"].map(fc).astype(float) if fc else np.nan
        else:
            X["rain_mm"] = rain_choice
    return X


def predict(model, X, features):
    return models[model].predict(xgb.DMatrix(X[features].astype(float), feature_names=features))


def contributions(model, X_row, features):
    c = models[model].predict(xgb.DMatrix(X_row[features].astype(float), feature_names=features),
                              pred_contribs=True)[0]
    s = pd.Series(c[:-1], index=[FEATURE_LABELS.get(f, f) for f in features])
    return s.reindex(s.abs().sort_values(ascending=False).index)[:8], c[-1]


def plan_predict(X):
    X["pred"] = predict("plan", X, PLAN_F).clip(0, 600)
    q = predict("plan_quantile", X, PLAN_F).reshape(len(X), -1).clip(0, 600)
    X["lo"], X["hi"] = q.min(axis=1), q.max(axis=1)
    X["lo"] = np.minimum(X["lo"], X["pred"])
    X["hi"] = np.maximum(X["hi"], X["pred"])
    return X


def live_range(pred, km_ahead):
    i = np.clip(np.searchsorted(IV["live_km_bins"], km_ahead, side="left") - 1,
                0, len(IV["live_err_q10"]) - 1)
    return max(0.0, pred + IV["live_err_q10"][i]), max(pred, pred + IV["live_err_q90"][i])


def band_of(m):
    return BANDS[0] if m <= 15 else BANDS[1] if m <= 60 else BANDS[2]


def fmt_dur(m):
    return f"{int(m // 60)}h {int(m % 60):02d}m"


def rain_selector(key):
    if not HAS_RAIN:
        return None
    lab = st.selectbox("Rain along the route", list(RAIN_OPTIONS), key=key,
                       help="Auto uses the free Open-Meteo forecast (up to 16 days ahead).")
    return RAIN_OPTIONS[lab]


# ================================================================ page 1: predictor
def page_predictor():
    st.sidebar.subheader("Journey")
    trains = routes.drop_duplicates("train")[["train", "train_name", "train_type"]]
    trains["label"] = trains["train"].astype(str).str.zfill(5) + " – " + trains["train_name"]
    default = int((trains["train"] == 12301).values.argmax())
    label = st.sidebar.selectbox("Train", trains["label"].tolist(), index=default)
    train_no = int(label.split(" – ")[0])
    run_date = st.sidebar.date_input("Journey date", value=date.today())
    with st.sidebar:
        rain_choice = rain_selector("rain_pred")
    mode = st.sidebar.radio("Situation", ["Before departure (planning)", "Train is running (live)"])

    route = routes[routes["train"] == train_no]
    X = build_features(route, run_date, rain_choice)
    if HAS_RAIN and rain_choice is None and X["rain_mm"].isna().all():
        st.sidebar.caption("Forecast not available for this date – rain treated as unknown.")

    if mode.startswith("Before"):
        X = plan_predict(X)
        X.loc[0, ["pred", "lo", "hi"]] = 0
        model_used, feats, start = "plan", PLAN_F, 0
    else:
        labels = (X["station"] + " – " + X["station_name"]).tolist()
        start = st.sidebar.selectbox("Last station passed", range(len(X) - 1),
                                     format_func=lambda i: labels[i])
        cur = st.sidebar.number_input("Delay at that station (min)", 0, 600, 20, step=5)
        X["origin_dep_delay"] = st.sidebar.number_input(
            "Delay at departure from origin (min)", 0, 600, int(min(cur, 15)), step=5)
        X[["pred", "lo", "hi"]] = np.nan
        X.loc[start, ["pred", "lo", "hi"]] = cur
        prev, km0 = float(cur), X.loc[start, "distance_km"]
        for i in range(start + 1, len(X)):          # roll forward stop by stop
            X.loc[i, "prev_delay"] = prev
            prev = float(np.clip(prev + predict("live", X.loc[[i]], LIVE_F)[0], 0, 600))
            X.loc[i, "pred"] = prev
            X.loc[i, ["lo", "hi"]] = live_range(prev, X.loc[i, "distance_km"] - km0)
        model_used, feats = "live", LIVE_F

    info = trains[trains["train"] == train_no].iloc[0]
    st.title(f"{info['train_name']} ({train_no:05d})")
    st.caption(f"{info['train_type']} · {X['station'].iloc[0]} → {X['station'].iloc[-1]} · "
               f"{X['route_km'].iloc[0]:.0f} km · {len(X)} stops · {run_date:%A %d %b %Y}")

    future = X.iloc[start + 1:]
    opts = (future["station"] + " – " + future["station_name"]).tolist()
    pick = st.selectbox("Your station", range(len(future)), index=len(future) - 1,
                        format_func=lambda i: opts[i])
    row = future.iloc[[pick]]
    pred, lo, hi = (float(row[c].iloc[0]) for c in ["pred", "lo", "hi"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted arrival delay", f"{pred:.0f} min")
    c2.metric("Likely range (80%)", f"{lo:.0f} – {hi:.0f} min")
    c3.metric("Scheduled arrival", str(row["arrivalTime"].iloc[0]))
    c4.metric("Delay band", band_of(pred).split(" (")[0])
    cover = IV["plan_coverage_p10_p90"] if model_used == "plan" else IV["live_coverage_p10_p90"]
    st.caption(f"The actual delay fell inside this kind of range for {cover:.0%} of stops in "
               f"the test week. "
               + ("Before departure the centre value is the *typical* delay; switch to "
                  "'Train is running' for live updates." if model_used == "plan" else
                  "The range widens the further ahead the station is."))

    if model_used == "live" and pick == 0:
        probs = predict("band", row, LIVE_F)[0]
        st.write("**Next-stop delay band probabilities**")
        st.bar_chart(pd.Series(probs, index=BANDS), horizontal=True, height=160)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Expected delay along the route")
        P = X[X["pred"].notna()]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pd.concat([P["distance_km"], P["distance_km"][::-1]]),
                                 y=pd.concat([P["hi"], P["lo"][::-1]]), fill="toself", mode="lines",
                                 fillcolor="rgba(31,111,235,0.15)", line=dict(width=0),
                                 hoverinfo="skip", name="80% range"))
        fig.add_trace(go.Scatter(x=P["distance_km"], y=P["pred"], mode="lines+markers",
                                 text=P["station"] + " – " + P["station_name"],
                                 customdata=np.c_[P["lo"], P["hi"]],
                                 hovertemplate="%{text}<br>%{x:.0f} km<br>%{y:.0f} min late "
                                               "(%{customdata[0]:.0f}–%{customdata[1]:.0f})<extra></extra>",
                                 line=dict(color="#1f6feb"), name="Predicted"))
        fig.add_hline(y=15, line_dash="dot", line_color="green",
                      annotation_text="on-time limit (15 min)", annotation_position="top left")
        fig.update_layout(xaxis_title="Distance from origin (km)",
                          yaxis_title="Arrival delay (min)", height=380, showlegend=False,
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Why this prediction?")
        contrib, base = contributions(model_used, row, feats)
        what = "delay gained since previous stop" if model_used == "live" else "arrival delay"
        st.caption(f"Feature contributions (SHAP, minutes) to the predicted {what}. "
                   f"Baseline: {base:.1f} min.")
        cf = pd.DataFrame({"feature": contrib.index, "minutes": contrib.values})[::-1]
        figc = px.bar(cf, x="minutes", y="feature", orientation="h", color=cf["minutes"] > 0,
                      color_discrete_map={True: "#d1242f", False: "#1a7f37"})
        figc.update_layout(showlegend=False, height=380, margin=dict(l=10, r=10, t=10, b=10),
                           yaxis_title=None)
        st.plotly_chart(figc, width="stretch")

    st.subheader("Station context")
    ctx = row[["trains_same_hour", "station_daily_trains", "degree", "is_hub"]].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Trains here in this hour", f"{ctx['trains_same_hour']:.1f}")
    k2.metric("Trains per day", f"{ctx['station_daily_trains']:.0f}")
    k3.metric("Network connections", f"{ctx['degree']:.0f}" + (" (hub)" if ctx["is_hub"] else ""))
    rel = T["rel"].query("train == @train_no and station == @row.station.iloc[0]")
    k4.metric("On time here in Sep 2024", f"{rel['on_time_pct'].iloc[0]:.0f}%" if len(rel) else "–")

    if coords is not None:
        m = X.merge(coords, on="station", how="inner").dropna(subset=["pred"])
        if len(m) > 1:
            st.subheader("Route map (colour = predicted delay)")
            figm = px.scatter_map(m, lat="lat", lon="lon", color="pred", hover_name="station_name",
                                  hover_data={"pred": ":.0f", "lat": False, "lon": False},
                                  color_continuous_scale="RdYlGn_r", range_color=(0, 120),
                                  center={"lat": m["lat"].mean(), "lon": m["lon"].mean()},
                                  zoom=4.2, height=450, labels={"pred": "Delay (min)"})
            figm.add_trace(go.Scattermap(lat=m["lat"], lon=m["lon"], mode="lines",
                                         line=dict(color="grey", width=2), hoverinfo="skip",
                                         showlegend=False))
            figm.update_traces(marker=dict(size=10), selector=dict(mode="markers"))
            figm.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(figm, width="stretch")

    with st.expander("Stop-by-stop table"):
        cols = ["stop_seq", "station", "station_name", "zone", "distance_km", "arrivalTime",
                "pred", "lo", "hi", "trains_same_hour"] + (["rain_mm"] if HAS_RAIN else [])
        st.dataframe(X[cols].rename(columns={"pred": "pred_delay_min", "lo": "range_low",
                                             "hi": "range_high"}).round(1),
                     hide_index=True, width="stretch")


# ================================================================ page 2: trip planner
def page_planner():
    st.title("Which train should I take?")
    st.caption("All trains between two stations, ranked by predicted delay and by how often "
               "they arrived on time in September 2024.")
    stations = routes.drop_duplicates("station")
    stations = stations.assign(label=stations["station"] + " – " + stations["station_name"])
    busy = T["ctx"].set_index("station")["station_daily_trains"]
    stations = stations.assign(busy=stations["station"].map(busy).fillna(0)) \
        .sort_values("busy", ascending=False)
    lab = stations["label"].tolist()
    c1, c2, c3 = st.columns([2, 2, 1])
    a = c1.selectbox("From", lab, index=lab.index(next(l for l in lab if l.startswith("NDLS "))))
    b = c2.selectbox("To", lab, index=lab.index(next(l for l in lab if l.startswith("CNB "))))
    run_date = c3.date_input("Date", value=date.today(), key="plan_date")
    rain_choice = rain_selector("rain_trip")
    sa, sb = a.split(" – ")[0], b.split(" – ")[0]
    if sa == sb:
        st.info("Pick two different stations.")
        return

    ra = routes[routes["station"] == sa][["train", "stop_seq"]]
    rb = routes[routes["station"] == sb][["train", "stop_seq"]]
    pairs = ra.merge(rb, on="train", suffixes=("_a", "_b")).query("stop_seq_a < stop_seq_b")
    if pairs.empty:
        st.warning("No direct train between these stations in the data.")
        return

    sub = routes[routes["train"].isin(pairs["train"])]
    X = plan_predict(build_features(sub, run_date, rain_choice))
    X["leg"] = ((X["sch_min"] - X.groupby("train")["sch_dep_min"].shift(1)) % 1440).fillna(0)
    X["halt"] = ((X["sch_dep_min"] - X["sch_min"]) % 1440).fillna(0)
    X = X.merge(pairs, on="train")
    rows = []
    for t, g in X.groupby("train"):
        sa_seq, sb_seq = g["stop_seq_a"].iloc[0], g["stop_seq_b"].iloc[0]
        A = g[g["stop_seq"] == sa_seq].iloc[0]
        B = g[g["stop_seq"] == sb_seq].iloc[0]
        inside = g[(g["stop_seq"] > sa_seq) & (g["stop_seq"] <= sb_seq)]
        mins = inside["leg"].sum() + inside["halt"].iloc[:-1].sum()
        rows.append({"train": t, "name": A["train_name"], "type": A["train_type"],
                     "departs": A["departureTime"], "arrives": B["arrivalTime"],
                     "journey": fmt_dur(mins), "journey_min": mins,
                     "km": B["distance_km"] - A["distance_km"],
                     "pred": B["pred"], "lo": B["lo"], "hi": B["hi"]})
    res = pd.DataFrame(rows)
    res = res.merge(T["rel"].rename(columns={"station": "st"}).query("st == @sb")
                    .drop(columns="st"), on="train", how="left")
    res = res.merge(T["days"], on="train", how="left")
    res["runs_that_day"] = res["run_days"].astype(str).str.contains(str(run_date.weekday()))
    only = st.toggle("Only trains that ran on this weekday in Sep 2024", value=True)
    if only:
        res = res[res["runs_that_day"]]
    sort = st.radio("Sort by", ["Most reliable", "Lowest predicted delay", "Shortest journey",
                                "Departure time"], horizontal=True)
    key = {"Most reliable": ("on_time_pct", False), "Lowest predicted delay": ("pred", True),
           "Shortest journey": ("journey_min", True), "Departure time": ("departs", True)}[sort]
    if key[0] == "departs":
        res = res.assign(_t=pd.to_datetime(res["departs"], format="%I:%M %p")) \
            .sort_values("_t").drop(columns="_t")
    else:
        res = res.sort_values(key[0], ascending=key[1])

    st.write(f"**{len(res)} trains** from {NAMES.get(sa, sa)} to {NAMES.get(sb, sb)} "
             f"on {run_date:%A %d %b}")
    res["predicted"] = res.apply(lambda r: f"{r.pred:.0f} min ({r.lo:.0f}–{r.hi:.0f})", axis=1)
    st.dataframe(
        res[["train", "name", "type", "departs", "arrives", "journey", "km", "predicted",
             "on_time_pct", "median_delay", "p90_delay", "runs"]],
        hide_index=True, width="stretch",
        column_config={
            "train": st.column_config.NumberColumn("Train", format="%05d"),
            "km": st.column_config.NumberColumn("Km", format="%.0f"),
            "predicted": "Predicted delay at destination",
            "on_time_pct": st.column_config.ProgressColumn("On time (Sep)", format="%.0f%%",
                                                           min_value=0, max_value=100),
            "median_delay": st.column_config.NumberColumn("Median delay", format="%.0f min"),
            "p90_delay": st.column_config.NumberColumn("Bad-day delay (P90)", format="%.0f min"),
            "runs": st.column_config.NumberColumn("Runs observed")})
    if len(res):
        best = res.sort_values(["on_time_pct", "pred"], ascending=[False, True]).iloc[0]
        st.success(f"Most dependable: **{best['train']:05d} {best['name']}**, departs "
                   f"{best['departs']}, on time {best['on_time_pct']:.0f}% of runs in Sep 2024.")


# ================================================================ page 3: hotspots
def page_hotspots():
    st.title("Delay hotspots")
    st.caption("Where trains *gain* delay: extra minutes of delay picked up on the approach to "
               "a station, compared with the previous stop (all of Sep 2024).")
    seg, stn = T["hot_seg"].copy(), T["hot_stn"].copy()
    zones = sorted(z for z in stn["zone"].dropna().unique() if z != "UNK")
    pick = st.multiselect("Zones", zones, placeholder="All zones")
    if pick:
        seg, stn = seg[seg["zone"].isin(pick)], stn[stn["zone"].isin(pick)]
    n = st.slider("How many to show", 10, 50, 15)

    top = stn.head(n)
    k1, k2, k3 = st.columns(3)
    k1.metric("Stations analysed", f"{len(stn):,}")
    k2.metric("Delay added per day at top station", f"{top['gain_min_per_day'].iloc[0]:,.0f} min"
              if len(top) else "–")
    k3.metric(f"Share of all added delay in top {n}",
              f"{top['gain_min_per_day'].sum() / max(stn['gain_min_per_day'].sum(), 1):.0%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Stations")
        t = top.assign(label=top["station"] + " – " + top["station_name"].fillna(""))[::-1]
        fig = px.bar(t, x="gain_min_per_day", y="label", orientation="h", color="zone",
                     hover_data={"mean_gain": ":.1f", "on_time_pct": ":.0f", "runs": True},
                     labels={"gain_min_per_day": "Delay added per day (train-minutes)",
                             "label": ""}, height=30 * n + 120)
        fig.update_yaxes(categoryorder="array", categoryarray=t["label"].tolist())
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Track sections (previous stop → station)")
        s = seg.head(n).copy()
        s["section"] = s["prev_station"].map(NAMES).fillna(s["prev_station"]) + " → " + \
            s["station"].map(NAMES).fillna(s["station"])
        st.dataframe(s[["section", "zone", "km", "runs", "mean_gain", "share_runs_losing_10",
                        "gain_min_per_day"]], hide_index=True, width="stretch",
                     height=30 * n + 120,
                     column_config={
                         "km": st.column_config.NumberColumn("Km", format="%.0f"),
                         "mean_gain": st.column_config.NumberColumn("Avg gained",
                                                                    format="%.1f min"),
                         "share_runs_losing_10": st.column_config.ProgressColumn(
                             "Runs losing ≥10 min", format="%.0f%%", min_value=0, max_value=100),
                         "gain_min_per_day": st.column_config.NumberColumn(
                             "Added per day", format="%.0f min")})

    if coords is not None:
        st.subheader("Map")
        m = stn.head(200).merge(coords, on="station")
        figm = px.scatter_map(m, lat="lat", lon="lon", size="gain_min_per_day", color="mean_gain",
                              hover_name="station_name", color_continuous_scale="Reds",
                              size_max=30, zoom=3.8, height=520,
                              center={"lat": 22.5, "lon": 80.0},
                              labels={"mean_gain": "Avg gained (min)"})
        figm.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(figm, width="stretch")
    st.caption("Recommendation lens: sections that add many minutes per day are candidates for "
               "timetable padding review, platform/line capacity work or maintenance-block "
               "rescheduling.")


# ================================================================ page 4: performance
def page_models():
    st.title("Model performance")
    st.caption("Test week 24–30 Sep 2024, never seen in training.")
    res = pd.DataFrame(meta["regression"]).T.sort_values("MAE")
    st.dataframe(res, width="stretch")
    st.caption("MAE / RMSE in minutes. 'Live' models know the delay at the previous stop. "
               "'Without context features' = same model with no congestion, network or "
               "timetable-slack features.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Planning range coverage (target 80%)", f"{IV['plan_coverage_p10_p90']:.1%}")
    c2.metric("Live range coverage (target 80%)", f"{IV['live_coverage_p10_p90']:.1%}")
    cls = meta["classification"]
    c3.metric("Delay-band accuracy", f"{cls['accuracy']:.1%}",
              help=f"Macro F1 = {cls['macro_F1']:.3f}")

    a, b = st.columns(2)
    with a:
        st.write("**Live forecast error grows with distance ahead**")
        bins = IV["live_km_bins"]
        lab = [f"{bins[i]}–{bins[i + 1]}" for i in range(len(bins) - 1)]
        st.plotly_chart(px.bar(x=lab, y=IV["live_mae_by_km"],
                               labels={"x": "Km ahead of last known station", "y": "MAE (min)"},
                               height=360), width="stretch")
    with b:
        st.write("**Live model – feature importance**")
        imp = pd.Series(meta["feature_importance_live"]).rename(index=FEATURE_LABELS)
        st.plotly_chart(px.bar(imp.sort_values(), orientation="h", height=360,
                               labels={"value": "importance", "index": ""})
                        .update_layout(showlegend=False), width="stretch")
    a, b = st.columns(2)
    with a:
        cm = pd.DataFrame(cls["confusion_matrix"], index=cls["labels"], columns=cls["labels"])
        st.write("**Delay-band confusion matrix**")
        st.plotly_chart(px.imshow(cm, text_auto=",", color_continuous_scale="Blues",
                                  labels=dict(x="Predicted", y="Actual")), width="stretch")
    with b:
        st.write("**Mean arrival delay by zone (Sep 2024)**")
        z = pd.DataFrame(meta["zone_stats"]).query("zone != 'UNK'").sort_values("mean")
        st.plotly_chart(px.bar(z, x="mean", y="zone", orientation="h", height=460,
                               labels={"mean": "Mean delay (min)", "zone": ""}), width="stretch")


# ================================================================ page 5: about
def page_about():
    st.title("About this project")
    rain_line = ("Daily rainfall per station from the Open-Meteo archive (training) and "
                 "forecast (app)." if HAS_RAIN else
                 "Rainfall: supported by the code; this build was trained without it.")
    st.markdown(f"""
**Problem.** Predict how late an Indian Railways train will arrive at each station, before
departure (planning) and while it is running (live), with an 80% likely range.

**Data.** RSTGCN dataset: stop-level running status for 3,892 trains and 4,700+ stations,
September 2024 (Chowdhury et al., *IEEE T-ITS*, 2026;
[GitHub](https://github.com/KoyenaChowdhury/RSTGCN)). Station coordinates: datameet/railways (CC0).
{rain_line}

**Features.** Train/station history (target encoding), zone, train type, route position,
time and day; **congestion** (trains scheduled at the station in the same hour, trains per day);
**network** (connected stations, traffic on adjoining sections, hub flag); timetable slack
(scheduled run time and speed from the previous stop).

**Models.** XGBoost with absolute-error loss. The live model predicts delay gained since the
previous stop and rolls forward. Ranges: quantile regression (planning) and back-tested error
quantiles by distance ahead (live). Explanations: XGBoost SHAP values.

**Limitations.**
- One month of data (monsoon); fog-season delays (Dec–Feb) are not represented.
- No maintenance-block, crew or rake-link data; causes of delay are not observed.
- Early arrivals are recorded as 0; delays are capped at 600 min for training.
- Before departure, accuracy is low (R² ≈ 0.19): live data carries most of the signal.

**Privacy & ethics.** Train-level data only, with no personal data. Predictions are decision
support, not official NTES information. Zones with chronically high delays need investment,
not lower expectations.
""")


nav = st.navigation([
    st.Page(page_predictor, title="Delay predictor", icon="🚆", default=True),
    st.Page(page_planner, title="Which train?", icon="🧭", url_path="planner"),
    st.Page(page_hotspots, title="Delay hotspots", icon="🔥", url_path="hotspots"),
    st.Page(page_models, title="Model performance", icon="📊", url_path="models"),
    st.Page(page_about, title="About & ethics", icon="ℹ️", url_path="about"),
])
st.sidebar.caption("Indian Railways · XGBoost · trained on Sep 2024 running data")
nav.run()
