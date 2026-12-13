"""
Step 2 - Train and compare delay models.

Models
  * planning model - before the journey: train/station history, zone, train type, route
                     position, timetable, station congestion, network connections, (rain)
  * live model     - during the journey: adds delay at the previous stop and at the origin.
                     It predicts the delay GAINED since the previous stop (increment);
                     predicted arrival delay = previous-stop delay + predicted increment,
                     rolled forward stop by stop.
  * delay range    - planning: XGBoost quantile regression (P10 / P90)
                     live: empirical P10 / P90 of roll-forward errors on the test week,
                     by distance ahead (a simple, calibrated prediction interval)
  * delay band     - XGBoost classifier: On time / Moderate / Severe

Split is by DATE (train: 1-23 Sep 2024, test: 24-30 Sep 2024).

Run:  python src/train_model.py            (full, ~6 min on 2 CPUs)
      python src/train_model.py --quick    (fast test run, ~1 min)
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
SPLIT_DATE = "2024-09-24"
SEED = 42

BASE_PLAN = ["train_te", "station_te", "train_station_te", "zone_code", "type_code",
             "stop_seq", "stop_frac", "route_frac", "distance_km",
             "sch_hour", "day_of_week", "is_weekend"]
CONTEXT = ["trains_same_hour", "station_daily_trains",          # 4. congestion
           "degree", "section_trains", "is_hub",                  # 5. network / junction
           "km_since_prev", "sch_run_min", "sched_speed"]         # timetable slack
LIVE_EXTRA = ["prev_delay", "origin_dep_delay", "ts_inc_te"]
BANDS = ["On time (<=15 min)", "Moderate (15-60)", "Severe (>60)"]
KM_BINS = [0, 50, 100, 200, 400, 800, 1500, 5000]


def target_encode(train_df, key, name, smoothing=20):
    """Smoothed mean delay per key, computed on TRAINING dates only."""
    gm = train_df["target"].mean()
    s = train_df.groupby(key)["target"].agg(["mean", "count"])
    s[name] = (s["mean"] * s["count"] + gm * smoothing) / (s["count"] + smoothing)
    return s[[name]].reset_index(), gm


def add_features(df, enc, gm, cats):
    for key, table, name in enc:
        df = df.merge(table, on=key, how="left")
        df[name] = df[name].fillna(0 if name == "ts_inc_te" else gm)
    df["zone_code"] = df["zone"].map(cats["zone"]).fillna(-1).astype(int)
    df["type_code"] = df["train_type"].map(cats["train_type"]).fillna(-1).astype(int)
    return df


def reg_metrics(y, p):
    return {"MAE": round(mean_absolute_error(y, p), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 2),
            "R2": round(r2_score(y, p), 3)}


def rollout_errors(model, te, feats, n_runs=6000, seed=SEED):
    """Back-test the live roll-forward on the test week.
    For a random sample of runs, start from a random stop with its ACTUAL delay and
    predict every later stop recursively. Returns one row per (run, later stop)."""
    rng = np.random.default_rng(seed)
    te = te.sort_values(["train", "date", "stop_seq"]).reset_index(drop=True)
    te["run"] = te.groupby(["train", "date"]).ngroup()
    te["pos"] = te.groupby("run").cumcount()
    size = te.groupby("run")["pos"].max()
    runs = rng.choice(size[size >= 2].index, size=min(n_runs, (size >= 2).sum()), replace=False)
    start = pd.Series(rng.integers(0, size.loc[runs].values), index=runs)   # start < last pos
    sub = te[te["run"].isin(runs)].copy()
    sub["start"] = sub["run"].map(start)
    sub = sub[sub["pos"] >= sub["start"]].copy()
    sub["k"] = sub["pos"] - sub["start"]
    first = sub[sub["k"] == 0].set_index("run")
    sub["km_ahead"] = sub["distance_km"] - sub["run"].map(first["distance_km"])
    cur = first["target"].copy()                       # known delay at the start stop
    out = []
    for k in range(1, int(sub["k"].max()) + 1):
        step = sub[sub["k"] == k].copy()
        if step.empty:
            break
        step["prev_delay"] = step["run"].map(cur).values
        pred = (step["prev_delay"] + model.predict(step[feats])).clip(0, 600)
        cur = pd.Series(pred.values, index=step["run"].values)
        out.append(pd.DataFrame({"run": step["run"].values, "km_ahead": step["km_ahead"].values,
                                 "pred": pred.values, "actual": step["target"].values}))
    return pd.concat(out, ignore_index=True)


def main(quick=False):
    df = pd.read_parquet(ROOT / "data" / "processed" / "stops.parquet")
    has_rain = "rain_mm" in df.columns and df["rain_mm"].notna().mean() > 0.5
    plan_f = BASE_PLAN + CONTEXT + (["rain_mm"] if has_rain else [])
    live_f = plan_f + LIVE_EXTRA
    print("Rain feature:", "YES" if has_rain else "no (rain.csv not available)")

    tr = df[df["date"] < SPLIT_DATE].copy()
    te = df[df["date"] >= SPLIT_DATE].copy()
    print(f"Train rows {len(tr):,} | Test rows {len(te):,}")

    enc_t, gm = target_encode(tr, ["train"], "train_te")
    enc_s, _ = target_encode(tr, ["station"], "station_te")
    enc_ts, _ = target_encode(tr, ["train", "station"], "train_station_te")
    tr["inc"] = tr["target"] - tr["prev_delay"]
    gi = tr.groupby(["train", "station"])["inc"].agg(["mean", "count"])
    gi["ts_inc_te"] = gi["mean"] * gi["count"] / (gi["count"] + 20)
    enc_inc = gi[["ts_inc_te"]].reset_index()
    enc = [(["train"], enc_t, "train_te"), (["station"], enc_s, "station_te"),
           (["train", "station"], enc_ts, "train_station_te"),
           (["train", "station"], enc_inc, "ts_inc_te")]
    cats = {"zone": {z: i for i, z in enumerate(sorted(df["zone"].unique()))},
            "train_type": {t: i for i, t in enumerate(sorted(df["train_type"].unique()))}}
    tr = add_features(tr, enc, gm, cats)
    te = add_features(te, enc, gm, cats)

    results = {}
    y_tr, y_te = tr["target"], te["target"]
    inc_tr = tr["target"] - tr["prev_delay"]

    def live_pred(model, X, feats):
        return (X["prev_delay"] + model.predict(X[feats])).clip(0, 600)

    results["Naive: historical mean (train x station)"] = reg_metrics(y_te, te["train_station_te"])
    results["Naive: same as previous stop"] = reg_metrics(y_te, te["prev_delay"])

    sample = tr.sample(min(50_000 if quick else 300_000, len(tr)), random_state=SEED)
    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge (alpha=10)": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "Lasso (alpha=0.1)": make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=5000)),
        "Random Forest": RandomForestRegressor(n_estimators=20 if quick else 100, max_depth=14, min_samples_leaf=20,
                                               n_jobs=-1, random_state=SEED),
    }
    for name, m in models.items():
        t0 = time.time()
        m.fit(sample[live_f], sample["target"] - sample["prev_delay"])
        results[name + " (live)"] = reg_metrics(y_te, live_pred(m, te, live_f))
        print(f"  {name:<20} {time.time() - t0:4.0f}s -> {results[name + ' (live)']}")

    xgb_params = dict(n_estimators=60 if quick else 400, max_depth=8, learning_rate=0.08, subsample=0.8,
                      colsample_bytree=0.8, min_child_weight=10, tree_method="hist",
                      n_jobs=-1, random_state=SEED)

    # Ablation: same XGBoost WITHOUT the new context features (shows what they add)
    base_live_f = BASE_PLAN + LIVE_EXTRA
    m0 = XGBRegressor(objective="reg:absoluteerror", **xgb_params).fit(tr[base_live_f], inc_tr)
    results["XGBoost (live) - without context features"] = \
        reg_metrics(y_te, live_pred(m0, te, base_live_f))
    m0p = XGBRegressor(objective="reg:absoluteerror", **xgb_params).fit(tr[BASE_PLAN], y_tr)
    results["XGBoost (planning) - without context features"] = \
        reg_metrics(y_te, m0p.predict(te[BASE_PLAN]).clip(0, 600))
    del m0, m0p

    live = XGBRegressor(objective="reg:absoluteerror", **xgb_params).fit(tr[live_f], inc_tr)
    results["XGBoost (live)"] = reg_metrics(y_te, live_pred(live, te, live_f))
    plan = XGBRegressor(objective="reg:absoluteerror", **xgb_params).fit(tr[plan_f], y_tr)
    results["XGBoost (planning)"] = reg_metrics(y_te, plan.predict(te[plan_f]).clip(0, 600))
    print("  XGBoost live    ->", results["XGBoost (live)"])
    print("  XGBoost planning->", results["XGBoost (planning)"])

    # ---- 1. Delay range -------------------------------------------------
    # planning: quantile regression, one model with two outputs (P10, P90)
    qplan = XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array([0.1, 0.9]),
                         **{**xgb_params, "n_estimators": 60 if quick else 300, "max_depth": 7}) \
        .fit(tr[plan_f], y_tr)
    q = np.clip(qplan.predict(te[plan_f]), 0, 600)
    lo, hi = np.minimum(q[:, 0], q[:, 1]), np.maximum(q[:, 0], q[:, 1])
    plan_cov = float(((y_te >= lo) & (y_te <= hi)).mean())
    print(f"  Planning P10-P90 coverage: {plan_cov:.1%} | median width {np.median(hi - lo):.0f} min")

    # live: back-test the roll-forward, learn error quantiles by km ahead on half of
    # the sampled runs, check coverage on the other half
    bt = rollout_errors(live, te, live_f)
    bt["err"] = bt["actual"] - bt["pred"]
    bt["bin"] = pd.cut(bt["km_ahead"], KM_BINS, include_lowest=True)
    calib = bt["run"] % 2 == 0
    qs = bt[calib].groupby("bin", observed=False)["err"].quantile([0.1, 0.9]).unstack()
    qs = qs.ffill().fillna(0)
    chk = bt[~calib].join(qs, on="bin")
    lo_l = (chk["pred"] + chk[0.1]).clip(lower=0)
    hi_l = chk["pred"] + chk[0.9]
    live_cov = float(((chk["actual"] >= lo_l) & (chk["actual"] <= hi_l)).mean())
    rb = bt.groupby("bin", observed=False).apply(
        lambda g: mean_absolute_error(g["actual"], g["pred"]) if len(g) else np.nan,
        include_groups=False)
    print(f"  Live P10-P90 coverage (held-out runs): {live_cov:.1%}")
    print("  Roll-forward MAE by km ahead:", rb.round(1).to_dict())
    # final quantiles from all back-test rows
    qs = bt.groupby("bin", observed=False)["err"].quantile([0.1, 0.9]).unstack().ffill().fillna(0)

    # ---- Delay-band classifier ------------------------------------------
    band_map = {b: i for i, b in enumerate(BANDS)}
    yc_tr = tr["delay_band"].astype(str).map(band_map)
    yc_te = te["delay_band"].astype(str).map(band_map)
    clf = XGBClassifier(**{**xgb_params, "n_estimators": 60 if quick else 200, "max_depth": 6},
                        objective="multi:softprob", num_class=3).fit(tr[live_f], yc_tr)
    pc = clf.predict(te[live_f])
    cls = {"accuracy": round(accuracy_score(yc_te, pc), 3),
           "macro_F1": round(f1_score(yc_te, pc, average="macro"), 3),
           "confusion_matrix": confusion_matrix(yc_te, pc).tolist(), "labels": BANDS}
    print("  Band classifier ->", cls["accuracy"], cls["macro_F1"])

    # ---- Save artifacts --------------------------------------------------
    ART.mkdir(exist_ok=True)
    # compact binary (UBJSON) + gzip keeps every model file under ~2 MB for GitHub
    for name, m in [("live", live), ("plan", plan), ("plan_quantile", qplan), ("band", clf)]:
        raw = m.get_booster().save_raw("ubj")
        (ART / f"model_{name}.ubj.gz").write_bytes(gzip.compress(bytes(raw), 9))
    enc_t.to_csv(ART / "encodings_train.csv.gz", index=False)
    enc_s.to_csv(ART / "encodings_station.csv.gz", index=False)
    enc_ts.merge(enc_inc, on=["train", "station"], how="left").fillna({"ts_inc_te": 0}) \
        .to_csv(ART / "encodings_train_station.csv.gz", index=False)

    imp = pd.Series(live.feature_importances_, index=live_f).sort_values(ascending=False)
    imp_p = pd.Series(plan.feature_importances_, index=plan_f).sort_values(ascending=False)
    zone_stats = df.groupby("zone")["arr_delay"].agg(["mean", "median", "count"]).round(1)
    meta = {
        "split_date": SPLIT_DATE, "global_mean": round(float(gm), 3),
        "train_rows": len(tr), "test_rows": len(te), "has_rain": bool(has_rain),
        "plan_features": plan_f, "live_features": live_f,
        "categories": cats, "bands": BANDS,
        "regression": results, "classification": cls,
        "intervals": {
            "plan_coverage_p10_p90": round(plan_cov, 3),
            "live_coverage_p10_p90": round(live_cov, 3),
            "live_km_bins": KM_BINS,
            "live_err_q10": qs[0.1].round(2).tolist(),
            "live_err_q90": qs[0.9].round(2).tolist(),
            "live_mae_by_km": [None if pd.isna(v) else round(float(v), 2) for v in rb.values],
        },
        "feature_importance_live": imp.round(4).to_dict(),
        "feature_importance_plan": imp_p.round(4).to_dict(),
        "zone_stats": zone_stats.reset_index().to_dict(orient="records"),
        "hourly_mean": df.groupby("sch_hour")["arr_delay"].mean().round(1).to_dict(),
        "weekday_mean": df.groupby("day_of_week")["arr_delay"].mean().round(1).to_dict(),
    }
    json.dump(meta, open(ART / "metrics.json", "w"), indent=2, default=str)
    print("\nModel comparison on test week (24-30 Sep 2024):")
    print(pd.DataFrame(results).T.sort_values("MAE").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small models for a fast test run")
    main(ap.parse_args().quick)
