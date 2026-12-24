from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score

ALERT_FEATURES_IN = Path("data/features_alert.parquet")
WINDOW_FEATURES_IN = Path("data/features_window.parquet")
RESULTS_DIR = Path("results/stage5")

RANDOM_STATE = 42
ALERT_CAT = ["short", "stage", "source_ids", "suricata_category", "host_norm"]
ALERT_NUM = ["hour_sin", "hour_cos"]
WINDOW_FEATURES = ["alert_count", "distinct_codes", "distinct_hosts", "distinct_stages", "code_entropy",
                   "alerts_wazuh", "alerts_suricata", "alerts_aminer", "time_span_s", "burst_fraction"]
RF_WINDOW = dict(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                 n_jobs=-1, random_state=RANDOM_STATE)
RF_ALERT = dict(n_estimators=200, min_samples_leaf=5, max_samples=0.3, class_weight="balanced",
                n_jobs=-1, random_state=RANDOM_STATE)
# Inner folds are only used to choose thresholds, so they use fewer trees to save time
RF_ALERT_INNER = {**RF_ALERT, "n_estimators": 100}
RF_WINDOW_INNER = {**RF_WINDOW, "n_estimators": 150}
AGGREGATIONS = ["max", "mean", "top10_mean", "frac_over_half"]


def aggregate(window_ids, p):
    """Turn alert probabilities into window scores in four different ways."""
    s = pd.DataFrame({"w": window_ids, "p": p})
    g = s.groupby("w")["p"]
    top10 = s.sort_values("p", ascending=False).groupby("w").head(10).groupby("w")["p"].mean()
    return pd.DataFrame({"max": g.max(), "mean": g.mean(), "top10_mean": top10,
                         "frac_over_half": g.apply(lambda x: (x >= 0.5).mean())})


def best_threshold(y, score):
    """Threshold that maximises macro-F1 on the given (training-fold) scores."""
    cands = np.unique(np.quantile(score, np.linspace(0, 1, 401)))
    best_t, best_f = 0.5, -1.0
    for t in cands:
        f = f1_score(y, (score >= t).astype(int), average="macro", zero_division=0)
        if f > best_f:
            best_t, best_f = t, f
    return best_t


def evaluate(y, score, t):
    pred = (score >= t).astype(int)
    return {"macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "complex_precision": precision_score(y, pred, zero_division=0),
            "complex_recall": recall_score(y, pred, zero_division=0),
            "flagged": int(pred.sum()), "tp": int((pred & (y == 1)).sum()),
            "avg_precision": average_precision_score(y, score) if y.sum() > 0 else np.nan}


def alert_window_scores(X, af, tr_mask, te_mask, params, window_ids_te):
    rf = RandomForestClassifier(**params).fit(X[tr_mask], af.loc[tr_mask, "y"])
    p = rf.predict_proba(X[te_mask])[:, 1]
    agg = aggregate(af.loc[te_mask, "window_id"].to_numpy(), p)
    return agg.reindex(window_ids_te)


def main():
    t_start = time.time()
    wf = pd.read_parquet(WINDOW_FEATURES_IN)
    af = pd.read_parquet(ALERT_FEATURES_IN)
    wf["y"] = (wf["label"] == "Complex").astype(int)
    af["y"] = (af["label"] == "Complex").astype(int)
    X = pd.get_dummies(af[ALERT_CAT].astype(str), prefix=ALERT_CAT, dtype=np.uint8)
    X[ALERT_NUM] = af[ALERT_NUM].to_numpy()
    X = X.to_numpy(dtype=np.float32)
    a_scen = af["scenario"].to_numpy()
    scenarios = sorted(wf["scenario"].unique())

    rows, pooled_parts = [], []
    print("=== Robustness check: thresholds chosen inside the training folds (nested LOSO) ===\n")
    for test in scenarios:
        t0 = time.time()
        train_scen = [s for s in scenarios if s != test]

        # ---- inner LOSO on the 7 training scenarios: out-of-fold window scores ----
        inner = []
        for val in train_scen:
            tr_s = [s for s in train_scen if s != val]
            wv = wf[wf["scenario"] == val]
            agg = alert_window_scores(X, af, np.isin(a_scen, tr_s), a_scen == val,
                                      RF_ALERT_INNER, wv["window_id"].to_numpy())
            rfw = RandomForestClassifier(**RF_WINDOW_INNER).fit(
                wf.loc[wf["scenario"].isin(tr_s), WINDOW_FEATURES], wf.loc[wf["scenario"].isin(tr_s), "y"])
            agg["short_window"] = rfw.predict_proba(wv[WINDOW_FEATURES])[:, 1]
            agg["y"] = wv["y"].to_numpy()
            inner.append(agg)
        inner = pd.concat(inner)
        thresholds = {c: best_threshold(inner["y"].to_numpy(), inner[c].to_numpy())
                      for c in AGGREGATIONS + ["short_window"]}

        # ---- outer models trained on all 7 training scenarios ----
        wt = wf[wf["scenario"] == test]
        y = wt["y"].to_numpy()
        agg = alert_window_scores(X, af, a_scen != test, a_scen == test, RF_ALERT, wt["window_id"].to_numpy())
        rfw = RandomForestClassifier(**RF_WINDOW).fit(wf.loc[wf["scenario"] != test, WINDOW_FEATURES],
                                                      wf.loc[wf["scenario"] != test, "y"])
        agg["short_window"] = rfw.predict_proba(wt[WINDOW_FEATURES])[:, 1]

        variants = {f"alert_{c}_tuned": (c, thresholds[c]) for c in AGGREGATIONS}
        variants["alert_max_default"] = ("max", 0.5)
        variants["short_window_tuned"] = ("short_window", thresholds["short_window"])
        variants["short_window_default"] = ("short_window", 0.5)
        for name, (col, t) in variants.items():
            rows.append({"fold": test, "variant": name, "threshold": round(float(t), 4),
                         **evaluate(y, agg[col].to_numpy(), t)})
        part = agg.assign(y=y, scenario=test)
        for name, (col, t) in variants.items():
            part[f"pred_{name}"] = (part[col] >= t).astype(int)
        pooled_parts.append(part)
        print(f"fold {test:16s} thresholds: " +
              ", ".join(f"{k}={v:.3f}" for k, v in thresholds.items()) + f"  ({time.time() - t0:.0f} s)")

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\n=== Mean (standard deviation) across folds ===")
    summ = res.groupby("variant")[["macro_f1", "complex_precision", "complex_recall", "avg_precision"]] \
              .agg(["mean", "std"]).round(3).sort_values(("macro_f1", "mean"), ascending=False)
    print(summ.to_string(), "\n")

    allp = pd.concat(pooled_parts)
    pooled = []
    for name in res["variant"].unique():
        col = [c for c in AGGREGATIONS + ["short_window"] if name.startswith(f"alert_{c}") or name.startswith(c)][0]
        pred = allp[f"pred_{name}"].to_numpy()
        yy = allp["y"].to_numpy()
        pooled.append({"variant": name,
                       "macro_f1": f1_score(yy, pred, average="macro", zero_division=0),
                       "flagged": int(pred.sum()), "tp": int((pred & (yy == 1)).sum()),
                       "complex_precision": precision_score(yy, pred, zero_division=0),
                       "complex_recall": recall_score(yy, pred, zero_division=0),
                       "avg_precision": average_precision_score(yy, allp[col])})
    pooled = pd.DataFrame(pooled).set_index("variant").sort_values("macro_f1", ascending=False)
    print("=== Pooled over all folds ===")
    print(pooled.round(3).to_string(), "\n")

    f1 = res.pivot(index="fold", columns="variant", values="macro_f1")
    alert_cols = [c for c in f1.columns if c.startswith("alert_")]
    best_alert = f1[alert_cols].mean().idxmax()
    print("=== Wilcoxon signed-rank test on per-fold macro-F1 ===")
    tests = []
    for a_, b_ in [("short_window_tuned", best_alert), ("short_window_default", best_alert),
                   ("short_window_tuned", "short_window_default")]:
        d = f1[a_] - f1[b_]
        stat, p = (np.nan, 1.0) if (d == 0).all() else wilcoxon(f1[a_], f1[b_])
        tests.append({"comparison": f"{a_} vs {b_}", "median_difference": round(d.median(), 3),
                      "statistic": stat, "p_value": round(p, 4)})
    tests = pd.DataFrame(tests)
    print(f"Best individual-alert variant (by mean macro-F1): {best_alert}")
    print(tests.to_string(index=False), "\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(RESULTS_DIR / "robustness_per_fold.csv", index=False)
    summ.to_csv(RESULTS_DIR / "robustness_summary.csv")
    pooled.to_csv(RESULTS_DIR / "robustness_pooled.csv")
    tests.to_csv(RESULTS_DIR / "robustness_wilcoxon.csv", index=False)
    print(f"Saved results to {RESULTS_DIR}/ (total time {(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
