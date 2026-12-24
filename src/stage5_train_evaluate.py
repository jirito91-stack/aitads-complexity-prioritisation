from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (f1_score, precision_score, recall_score, confusion_matrix,
                             average_precision_score)

ALERT_FEATURES_IN = Path("data/features_alert.parquet")
WINDOW_FEATURES_IN = Path("data/features_window.parquet")
TIERS_IN = Path("config/severity_tiers.csv")
RESULTS_DIR = Path("results/stage5")

RANDOM_STATE = 42
ALERT_CAT = ["short", "stage", "source_ids", "suricata_category", "host_norm"]
ALERT_NUM = ["hour_sin", "hour_cos"]
WINDOW_FEATURES = ["alert_count", "distinct_codes", "distinct_hosts", "distinct_stages", "code_entropy",
                   "alerts_wazuh", "alerts_suricata", "alerts_aminer", "time_span_s", "burst_fraction"]
TIER_SCORE = {"Low": 1, "Medium": 2, "High": 3}

# Fixed, conservative hyperparameters (proposal Table V: fix first, tune later if time allows)
RF_WINDOW = dict(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                 n_jobs=-1, random_state=RANDOM_STATE)
RF_ALERT = dict(n_estimators=200, min_samples_leaf=5, max_samples=0.3, class_weight="balanced",
                n_jobs=-1, random_state=RANDOM_STATE)


def metrics(y_true, y_pred, score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rec = recall_score(y_true, y_pred, zero_division=0)
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "complex_precision": precision_score(y_true, y_pred, zero_division=0),
        "complex_recall": rec,
        "false_negative_rate": 1 - rec,
        "avg_precision": average_precision_score(y_true, score) if y_true.sum() > 0 else np.nan,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def main():
    t_start = time.time()
    wf = pd.read_parquet(WINDOW_FEATURES_IN)
    af = pd.read_parquet(ALERT_FEATURES_IN)
    tiers = pd.read_csv(TIERS_IN).set_index("short")["tier"]
    missing = sorted(set(af["short"]) - set(tiers.index))
    if missing:
        raise ValueError(f"Codes without a severity tier: {missing}")

    wf["y"] = (wf["label"] == "Complex").astype(int)
    af["y"] = (af["label"] == "Complex").astype(int)

    # Severity-tier baseline: each window takes the highest tier among its alerts (static lookup)
    af["tier_score"] = af["short"].map(tiers).map(TIER_SCORE)
    wf["baseline_score"] = wf["window_id"].map(af.groupby("window_id")["tier_score"].max())

    # One-hot encode the categorical alert features (category values only, no labels involved)
    X_alert = pd.get_dummies(af[ALERT_CAT].astype(str), prefix=ALERT_CAT, dtype=np.uint8)
    X_alert[ALERT_NUM] = af[ALERT_NUM].to_numpy()
    feature_names_alert = list(X_alert.columns)
    X_alert = X_alert.to_numpy(dtype=np.float32)

    scenarios = sorted(wf["scenario"].unique())
    rows, preds, importances = [], [], []
    print(f"=== Leave-one-scenario-out cross-validation over {len(scenarios)} scenarios ===")
    print(f"Windows: {len(wf):,} ({wf['y'].sum()} Complex) | alerts: {len(af):,} | "
          f"alert features after one-hot encoding: {len(feature_names_alert)}\n")

    for test in scenarios:
        t0 = time.time()
        tr_w, te_w = wf["scenario"] != test, wf["scenario"] == test
        tr_a, te_a = (af["scenario"] != test).to_numpy(), (af["scenario"] == test).to_numpy()
        y_te = wf.loc[te_w, "y"].to_numpy()

        # Short-window tier
        rf_w = RandomForestClassifier(**RF_WINDOW).fit(wf.loc[tr_w, WINDOW_FEATURES], wf.loc[tr_w, "y"])
        p_win = rf_w.predict_proba(wf.loc[te_w, WINDOW_FEATURES])[:, 1]
        importances.append(pd.Series(rf_w.feature_importances_, index=WINDOW_FEATURES, name=test))

        # Individual-alert tier: score alerts, window score = highest alert score
        rf_a = RandomForestClassifier(**RF_ALERT).fit(X_alert[tr_a], af.loc[tr_a, "y"])
        p_alert = rf_a.predict_proba(X_alert[te_a])[:, 1]
        win_alert = (pd.Series(p_alert, index=af.loc[te_a, "window_id"].to_numpy())
                       .groupby(level=0).max())
        p_alert_win = wf.loc[te_w, "window_id"].map(win_alert).to_numpy()

        b = wf.loc[te_w, "baseline_score"].to_numpy()
        conditions = {
            "individual_alert": (p_alert_win, (p_alert_win >= 0.5).astype(int)),
            "short_window": (p_win, (p_win >= 0.5).astype(int)),
            "severity_baseline_high": (b, (b >= TIER_SCORE["High"]).astype(int)),
            "severity_baseline_medium_plus": (b, (b >= TIER_SCORE["Medium"]).astype(int)),
        }
        for cond, (score, pred) in conditions.items():
            m = metrics(y_te, pred, score)
            rows.append({"fold": test, "condition": cond, "test_complex": int(y_te.sum()), **m})
        preds.append(pd.DataFrame({
            "window_id": wf.loc[te_w, "window_id"].to_numpy(), "scenario": test, "y": y_te,
            "p_individual_alert": p_alert_win, "p_short_window": p_win, "baseline_score": b,
        }))
        f1s = "  ".join(f"{r['condition']}={r['macro_f1']:.3f}" for r in rows if r["fold"] == test)
        print(f"fold {test:16s} test Complex={int(y_te.sum()):2d} | macro-F1: {f1s}  ({time.time() - t0:.0f} s)")

    res = pd.DataFrame(rows)
    allp = pd.concat(preds, ignore_index=True)

    print("\n=== Mean (standard deviation) across the 8 folds ===")
    cols = ["macro_f1", "macro_precision", "macro_recall", "complex_precision", "complex_recall",
            "false_negative_rate", "avg_precision"]
    summary = res.groupby("condition")[cols].agg(["mean", "std"]).round(3)
    print(summary.to_string(), "\n")

    print("=== Pooled over all folds (every window predicted once, by a model that never saw its scenario) ===")
    pooled = []
    for cond, score_col, thr in [("individual_alert", "p_individual_alert", 0.5),
                                 ("short_window", "p_short_window", 0.5),
                                 ("severity_baseline_high", "baseline_score", 3),
                                 ("severity_baseline_medium_plus", "baseline_score", 2)]:
        m = metrics(allp["y"].to_numpy(), (allp[score_col] >= thr).astype(int).to_numpy(), allp[score_col])
        pooled.append({"condition": cond, **m})
    pooled = pd.DataFrame(pooled).set_index("condition")
    print(pooled.round(3).to_string(), "\n")

    print("=== Wilcoxon signed-rank test on per-fold macro-F1 (8 paired folds) ===")
    f1 = res.pivot(index="fold", columns="condition", values="macro_f1")
    tests = []
    for a_, b_ in [("short_window", "individual_alert"), ("short_window", "severity_baseline_high"),
                   ("individual_alert", "severity_baseline_high")]:
        diff = f1[a_] - f1[b_]
        if (diff == 0).all():
            stat, p = np.nan, 1.0
        else:
            stat, p = wilcoxon(f1[a_], f1[b_], zero_method="wilcox", alternative="two-sided")
        tests.append({"comparison": f"{a_} vs {b_}", "median_difference": round(diff.median(), 3),
                      "statistic": stat, "p_value": round(p, 4)})
    tests = pd.DataFrame(tests)
    print(tests.to_string(index=False), "\n")

    imp = pd.concat(importances, axis=1)
    print("=== Short-window tier: mean feature importance across folds ===")
    print(imp.mean(axis=1).sort_values(ascending=False).round(3).to_string(), "\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(RESULTS_DIR / "per_fold_results.csv", index=False)
    summary.to_csv(RESULTS_DIR / "summary_mean_std.csv")
    pooled.to_csv(RESULTS_DIR / "pooled_results.csv")
    tests.to_csv(RESULTS_DIR / "wilcoxon_tests.csv", index=False)
    imp.to_csv(RESULTS_DIR / "window_feature_importance.csv")
    allp.to_csv(RESULTS_DIR / "window_predictions.csv", index=False)
    print(f"Saved results to {RESULTS_DIR}/ (total time {(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
