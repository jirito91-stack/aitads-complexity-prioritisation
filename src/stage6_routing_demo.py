import argparse
import html
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

WINDOW_FEATURES_IN = Path("data/features_window.parquet")
WINDOWS_IN = Path("data/windows.parquet")
ALERT_FEATURES_IN = Path("data/features_alert.parquet")
TIERS_IN = Path("config/severity_tiers.csv")
RESULTS_DIR = Path("results/routing")

RANDOM_STATE = 42
THRESHOLD = 0.5
WINDOW_FEATURES = ["alert_count", "distinct_codes", "distinct_hosts", "distinct_stages", "code_entropy",
                   "alerts_wazuh", "alerts_suricata", "alerts_aminer", "time_span_s", "burst_fraction"]
RF_WINDOW = dict(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                 n_jobs=-1, random_state=RANDOM_STATE)
TIER_SCORE = {"Low": 1, "Medium": 2, "High": 3}
PLAIN = {
    "alert_count": "number of alerts", "distinct_codes": "different alert types",
    "distinct_hosts": "different hosts", "distinct_stages": "different attack stages",
    "code_entropy": "variety of alert types", "alerts_wazuh": "Wazuh alerts",
    "alerts_suricata": "Suricata alerts", "alerts_aminer": "AMiner alerts",
    "time_span_s": "time span (s)", "burst_fraction": "share of alerts in bursts",
}


def contributions(rf, X):
    """Exact per-window feature contributions for a Random Forest (decision-path method):
    model score = baseline score + sum of feature contributions."""
    X = np.asarray(X, dtype=np.float32)
    contrib = np.zeros(X.shape)
    bias = 0.0
    complex_idx = list(rf.classes_).index(1)
    for est in rf.estimators_:
        t = est.tree_
        v = t.value[:, 0, :]
        p1 = v[:, complex_idx] / v.sum(axis=1)
        parent = np.full(t.node_count, -1)
        internal = np.flatnonzero(t.children_left >= 0)
        parent[t.children_left[internal]] = internal
        parent[t.children_right[internal]] = internal
        path = est.decision_path(X).tocoo()
        keep = path.col != 0
        rows, nodes = path.row[keep], path.col[keep]
        par = parent[nodes]
        np.add.at(contrib, (rows, t.feature[par]), p1[nodes] - p1[par])
        bias += p1[0]
    n = len(rf.estimators_)
    return bias / n, contrib / n


def fmt_time(ts):
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def fmt_value(feature, value):
    if feature in ("code_entropy", "burst_fraction"):
        return f"{value:.2f}"
    return f"{int(round(value))}"


def explain(row_contrib, row_values, k=3):
    order = np.argsort(-np.abs(row_contrib))[:k]
    return [f"{PLAIN[WINDOW_FEATURES[j]]} = {fmt_value(WINDOW_FEATURES[j], row_values[j])} "
            f"({'+' if row_contrib[j] >= 0 else '-'}{abs(row_contrib[j]):.2f})" for j in order]


def main():
    ap = argparse.ArgumentParser(description="Routing output with feature-attribution explanations")
    ap.add_argument("--scenario", default="fox", help="held-out scenario to route (default: fox)")
    ap.add_argument("--top", type=int, default=10, help="number of windows to show in the console")
    args = ap.parse_args()

    wf = pd.read_parquet(WINDOW_FEATURES_IN)
    if args.scenario not in set(wf["scenario"]):
        raise SystemExit(f"Unknown scenario {args.scenario}; choose from {sorted(wf['scenario'].unique())}")
    times = pd.read_parquet(WINDOWS_IN, columns=["window_id", "start", "end"])
    wf = wf.merge(times, on="window_id", how="left")
    wf["y"] = (wf["label"] == "Complex").astype(int)

    # Severity-tier baseline for comparison (highest tier among the window's alerts)
    af = pd.read_parquet(ALERT_FEATURES_IN, columns=["window_id", "short"])
    tiers = pd.read_csv(TIERS_IN).set_index("short")["tier"].map(TIER_SCORE)
    wf["baseline_tier"] = wf["window_id"].map(af["short"].map(tiers).groupby(af["window_id"]).max())

    # Train on the other 7 scenarios, route the held-out one (same as one LOSO fold)
    train, test = wf[wf["scenario"] != args.scenario], wf[wf["scenario"] == args.scenario].copy()
    rf = RandomForestClassifier(**RF_WINDOW).fit(train[WINDOW_FEATURES], train["y"])
    test["p_complex"] = rf.predict_proba(test[WINDOW_FEATURES])[:, list(rf.classes_).index(1)]

    test = test.sort_values("p_complex", ascending=False, kind="stable").reset_index(drop=True)
    test["priority_rank"] = np.arange(1, len(test) + 1)
    bias, contrib = contributions(rf, test[WINDOW_FEATURES])
    max_err = float(np.abs(bias + contrib.sum(axis=1) - test["p_complex"].to_numpy()).max())

    test["decision"] = np.where(test["p_complex"] >= THRESHOLD, "ESCALATE", "ROUTINE")
    values = test[WINDOW_FEATURES].to_numpy(dtype=float)
    test["explanation"] = [" | ".join(explain(contrib[i], values[i])) for i in range(len(test))]
    test["window_start_utc"] = test["start"].map(fmt_time)
    test["window_end_utc"] = test["end"].map(fmt_time)

    esc = test[test["decision"] == "ESCALATE"]
    n_true = int(test["y"].sum())
    caught = int((esc["y"] == 1).sum())
    base_esc = int((test["baseline_tier"] >= TIER_SCORE["High"]).sum())
    base_caught = int(((test["baseline_tier"] >= TIER_SCORE["High"]) & (test["y"] == 1)).sum())

    print(f"=== Routing output for scenario '{args.scenario}' (model trained on the other 7 scenarios) ===\n")
    print(f"Windows routed: {len(test):,}")
    print(f"Short-window classifier: ESCALATE {len(esc)} windows, ROUTINE {len(test) - len(esc):,}")
    print(f"Severity baseline (High tier) would escalate: {base_esc:,} windows")
    print(f"Verification against labels: {n_true} Complex windows in this scenario; "
          f"classifier caught {caught}, baseline caught {base_caught}")
    print(f"Explanation check: starting score {bias:.3f} + feature contributions reproduce the model's "
          f"scores (max error {max_err:.2e})\n")

    print(f"=== Top {args.top} windows in the routing queue ===")
    for _, r in test.head(args.top).iterrows():
        print(f"#{r['priority_rank']:<3d} {r['decision']:8s} p={r['p_complex']:.2f}  "
              f"{r['window_start_utc']} to {r['window_end_utc'][11:]} UTC  "
              f"(label: {r['label']}, severity tier: {int(r['baseline_tier'])})")
        print(f"      why: {r['explanation']}")
    print()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["priority_rank", "decision", "p_complex", "window_start_utc", "window_end_utc", "explanation",
            "baseline_tier", "label", "window_id"] + WINDOW_FEATURES
    queue = test[cols].round({"p_complex": 3})
    csv_path = RESULTS_DIR / f"routing_queue_{args.scenario}.csv"
    queue.to_csv(csv_path, index=False)

    # Explanation chart for the highest-priority window
    top = test.iloc[0]
    c0 = contrib[0]
    order = np.argsort(np.abs(c0))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh([f"{PLAIN[WINDOW_FEATURES[j]]} = {fmt_value(WINDOW_FEATURES[j], values[0][j])}" for j in order],
            c0[order], color=["#B24444" if c0[j] > 0 else "#3B6E9E" for j in order])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Contribution to the Complex score (red raises it, blue lowers it)")
    ax.set_title(f"Why window #{int(top['priority_rank'])} was routed {top['decision']} "
                 f"(score {top['p_complex']:.2f}, starting score {bias:.2f})\n"
                 f"{args.scenario}, {top['window_start_utc']} UTC", fontsize=10)
    fig.tight_layout()
    png_path = RESULTS_DIR / f"explanation_top_window_{args.scenario}.png"
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    # Simple HTML report for demonstration
    head = queue.head(50).drop(columns=WINDOW_FEATURES)
    rows_html = "".join(
        f"<tr class='{'esc' if r.decision == 'ESCALATE' else ''}'>" +
        "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in head.itertuples(index=False))
    page = f"""<html><head><meta charset='utf-8'><title>Routing output: {args.scenario}</title>
<style>body{{font-family:Calibri,Arial,sans-serif;margin:24px}} table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #bbb;padding:4px 8px;text-align:left}} th{{background:#dce8f2}}
tr.esc td{{background:#f8e1e1}} .box{{background:#f4f6f8;padding:10px 14px;margin-bottom:14px}}</style></head><body>
<h2>Alert routing output: scenario '{html.escape(args.scenario)}'</h2>
<div class='box'>Short-window classifier trained on the other 7 scenarios.<br>
Escalated: <b>{len(esc)}</b> of {len(test):,} windows (severity baseline would escalate {base_esc:,}).<br>
Verification: {n_true} Complex windows in this scenario; classifier caught {caught}, baseline caught {base_caught}.</div>
<p>Explanations list the three features that changed the score most (+ raises the Complex score, - lowers it).</p>
<table><tr>{''.join(f'<th>{html.escape(c)}</th>' for c in head.columns)}</tr>{rows_html}</table>
<p><img src='{png_path.name}' width='700'></p></body></html>"""
    html_path = RESULTS_DIR / f"routing_report_{args.scenario}.html"
    html_path.write_text(page, encoding="utf-8")
    print(f"Saved {csv_path}, {png_path} and {html_path}")


if __name__ == "__main__":
    main()
