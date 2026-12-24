from pathlib import Path
import numpy as np
import pandas as pd

ALERTS_IN = Path("data/alerts_windowed.parquet")
WINDOWS_IN = Path("data/windows.parquet")
MAP_IN = Path("data/signature_stage_map.csv")
WINDOWS_OUT = Path("data/windows_labelled.parquet")
RESULTS_DIR = Path("results/stage3")

STAGES = ["Reconnaissance", "Initial Access and Execution",
          "Escalation and Persistence", "Actions on Objectives"]
PHASE_TO_STAGE = {
    "network_scans": "Reconnaissance", "service_scans": "Reconnaissance",
    "wpscan": "Reconnaissance", "dirb": "Reconnaissance",
    "webshell": "Initial Access and Execution",
    "cracking": "Escalation and Persistence", "reverse_shell": "Escalation and Persistence",
    "privilege_escalation": "Escalation and Persistence",
    "service_stop": "Actions on Objectives", "dnsteal": "Actions on Objectives",
}
MIN_STAGE_SPAN = 2
MIN_HOST_COUNT = 2

# (name, mapping column, tau in seconds, which alerts host_count is counted over)
VARIANTS = [
    ("main", "assigned_stage", 60, "staged"),
    ("tau30", "assigned_stage", 30, "staged"),
    ("tau120", "assigned_stage", 120, "staged"),
    ("rule_only_mapping", "rule_stage", 60, "staged"),
    ("hosts_all_alerts", "assigned_stage", 60, "all"),
]


def near_other_value(t, cat, tau):
    """True for each alert that has an alert with a DIFFERENT value of `cat`
    within tau seconds of it (the temporal proximity guard)."""
    keep = np.zeros(len(t), dtype=bool)
    values = np.unique(cat)
    if len(values) < 2:
        return keep
    for v in values:
        tv = t[cat == v]
        others = np.flatnonzero(cat != v)
        to = t[others]
        idx = np.searchsorted(tv, to)
        left = tv[np.clip(idx - 1, 0, len(tv) - 1)]
        right = tv[np.clip(idx, 0, len(tv) - 1)]
        dist = np.minimum(np.abs(to - left), np.abs(right - to))
        keep[others[dist <= tau]] = True
    return keep


def guarded_count(t, cat, tau):
    keep = near_other_value(t, cat, tau)
    return len(np.unique(cat[keep]))


def label_windows(a):
    wid = a["window_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, wid[1:] != wid[:-1]])
    ends = np.r_[starts[1:], len(a)]
    t = a["time"].to_numpy()
    host = a["host_code"].to_numpy()
    stage_cols = {c: a[c].to_numpy() for c in ["assigned_stage", "rule_stage"]}
    gt = a["gt_stage"].to_numpy()

    records = []
    for s, e in zip(starts, ends):
        rec = {"window_id": wid[s]}
        tt, hh = t[s:e], host[s:e]
        main_stage = stage_cols["assigned_stage"][s:e]
        staged = main_stage >= 0
        rec["raw_stage_span"] = len(np.unique(main_stage[staged]))
        rec["raw_host_count"] = len(np.unique(hh[staged]))
        for name, col, tau, scope in VARIANTS:
            stg = stage_cols[col][s:e]
            ok = stg >= 0
            span = guarded_count(tt[ok], stg[ok], tau) if ok.sum() > 1 else 0
            if scope == "staged":
                hosts = guarded_count(tt[ok], hh[ok], tau) if ok.sum() > 1 else 0
            else:
                hosts = guarded_count(tt, hh, tau)
            rec[f"stage_span_{name}"] = span
            rec[f"host_count_{name}"] = hosts
            rec[f"complex_{name}"] = span >= MIN_STAGE_SPAN and hosts >= MIN_HOST_COUNT
        g = gt[s:e]
        rec["gt_stage_span"] = len(np.unique(g[g >= 0]))
        records.append(rec)
    return pd.DataFrame(records)


def main():
    stage_code = {s: i for i, s in enumerate(STAGES)}
    a = pd.read_parquet(ALERTS_IN, columns=["window_id", "time", "host", "short", "time_label"])
    a = a.sort_values(["window_id", "time"], kind="stable").reset_index(drop=True)
    mapping = pd.read_csv(MAP_IN).set_index("short")
    for col in ["assigned_stage", "rule_stage"]:
        a[col] = a["short"].map(mapping[col].map(stage_code)).fillna(-1).astype(int)
    a["host_code"] = a["host"].astype("category").cat.codes.astype(int)
    a["gt_stage"] = a["time_label"].map({p: stage_code[s] for p, s in PHASE_TO_STAGE.items()}).fillna(-1).astype(int)

    labels = label_windows(a)
    w = pd.read_parquet(WINDOWS_IN).merge(labels, on="window_id", how="left")
    w["label"] = np.where(w["complex_main"], "Complex", "Routine")

    print(f"=== Rule: Complex if stage_span >= {MIN_STAGE_SPAN} and host_count >= {MIN_HOST_COUNT}, "
          f"tau = 60 s, reviewed mapping, hosts counted over stage-mapped alerts ===\n")

    per = w.groupby("scenario")["label"].value_counts().unstack(fill_value=0)
    per = per.reindex(columns=["Complex", "Routine"], fill_value=0)
    per.loc["ALL"] = per.sum()
    per["complex_%"] = (100 * per["Complex"] / (per["Complex"] + per["Routine"])).round(2)
    print("=== Labels per scenario (main setting) ===")
    print(per.to_string(), "\n")

    zero = [s for s in per.index[:-1] if per.loc[s, "Complex"] == 0]
    if zero:
        print(f"WARNING: no Complex windows in {zero}; these LOSO test folds will have no Complex class.\n")

    sens = pd.DataFrame({name: w.groupby("scenario")[f"complex_{name}"].sum() for name, *_ in VARIANTS})
    sens.loc["ALL"] = sens.sum()
    print("=== Sensitivity: Complex windows per scenario under each setting ===")
    print("main = tau 60 s, reviewed mapping | tau30 / tau120 = other tau values | "
          "rule_only_mapping = no manual review | hosts_all_alerts = host_count over all alerts")
    print(sens.astype(int).to_string(), "\n")

    no_guard = ((w["raw_stage_span"] >= MIN_STAGE_SPAN) & (w["raw_host_count"] >= MIN_HOST_COUNT)).sum()
    print(f"Effect of the temporal proximity guard: {no_guard} windows meet the rule without the guard, "
          f"{int(w['complex_main'].sum())} with it.\n")

    split_complex = int(w.loc[w["from_split_bin"], "complex_main"].sum())
    print(f"Complex windows among the {int(w['from_split_bin'].sum())} dirb split windows: {split_complex}\n")

    print("=== Sanity check against time_label (ground truth, not used for labelling) ===")
    w["gt_multi_stage"] = np.where(w["gt_stage_span"] >= 2, "2+ attack stages", "0-1 attack stages")
    print(pd.crosstab(w["label"], w["gt_multi_stage"], margins=True).to_string(), "\n")
    w["gt_any_attack"] = np.where(w["gt_attack_alerts"] > 0, "has attack-phase alerts", "no attack-phase alerts")
    print(pd.crosstab(w["label"], w["gt_any_attack"], margins=True).to_string(), "\n")
    comp = w[w["label"] == "Complex"]
    print("Attack phases (time_label) inside Complex windows:")
    print(comp["gt_phases"].replace("", "(none: background only)").value_counts().head(15).to_string(), "\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per.to_csv(RESULTS_DIR / "labels_per_scenario.csv")
    sens.to_csv(RESULTS_DIR / "label_sensitivity.csv")
    w.drop(columns=["gt_multi_stage", "gt_any_attack"]).to_parquet(WINDOWS_OUT, index=False)
    print(f"Saved {WINDOWS_OUT}, {RESULTS_DIR / 'labels_per_scenario.csv'} and "
          f"{RESULTS_DIR / 'label_sensitivity.csv'}")


if __name__ == "__main__":
    main()
