from pathlib import Path
import numpy as np
import pandas as pd

ALERTS_IN = Path("data/alerts_windowed.parquet")
WINDOWS_IN = Path("data/windows.parquet")
MAP_IN = Path("data/signature_stage_map.csv")
WINDOWS_OUT = Path("data/windows_labelled_context.parquet")
RESULTS_DIR = Path("results/stage3")

STAGES = ["Reconnaissance", "Initial Access and Execution",
          "Escalation and Persistence", "Actions on Objectives"]
MAIN_ATTACK_PHASES = ["network_scans", "service_scans", "wpscan", "dirb", "webshell",
                      "cracking", "reverse_shell", "privilege_escalation"]
MIN_STAGES = 2
MIN_HOSTS = 2

# (name, minimum share of a code's alerts during attack phases, context horizon in seconds,
#  minimum attack-specific alerts for a stage to count in the context)
VARIANTS = [
    ("s50_h60_k3", 0.50, 3600, 3),
    ("s50_h60_k1", 0.50, 3600, 1),
    ("s50_h60_k2", 0.50, 3600, 2),
    ("s50_h60_k5", 0.50, 3600, 5),
    ("s50_h30_k3", 0.50, 1800, 3),
    ("s50_h120_k3", 0.50, 7200, 3),
    ("s20_h60_k3", 0.20, 3600, 3),
]
MAIN_VARIANT = "s50_h60_k3"


def distinct_in_range(times, cats, n_cats, lo_t, hi_t, min_count=1):
    """Number of category values with at least min_count events where lo_t <= time <= hi_t."""
    if len(times) == 0:
        return np.zeros(len(lo_t), dtype=int)
    onehot = np.zeros((len(times) + 1, n_cats), dtype=np.int32)
    onehot[np.arange(1, len(times) + 1), cats] = 1
    cum = np.cumsum(onehot, axis=0)
    lo = np.searchsorted(times, lo_t, side="left")
    hi = np.searchsorted(times, hi_t, side="right")
    return ((cum[hi] - cum[lo]) >= min_count).sum(axis=1)


def main():
    stage_code = {s: i for i, s in enumerate(STAGES)}
    a = pd.read_parquet(ALERTS_IN, columns=["window_id", "scenario", "time", "host", "short", "time_label"])
    a = a.sort_values(["scenario", "time"], kind="stable").reset_index(drop=True)
    mapping = pd.read_csv(MAP_IN)[["short", "assigned_stage"]]
    a = a.merge(mapping, on="short", how="left")
    a["in_attack"] = a["time_label"] != "false_positive"
    attack_share = a.groupby("short")["in_attack"].mean()

    w = pd.read_parquet(WINDOWS_IN)
    iv = a[a["time_label"].isin(MAIN_ATTACK_PHASES)].groupby("scenario")["time"].agg(["min", "max"])
    w["gt_in_main_attack"] = (w["end"] >= w["scenario"].map(iv["min"])) & (w["start"] <= w["scenario"].map(iv["max"]))
    w["gt_has_attack_alerts"] = w["gt_attack_alerts"] > 0

    pd.set_option("display.width", 250)
    print(f"=== Context-based labelling: a window is Complex if it contains at least one attack-specific "
          f"alert and, within +/- H of the window in the same scenario, attack-specific alerts cover "
          f">= {MIN_STAGES} stages (each with >= k alerts) and >= {MIN_HOSTS} hosts ===\n")

    summaries = []
    for name, min_share, horizon, k in VARIANTS:
        stage_of = mapping.set_index("short")["assigned_stage"].map(stage_code)
        specific = stage_of[(attack_share.reindex(stage_of.index).fillna(0) >= min_share) & stage_of.notna()]
        spec_stage = a["short"].map(specific)
        is_spec = spec_stage.notna()

        has_spec = a[is_spec].groupby("window_id").size()
        w[f"has_specific_{name}"] = w["window_id"].map(has_spec).fillna(0).astype(int) > 0

        complex_flag = np.zeros(len(w), dtype=bool)
        for scen, idx in w.groupby("scenario").groups.items():
            sa = a[is_spec & (a["scenario"] == scen)]
            times = sa["time"].to_numpy()
            stages = spec_stage[sa.index].astype(int).to_numpy()
            host_codes, _ = pd.factorize(sa["host"])
            ws = w.loc[idx]
            lo_t = (ws["start"] - horizon).to_numpy()
            hi_t = (ws["end"] + horizon).to_numpy()
            n_st = distinct_in_range(times, stages, len(STAGES), lo_t, hi_t, k)
            n_ho = distinct_in_range(times, host_codes, max(len(set(host_codes)), 1), lo_t, hi_t)
            complex_flag[w.index.get_indexer(idx)] = (n_st >= MIN_STAGES) & (n_ho >= MIN_HOSTS)
        w[f"complex_{name}"] = complex_flag & w[f"has_specific_{name}"].to_numpy()

        c = w[f"complex_{name}"]
        in_main = w["gt_in_main_attack"]
        summaries.append({
            "variant": name, "min_attack_share": min_share, "horizon_min": horizon // 60, "k": k,
            "specific_codes": len(specific),
            "complex_windows": int(c.sum()), "complex_%": round(100 * c.mean(), 2),
            "complex_in_main_attack_%": round(100 * (c & in_main).sum() / max(c.sum(), 1), 1),
            "main_attack_windows_labelled_complex_%": round(100 * (c & in_main).sum() / max(in_main.sum(), 1), 1),
            "complex_over_cap": int((c & w["over_cap"]).sum()),
            "scenarios_without_complex": int((w.groupby("scenario")[f"complex_{name}"].sum() == 0).sum()),
        })
        if name == MAIN_VARIANT or name.startswith("s20"):
            per_stage = pd.Series(specific).map({v: k for k, v in stage_code.items()}).value_counts()
            print(f"Attack-specific codes at share >= {min_share:.0%}: {len(specific)} "
                  f"({per_stage.to_dict()})")
    print()

    summ = pd.DataFrame(summaries)
    print("=== Comparison of settings ===")
    print("complex_in_main_attack_% = share of Complex windows that fall inside the main attack (ground truth)")
    print("main_attack_windows_labelled_complex_% = share of main-attack windows labelled Complex\n")
    print(summ.to_string(index=False), "\n")

    print(f"=== Complex windows per scenario under each setting (main = {MAIN_VARIANT}) ===")
    per = pd.DataFrame({name: w.groupby("scenario")[f"complex_{name}"].sum() for name, *_ in VARIANTS})
    per["total_windows"] = w.groupby("scenario").size()
    per.loc["ALL"] = per.sum()
    print(per.astype(int).to_string(), "\n")

    main = w[f"complex_{MAIN_VARIANT}"]
    print(f"=== Sanity check for {MAIN_VARIANT} against time_label (not used for labelling) ===")
    print(pd.crosstab(np.where(main, "Complex", "Routine"),
                      np.where(w["gt_in_main_attack"], "inside main attack", "outside main attack"),
                      rownames=["label"], colnames=["ground truth"], margins=True).to_string(), "\n")
    print("Attack phases inside Complex windows:")
    print(w.loc[main, "gt_phases"].replace("", "(none: background only)").value_counts().head(15).to_string(), "\n")

    w["label"] = np.where(main, "Complex", "Routine")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summ.to_csv(RESULTS_DIR / "context_label_settings.csv", index=False)
    per.to_csv(RESULTS_DIR / "context_labels_per_scenario.csv")
    w.to_parquet(WINDOWS_OUT, index=False)
    print(f"Saved {WINDOWS_OUT}, {RESULTS_DIR / 'context_label_settings.csv'} and "
          f"{RESULTS_DIR / 'context_labels_per_scenario.csv'}")


if __name__ == "__main__":
    main()
