from pathlib import Path
import numpy as np
import pandas as pd

ALERTS_IN = Path("data/alerts_windowed.parquet")
WINDOWS_IN = Path("data/windows_labelled_context.parquet")
MAP_IN = Path("data/signature_stage_map.csv")
ALERT_FEATURES_OUT = Path("data/features_alert.parquet")
WINDOW_FEATURES_OUT = Path("data/features_window.parquet")
RESULTS_DIR = Path("results/stage4")

TAU = 60
LEAKAGE_COLUMNS = {"time_label", "event_label", "ip", "gt_phases", "gt_attack_alerts", "gt_stage_span"}

ALERT_FEATURES = ["short", "stage", "source_ids", "suricata_category", "host_norm", "hour_sin", "hour_cos"]
WINDOW_FEATURES = ["alert_count", "distinct_codes", "distinct_hosts", "distinct_stages", "code_entropy",
                   "alerts_wazuh", "alerts_suricata", "alerts_aminer", "time_span_s", "burst_fraction"]


def suricata_category(name):
    if not name.startswith("Suricata: "):
        return "not_suricata"
    if " - ET " in name:
        return name.split(" - ET ", 1)[1].split(" ", 1)[0]
    if " - SURICATA " in name:
        return "SURICATA"
    return "other"


def normalise_hosts(a):
    per_scen = a.groupby("scenario")["host"].unique()
    stable = set.intersection(*[set(h) for h in per_scen])
    a["host_norm"] = np.where(a["host"].isin(stable), a["host"], "user_host")
    renamed = sorted(set(a.loc[~a["host"].isin(stable), "host"]))
    unexpected = [h for h in renamed if not h.endswith("_mail")]
    return stable, renamed, unexpected


def entropy(counts):
    p = counts / counts.sum()
    return abs(float(-(p * np.log2(p)).sum()))


def main():
    a = pd.read_parquet(ALERTS_IN, columns=["window_id", "scenario", "time", "name", "host", "short",
                                            "source_ids", "in_feature_cap"])
    a = a[a["in_feature_cap"]].drop(columns="in_feature_cap")
    a = a.sort_values(["window_id", "time"], kind="stable").reset_index(drop=True)

    mapping = pd.read_csv(MAP_IN).set_index("short")["assigned_stage"]
    a["stage"] = a["short"].map(mapping).fillna("none")
    a["suricata_category"] = a["name"].map(suricata_category)
    stable, renamed, unexpected = normalise_hosts(a)
    hour = (a["time"] % 86400) / 3600.0
    a["hour_sin"] = np.sin(2 * np.pi * hour)
    a["hour_cos"] = np.cos(2 * np.pi * hour)

    w = pd.read_parquet(WINDOWS_IN, columns=["window_id", "scenario", "start", "end", "label"])
    a = a.merge(w[["window_id", "label"]], on="window_id", how="left")

    # ---------------- Individual-alert tier ----------------
    alert_feat = a[["window_id", "scenario"] + ALERT_FEATURES + ["label"]]

    # ---------------- Short-window tier ----------------
    g = a.groupby("window_id")
    win = pd.DataFrame({
        "alert_count": g.size(),
        "distinct_codes": g["short"].nunique(),
        "distinct_hosts": g["host"].nunique(),
        "code_entropy": a.groupby(["window_id", "short"]).size().groupby(level=0).apply(entropy),
    })
    ids = a.groupby(["window_id", "source_ids"]).size().unstack(fill_value=0)
    for col, name in [("alerts_wazuh", "Wazuh"), ("alerts_suricata", "Suricata"), ("alerts_aminer", "AMiner")]:
        win[col] = ids[name] if name in ids else 0
    win["distinct_stages"] = (a[a["stage"] != "none"].groupby("window_id")["stage"].nunique()
                              .reindex(win.index).fillna(0).astype(int))
    win["time_span_s"] = g["time"].max() - g["time"].min()
    gaps = a["time"].diff().where(a["window_id"].eq(a["window_id"].shift()))
    a["gap_within_tau"] = gaps.le(TAU).where(gaps.notna())
    win["burst_fraction"] = (a.groupby("window_id")["gap_within_tau"].mean()
                             .reindex(win.index).astype(float).fillna(0.0))
    win = win[WINDOW_FEATURES].reset_index()
    window_feat = w[["window_id", "scenario", "label"]].merge(win, on="window_id", how="left")

    # ---------------- Checks ----------------
    problems = []
    for name, df in [("alert", alert_feat), ("window", window_feat)]:
        leak = LEAKAGE_COLUMNS & set(df.columns)
        if leak:
            problems.append(f"{name} features contain ground-truth columns {sorted(leak)}")
        if df["label"].isna().any():
            problems.append(f"{name} features have rows without a label")
    if window_feat[WINDOW_FEATURES].isna().any().any():
        problems.append("window features contain missing values")
    if len(window_feat) != len(w):
        problems.append("window feature table does not have one row per window")
    if (window_feat["alert_count"] > 1000).any():
        problems.append("a window has more than 1,000 alerts in its features")

    # ---------------- Report ----------------
    pd.set_option("display.width", 250)
    print("=== Individual-alert tier ===")
    print(f"Rows (alerts within the feature cap): {len(alert_feat):,}")
    print("Features:", ", ".join(ALERT_FEATURES))
    print("Alerts per label:", alert_feat["label"].value_counts().to_dict())
    print(f"Distinct values: short {alert_feat['short'].nunique()}, stage {alert_feat['stage'].nunique()}, "
          f"suricata_category {alert_feat['suricata_category'].nunique()}, host_norm {alert_feat['host_norm'].nunique()}\n")
    print("Suricata categories:", alert_feat["suricata_category"].value_counts().to_dict(), "\n")
    print(f"Hosts kept as-is ({len(stable)}): {sorted(stable)}")
    print(f"Hosts renamed to user_host ({len(renamed)}): {renamed}")
    if unexpected:
        print(f"WARNING: renamed hosts that do not end in _mail: {unexpected}")
    print()

    print("=== Short-window tier ===")
    print(f"Rows (windows): {len(window_feat):,}")
    print("Features:", ", ".join(WINDOW_FEATURES))
    print("Windows per label:", window_feat["label"].value_counts().to_dict(), "\n")
    print("Mean of each feature by label:")
    print(window_feat.groupby("label")[WINDOW_FEATURES].mean().round(2).T.to_string(), "\n")

    print("=== Checks ===")
    if problems:
        for p in problems:
            print("FAILED:", p)
    else:
        print("All checks passed: no ground-truth columns in the features, every row has a label, "
              "no missing window features, one row per window, no window over the 1,000-alert cap.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    window_feat.groupby("label")[WINDOW_FEATURES].describe().T.to_csv(RESULTS_DIR / "window_features_by_label.csv")
    alert_feat.to_parquet(ALERT_FEATURES_OUT, index=False)
    window_feat.to_parquet(WINDOW_FEATURES_OUT, index=False)
    print(f"\nSaved {ALERT_FEATURES_OUT}, {WINDOW_FEATURES_OUT} and {RESULTS_DIR / 'window_features_by_label.csv'}")


if __name__ == "__main__":
    main()
