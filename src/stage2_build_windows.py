from pathlib import Path
import pandas as pd

DATA_IN = Path("data/alerts_schema.parquet")
ALERTS_OUT = Path("data/alerts_windowed.parquet")
WINDOWS_OUT = Path("data/windows.parquet")
RESULTS_DIR = Path("results/stage2")

WINDOW_S = 300
ALERT_CAP = 1000          # maximum alerts per window used for FEATURE calculation (Stage 4)
EXPECTED_TOTAL_ALERTS = 2_655_821

# Version 2 (Option A): one window per 300 s period. Windows that exceed the cap are NOT split;
# instead only their first ALERT_CAP alerts are flagged for feature calculation, so each
# 5-minute period counts once and near-duplicate dirb windows are no longer created.


def assign_windows(df):
    df = df.sort_values(["scenario", "time"], kind="stable").reset_index(drop=True)
    t0 = df.groupby("scenario")["time"].transform("min")
    df["time_bin"] = ((df["time"] - t0) // WINDOW_S).astype("int64")
    df["window_id"] = df.groupby(["scenario", "time_bin"], sort=True).ngroup()
    df["pos_in_window"] = df.groupby("window_id").cumcount()
    df["in_feature_cap"] = df["pos_in_window"] < ALERT_CAP
    return df


def summarise_windows(df):
    df = df.assign(gt_is_attack=(df["time_label"] != "false_positive").astype("int64"))
    windows = (df.groupby("window_id")
                 .agg(scenario=("scenario", "first"), time_bin=("time_bin", "first"),
                      start=("time", "min"), end=("time", "max"),
                      n_alerts=("time", "size"), n_alerts_capped=("in_feature_cap", "sum"),
                      n_hosts=("host", "nunique"), n_codes=("short", "nunique"),
                      gt_attack_alerts=("gt_is_attack", "sum"))
                 .reset_index())
    phases = (df[df["gt_is_attack"] == 1].groupby("window_id")["time_label"]
                .agg(lambda x: ",".join(sorted(set(x)))))
    windows["gt_phases"] = windows["window_id"].map(phases).fillna("")
    windows["over_cap"] = windows["n_alerts"] > ALERT_CAP
    return windows


def run_checks(df, windows):
    problems = []
    if len(df) != EXPECTED_TOTAL_ALERTS:
        problems.append(f"alert total {len(df):,} != {EXPECTED_TOTAL_ALERTS:,}")
    if windows["n_alerts"].sum() != len(df):
        problems.append("window alert counts do not add up to the total")
    if windows["n_alerts_capped"].max() > ALERT_CAP:
        problems.append("a window has more than the cap flagged for features")
    if (windows["end"] - windows["start"]).max() >= WINDOW_S:
        problems.append("a window spans 300 s or more")
    if df.groupby("window_id")["scenario"].nunique().max() > 1:
        problems.append("a window contains more than one scenario")
    if windows.duplicated(["scenario", "time_bin"]).any():
        problems.append("more than one window for the same 300 s period")
    ordered = windows.sort_values(["scenario", "window_id"])
    prev_end = ordered.groupby("scenario")["end"].shift()
    if (ordered["start"] < prev_end).any():
        problems.append("windows overlap in time")
    return problems


def main():
    df = pd.read_parquet(DATA_IN)
    df = assign_windows(df)
    windows = summarise_windows(df)

    print(f"=== Settings: window length {WINDOW_S} s, one window per period, "
          f"features capped at the first {ALERT_CAP} alerts ===\n")

    windows["has_attack_alerts"] = windows["gt_attack_alerts"] > 0
    per_scenario = (windows.groupby("scenario")
                      .agg(windows=("window_id", "size"), over_cap=("over_cap", "sum"),
                           windows_with_attack_alerts=("has_attack_alerts", "sum"),
                           median_alerts=("n_alerts", "median"), max_alerts=("n_alerts", "max")))
    per_scenario.loc["ALL"] = [len(windows), int(windows["over_cap"].sum()),
                               int(windows["has_attack_alerts"].sum()),
                               windows["n_alerts"].median(), windows["n_alerts"].max()]
    per_scenario = per_scenario.astype({"windows": int, "over_cap": int,
                                        "windows_with_attack_alerts": int, "max_alerts": int})
    windows = windows.drop(columns=["has_attack_alerts"])
    print("=== Windows per scenario ===")
    print(per_scenario.to_string(), "\n")
    print("over_cap = windows with more than the cap; only their first "
          f"{ALERT_CAP} alerts will be used for features.")
    print("windows_with_attack_alerts uses time_label (ground truth) as a preview only.\n")

    print("=== Alerts per window (all scenarios) ===")
    print(windows["n_alerts"].describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]).round(1).to_string(), "\n")
    dropped = int((~df["in_feature_cap"]).sum())
    print(f"Alerts beyond the cap (kept in the data, excluded from feature calculation): "
          f"{dropped:,} ({100 * dropped / len(df):.1f}% of all alerts)\n")

    problems = run_checks(df, windows)
    print("=== Checks ===")
    if problems:
        for p in problems:
            print("FAILED:", p)
    else:
        print("All checks passed: every alert is in exactly one window, one window per 300 s period, "
              f"at most {ALERT_CAP} alerts per window flagged for features, no window mixes scenarios, "
              "no windows overlap.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per_scenario.to_csv(RESULTS_DIR / "windows_per_scenario.csv")
    df.drop(columns=["time_bin", "pos_in_window"]).to_parquet(ALERTS_OUT, index=False)
    windows.to_parquet(WINDOWS_OUT, index=False)
    print(f"\nSaved {ALERTS_OUT}, {WINDOWS_OUT} and {RESULTS_DIR / 'windows_per_scenario.csv'}")


if __name__ == "__main__":
    main()
