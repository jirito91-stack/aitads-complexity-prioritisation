from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("data/alerts_schema.parquet")
OUT_DIR = Path("results/stage2")
PCTS = [50, 75, 90, 95, 99]
CANDIDATE_WINDOWS = [60, 300, 900, 1800, 3600]


def gap_table(df, label):
    rows = []
    for scenario, grp in df.groupby("scenario"):
        gaps = np.diff(np.sort(grp["time"].to_numpy()))
        if len(gaps) == 0:
            continue
        row = {"scenario": scenario, "alerts": len(grp),
               "zero_gap_%": round(100 * np.mean(gaps == 0), 1)}
        for p in PCTS:
            row[f"p{p}_s"] = float(np.percentile(gaps, p))
        row["max_s"] = int(gaps.max())
        rows.append(row)
    table = pd.DataFrame(rows)
    print(f"=== Inter-arrival gaps (seconds) - {label} ===")
    print(table.to_string(index=False), "\n")
    return table


def window_size_table(df):
    rows = []
    for w in CANDIDATE_WINDOWS:
        counts = []
        for _, grp in df.groupby("scenario"):
            t = grp["time"].to_numpy()
            bins = (t - t.min()) // w
            counts.append(np.bincount(bins))
        c = np.concatenate(counts)
        c = c[c > 0]
        rows.append({"window_s": w, "non_empty_windows": len(c),
                     "median_alerts": float(np.median(c)),
                     "p95_alerts": float(np.percentile(c, 95)),
                     "p99_alerts": float(np.percentile(c, 99)),
                     "max_alerts": int(c.max())})
    table = pd.DataFrame(rows)
    print("=== Alerts per non-empty window, by candidate window length ===")
    print(table.to_string(index=False), "\n")
    return table


def plot_gaps(df, path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for scenario, grp in df.groupby("scenario"):
        gaps = np.diff(np.sort(grp["time"].to_numpy()))
        gaps = np.sort(gaps[gaps > 0])
        if len(gaps) == 0:
            continue
        ecdf = np.arange(1, len(gaps) + 1) / len(gaps)
        ax.plot(gaps, ecdf, label=scenario, lw=1.3)
    ax.set_xscale("log")
    ax.set_xlabel("Gap between consecutive alerts (seconds, log scale, zero gaps excluded)")
    ax.set_ylabel("Cumulative proportion of gaps")
    ax.set_title("Alert inter-arrival times per AIT-ADS scenario")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA, columns=["scenario", "time", "time_label"])

    all_gaps = gap_table(df, "all alerts")
    attack = df[df["time_label"] != "false_positive"]
    attack_gaps = gap_table(attack, "alerts inside attack phases only")
    windows = window_size_table(df)

    all_gaps.to_csv(OUT_DIR / "gaps_all_alerts.csv", index=False)
    attack_gaps.to_csv(OUT_DIR / "gaps_attack_phases.csv", index=False)
    windows.to_csv(OUT_DIR / "alerts_per_window.csv", index=False)
    plot_gaps(df, OUT_DIR / "interarrival_ecdf.png")
    print(f"Saved tables and plot to {OUT_DIR}/")


if __name__ == "__main__":
    main()
