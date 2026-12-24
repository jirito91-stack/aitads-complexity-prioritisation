from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

S5 = Path("results/stage5")
S3 = Path("results/stage3")
OUT = Path("results/figures")

NAVY, GREEN, GREY, RED, LIGHT = "#1F3B57", "#3E7C4A", "#9A9A9A", "#B24444", "#DCE8F2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def system_diagram():
    stages = [
        ("Stage 1\nDataset", "AIT-ADS\n(8 scenarios)\nanalyze.py\n2,655,821 alerts"),
        ("Stage 2\nIncident windows", "300 s windows,\none per period\n9,415 windows\nfeature cap:\n1,000 alerts"),
        ("Stage 3\nComplexity labels", "stage mapping\n+ 60-min context:\n>= 2 stages\n(>= 3 alerts each)\n>= 2 hosts\n30 Complex"),
        ("Stage 4\nFeatures", "individual-alert:\n7 features\n\nshort-window:\n10 features"),
        ("Stage 5\nClassifiers", "Random Forest\n(individual-alert)\nRandom Forest\n(short-window)\nseverity-tier\nbaseline"),
        ("Stage 6\nEvaluation", "leave-one-\nscenario-out CV\nmacro-F1, precision,\nrecall, avg. precision\nWilcoxon test"),
    ]
    fig, ax = plt.subplots(figsize=(15, 5.4))
    ax.set_xlim(-0.1, 15.3)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    w, gap, x0 = 2.2, 0.32, 0.2
    for i, (title, body) in enumerate(stages):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 3.3), w, 1.1, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    fc=NAVY, ec=NAVY))
        ax.text(x + w / 2, 3.85, title, ha="center", va="center", color="white", fontsize=10.5,
                weight="bold", linespacing=1.3)
        ax.add_patch(FancyBboxPatch((x, 0.85), w, 2.3, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    fc=LIGHT, ec=NAVY, lw=1))
        ax.text(x + w / 2, 2.0, body, ha="center", va="center", fontsize=9, linespacing=1.35)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.03, 3.85), (x + w + gap - 0.03, 3.85),
                                         arrowstyle="-|>", mutation_scale=14, color=NAVY, lw=1.6))
    ax.text(7.5, 0.35, "Routing output: each held-out window is routed ESCALATE or ROUTINE in a priority queue, "
                       "with per-window feature-contribution explanations", ha="center", fontsize=10,
            style="italic", color=NAVY)
    ax.text(7.5, 4.95, "Implemented pipeline", ha="center", fontsize=13, weight="bold", color=NAVY)
    fig.savefig(OUT / "fig_system_diagram.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def per_fold_chart():
    main = pd.read_csv(S5 / "per_fold_results.csv")
    rob = pd.read_csv(S5 / "robustness_per_fold.csv")
    sw = main[main["condition"] == "short_window"].set_index("fold")["macro_f1"]
    ia = rob[rob["variant"] == "alert_max_tuned"].set_index("fold")["macro_f1"]
    bl = main[main["condition"] == "severity_baseline_high"].set_index("fold")["macro_f1"]
    folds = list(sw.index)
    data = pd.DataFrame({"Short-window classifier": sw, "Individual-alert classifier (tuned threshold)": ia.reindex(folds),
                         "Severity baseline (High)": bl.reindex(folds)})
    data.loc["Mean"] = data.mean()
    x = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, (col, colour) in enumerate(zip(data.columns, [NAVY, GREEN, GREY])):
        ax.bar(x + (i - 1) * 0.27, data[col], 0.27, label=col, color=colour)
    for i, v in enumerate(data.loc["Mean"]):
        ax.text(x[-1] + (i - 1) * 0.27, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.axvline(len(folds) - 0.5, color="black", lw=0.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(data.index, rotation=0)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.08)
    ax.set_title("Macro-F1 per held-out scenario (leave-one-scenario-out cross-validation)")
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_results_per_fold.png", dpi=220)
    plt.close(fig)
    return data


def escalation_chart():
    pooled = pd.read_csv(S5 / "pooled_results.csv").set_index("condition")
    rpool = pd.read_csv(S5 / "robustness_pooled.csv").set_index("variant")
    rows = [
        ("Short-window classifier", int(pooled.loc["short_window", "tp"] + pooled.loc["short_window", "fp"]),
         int(pooled.loc["short_window", "tp"]), NAVY),
        ("Individual-alert classifier\n(tuned threshold)", int(rpool.loc["alert_max_tuned", "flagged"]),
         int(rpool.loc["alert_max_tuned", "tp"]), GREEN),
        ("Individual-alert classifier\n(default 0.5 threshold)",
         int(pooled.loc["individual_alert", "tp"] + pooled.loc["individual_alert", "fp"]),
         int(pooled.loc["individual_alert", "tp"]), "#8FB996"),
        ("Severity baseline (High)",
         int(pooled.loc["severity_baseline_high", "tp"] + pooled.loc["severity_baseline_high", "fp"]),
         int(pooled.loc["severity_baseline_high", "tp"]), GREY),
    ]
    fig, ax = plt.subplots(figsize=(10, 4))
    y = np.arange(len(rows))[::-1]
    for yi, (name, flagged, correct, colour) in zip(y, rows):
        ax.barh(yi, flagged, color=colour, height=0.6)
        ax.text(flagged + 60, yi, f"{flagged:,} escalated ({correct} of 30 Complex caught)",
                va="center", fontsize=9.5)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Windows escalated across all 8 held-out scenarios (out of 9,415)")
    ax.set_xlim(0, max(r[1] for r in rows) * 1.55)
    ax.set_title("Analyst workload: windows escalated to catch the 30 Complex windows")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_windows_escalated.png", dpi=220)
    plt.close(fig)
    return rows


def sensitivity_chart():
    s = pd.read_csv(S3 / "context_label_settings.csv")
    names = {"s50_h60_k3": "Final\n60 min, k=3", "s50_h60_k1": "60 min\nk=1", "s50_h60_k2": "60 min\nk=2",
             "s50_h60_k5": "60 min\nk=5", "s50_h30_k3": "30 min\nk=3", "s50_h120_k3": "120 min\nk=3",
             "s20_h60_k3": "20% codes\n60 min, k=3"}
    s = s[s["variant"].isin(names)].copy()
    s["name"] = s["variant"].map(names)
    s = s.set_index("variant")
    s = s.loc[[v for v in names if v in s.index]]
    x = np.arange(len(s))
    fig, ax1 = plt.subplots(figsize=(11, 4.6))
    colours = [NAVY if v == "s50_h60_k3" else "#7F97B0" for v in s.index]
    ax1.bar(x, s["complex_windows"], color=colours, width=0.55)
    ax1.set_ylabel("Complex windows (bars)")
    for xi, (cw, none) in enumerate(zip(s["complex_windows"], s["scenarios_without_complex"])):
        label = f"{int(cw)}" + (f"\n{int(none)} scen. empty" if none else "")
        ax1.text(xi, cw + s["complex_windows"].max() * 0.02, label, ha="center", fontsize=8.5)
    ax2 = ax1.twinx()
    ax2.plot(x, s["complex_in_main_attack_%"], "o-", color=RED, lw=1.8)
    ax2.set_ylabel("Complex windows inside the real attack, % (line)", color=RED)
    ax2.set_ylim(0, 105)
    ax1.set_xticks(x)
    ax1.set_xticklabels(s["name"])
    ax1.set_ylim(0, s["complex_windows"].max() * 1.25)
    ax1.set_title("Sensitivity of the context-based labels to the labelling settings")
    fig.tight_layout()
    fig.savefig(OUT / "fig_label_sensitivity.png", dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    system_diagram()
    folds = per_fold_chart()
    rows = escalation_chart()
    sensitivity_chart()
    folds.round(3).to_csv(OUT / "table_macro_f1_per_fold.csv")

    print("Saved to results/figures/:")
    print("  fig_system_diagram.png     -> Chapter 3.1 (compulsory system diagram); poster centre")
    print("  fig_results_per_fold.png   -> Chapter 4.2 results; poster results section")
    print("  fig_windows_escalated.png  -> Chapter 4.3 discussion (alert fatigue); poster headline")
    print("  fig_label_sensitivity.png  -> Chapter 4.1 / 4.4 (labelling deviation and its sensitivity)")
    print("  table_macro_f1_per_fold.csv -> source numbers for the per-fold table in Chapter 4.2\n")
    print("Macro-F1 per fold:")
    print(folds.round(3).to_string(), "\n")
    print("Windows escalated (pooled):")
    for name, flagged, correct, _ in rows:
        print(f"  {name.replace(chr(10), ' '):45s} {flagged:6,d} escalated, {correct} of 30 caught")


if __name__ == "__main__":
    main()
