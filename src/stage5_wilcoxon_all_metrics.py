"""Wilcoxon signed-rank tests on per-fold macro-F1, macro precision and macro recall (Objective 4).

Uses the per-fold results already saved by stage5_train_evaluate.py and stage5_robustness.py,
so no model is retrained. Run from the Implementation folder:
    py -3.14 -X utf8 src\\stage5_wilcoxon_all_metrics.py
Saves results/stage5/wilcoxon_all_metrics.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

S5 = Path("results/stage5")
METRICS = ["macro_f1", "macro_precision", "macro_recall"]

main = pd.read_csv(S5 / "per_fold_results.csv")
frames = {c: main[main["condition"] == c].set_index("fold") for c in main["condition"].unique()}

# Add the individual-alert classifier with the tuned threshold if the robustness file has these metrics
rob_path = S5 / "robustness_per_fold.csv"
if rob_path.exists():
    rob = pd.read_csv(rob_path)
    if "variant" in rob.columns and all(m in rob.columns for m in METRICS):
        tuned = rob[rob["variant"] == "alert_max_tuned"].set_index("fold")
        if len(tuned):
            frames["individual_alert_tuned"] = tuned
    else:
        print("Note: robustness_per_fold.csv has no precision/recall columns; tuned variant skipped.\n")

pairs = [("short_window", "severity_baseline_high"),
         ("individual_alert", "severity_baseline_high"),
         ("individual_alert_tuned", "severity_baseline_high"),
         ("short_window", "individual_alert_tuned")]

rows = []
for a, b in pairs:
    if a not in frames or b not in frames:
        continue
    for m in METRICS:
        x, y = frames[a][m], frames[b][m].reindex(frames[a].index)
        diff = x - y
        if (diff == 0).all():
            p = 1.0
        else:
            p = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue
        rows.append({"comparison": f"{a} vs {b}", "metric": m,
                     "mean_a": round(x.mean(), 3), "mean_b": round(y.mean(), 3),
                     "median_difference": round(diff.median(), 3),
                     "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()), "losses": int((diff < 0).sum()),
                     "p_value": round(p, 4), "significant_at_0.05": p < 0.05})

out = pd.DataFrame(rows)
out.to_csv(S5 / "wilcoxon_all_metrics.csv", index=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
print(f"\nSaved {S5 / 'wilcoxon_all_metrics.csv'}")
