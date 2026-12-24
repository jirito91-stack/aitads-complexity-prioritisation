"""Figure: mean feature importance of the short-window classifier across the eight LOSO-CV folds.

Reads results/stage5/window_feature_importance.csv (written by stage5_train_evaluate.py)
and saves results/figures/fig_feature_importance.png plus a CSV of mean and std.
Run from the Implementation folder:  py -3.14 -X utf8 src\\stage7_feature_importance.py
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S5 = Path("results/stage5")
OUT = Path("results/figures")
NAVY, LIGHT = "#1F3B57", "#7F97B2"

imp = pd.read_csv(S5 / "window_feature_importance.csv", index_col=0)   # rows = features, cols = folds
summary = pd.DataFrame({"mean": imp.mean(axis=1), "std": imp.std(axis=1)}).sort_values("mean")

OUT.mkdir(parents=True, exist_ok=True)
summary.sort_values("mean", ascending=False).round(3).to_csv(OUT / "feature_importance_summary.csv")

fig, ax = plt.subplots(figsize=(8, 4.6))
colours = [NAVY if f == summary["mean"].idxmax() else LIGHT for f in summary.index]
ax.barh(summary.index, summary["mean"], xerr=summary["std"], color=colours,
        error_kw={"ecolor": "#555555", "capsize": 3, "lw": 1})
for y, (m, s) in enumerate(zip(summary["mean"], summary["std"])):
    ax.text(m + s + 0.008, y, f"{m:.3f}", va="center", fontsize=9)
ax.set_xlabel("Mean feature importance across the eight folds (error bars = standard deviation)")
ax.set_xlim(0, (summary["mean"] + summary["std"]).max() * 1.18)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_feature_importance.png", dpi=300)

print("Mean feature importance (sums to 1 within each fold):")
print(summary.sort_values("mean", ascending=False).round(3).to_string())
print(f"\nSaved {OUT / 'fig_feature_importance.png'} and {OUT / 'feature_importance_summary.csv'}")
