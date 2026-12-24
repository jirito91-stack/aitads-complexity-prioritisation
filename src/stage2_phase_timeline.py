from pathlib import Path
import pandas as pd

DATA = Path("data/alerts_schema.parquet")
OUT_DIR = Path("results/stage2")


def fmt(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA, columns=["scenario", "time", "host", "time_label"])
    attack = df[df["time_label"] != "false_positive"]

    rows = []
    for scenario, grp in attack.groupby("scenario"):
        phases = (grp.groupby("time_label")
                     .agg(start=("time", "min"), end=("time", "max"),
                          alerts=("time", "size"), hosts=("host", "nunique"))
                     .sort_values("start").reset_index())
        prev_end = None
        print(f"\n=== {scenario} ===")
        print(f"{'phase':22s}{'start':>12s}{'duration':>12s}{'gap_before':>14s}"
              f"{'alerts':>10s}{'hosts':>7s}")
        t0 = phases["start"].min()
        for _, p in phases.iterrows():
            gap = None if prev_end is None else p["start"] - prev_end
            print(f"{p['time_label']:22s}{fmt(p['start'] - t0):>12s}"
                  f"{fmt(p['end'] - p['start']):>12s}"
                  f"{('-' if gap is None else ('overlap' if gap < 0 else fmt(gap))):>14s}"
                  f"{p['alerts']:>10,d}{p['hosts']:>7d}")
            rows.append({"scenario": scenario, "phase": p["time_label"],
                         "start_offset_s": int(p["start"] - t0),
                         "duration_s": int(p["end"] - p["start"]),
                         "gap_before_s": None if gap is None else int(gap),
                         "alerts": int(p["alerts"]), "hosts": int(p["hosts"])})
            prev_end = max(prev_end, p["end"]) if prev_end is not None else p["end"]
        print(f"Whole attack: {fmt(phases['end'].max() - t0)} from first to last attack-phase alert")

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "attack_phase_timeline.csv", index=False)

    gaps = table["gap_before_s"].dropna()
    gaps = gaps[gaps >= 0]
    print("\n=== Gaps between consecutive attack phases (all scenarios) ===")
    print(gaps.describe(percentiles=[0.25, 0.5, 0.75, 0.9]).round(0).to_string())
    print(f"\nSaved {OUT_DIR / 'attack_phase_timeline.csv'}")


if __name__ == "__main__":
    main()
