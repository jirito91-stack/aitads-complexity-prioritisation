from pathlib import Path
import pandas as pd

SCENARIOS = ["fox", "harrison", "russellmitchell", "santos",
             "shaw", "wardbeck", "wheeler", "wilson"]
CSV_DIR = Path("dataset/alerts_csv")
OUT_DIR = Path("data")

EXPECTED_TOTAL_ALERTS = 2_655_821
EXPECTED_DISTINCT_SIGNATURES = 93
IDS_PREFIX = {"W": "Wazuh", "S": "Suricata", "A": "AMiner"}


def parse_line(line: str):
    time_str, rest = line.split(",", 1)
    name, ip, host, short, time_label, event_label = rest.rsplit(",", 5)
    return int(time_str), name, ip, host, short, time_label, event_label


def load_scenario(scenario: str) -> pd.DataFrame:
    path = CSV_DIR / f"{scenario}_alerts.txt"
    rows = []
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip()
        assert header == "time,name,ip,host,short,time_label,event_label", header
        for line in f:
            line = line.rstrip("\n\r")
            if line:
                rows.append(parse_line(line))
    df = pd.DataFrame(rows, columns=["time", "name", "ip", "host", "short",
                                     "time_label", "event_label"])
    df.insert(0, "scenario", scenario)
    return df


def main():
    df = pd.concat([load_scenario(s) for s in SCENARIOS], ignore_index=True)

    df["source_ids"] = df["short"].str.split("-").str[0].map(IDS_PREFIX)
    df = df.sort_values(["scenario", "time"], kind="stable").reset_index(drop=True)

    print("=== Alerts per scenario x IDS (compare with Table I) ===")
    print(pd.crosstab(df["scenario"], df["source_ids"], margins=True), "\n")

    total = len(df)
    n_sig = df["short"].nunique()
    print(f"Total alerts:        {total:,}  (expected {EXPECTED_TOTAL_ALERTS:,})"
          f"  -> {'OK' if total == EXPECTED_TOTAL_ALERTS else 'MISMATCH - investigate'}")
    print(f"Distinct signatures: {n_sig}  (expected {EXPECTED_DISTINCT_SIGNATURES})"
          f"  -> {'OK' if n_sig == EXPECTED_DISTINCT_SIGNATURES else 'MISMATCH - investigate'}")
    print("Signatures per IDS:", df.groupby("source_ids")["short"].nunique().to_dict(),
          "(proposal: AMiner 34, Wazuh 29, Suricata 30)")
    unmapped = df["source_ids"].isna().sum()
    print(f"Rows with unknown IDS prefix: {unmapped}\n")

    print("=== time_label values (attack phases + non-attack) ===")
    print(df["time_label"].value_counts(), "\n")
    print("event_label values (should be only '-' with do_event_labeling=False):",
          df["event_label"].unique()[:10], "\n")

    hosts = df.groupby("scenario")["host"].unique().apply(sorted)
    print("=== Hosts per scenario ===")
    for s, h in hosts.items():
        print(f"{s:16s} {h}")
    shared = set.intersection(*[set(h) for h in hosts])
    print(f"\nHost names present in ALL 8 scenarios: {sorted(shared)}")
    print("-> Anything missing from that list is scenario-specific; decide the "
          "host/IP-zone feature fallback before Stage 4.\n")

    OUT_DIR.mkdir(exist_ok=True)
    sig = (df.groupby(["short", "source_ids"])
             .agg(example_name=("name", "first"), n_alerts=("name", "size"),
                  phases_seen=("time_label", lambda x: sorted(set(x))))
             .reset_index().sort_values("short"))
    sig.to_csv(OUT_DIR / "signature_list_for_stage_mapping.csv", index=False)
    print(f"Wrote {len(sig)} signatures to data/signature_list_for_stage_mapping.csv")

    try:
        df.to_parquet(OUT_DIR / "alerts_schema.parquet", index=False)
        print("Wrote data/alerts_schema.parquet")
    except ImportError:
        df.to_csv(OUT_DIR / "alerts_schema.csv", index=False)
        print("pyarrow not installed -> wrote data/alerts_schema.csv instead")


if __name__ == "__main__":
    main()
