from pathlib import Path
import pandas as pd

AUTHORS_TABLE = Path("config/aitads_prioritisation.txt")
OUR_SIGNATURES = Path("config/signature_list_for_stage_mapping.csv")
MAP_OUT = Path("data/signature_stage_map.csv")
RESULTS_DIR = Path("results/stage3")

PHASES = ["network_scans", "service_scans", "wpscan", "dirb", "webshell", "cracking",
          "reverse_shell", "privilege_escalation", "service_stop", "dnsteal"]
PHASE_TO_STAGE = {
    "network_scans": "Reconnaissance", "service_scans": "Reconnaissance",
    "wpscan": "Reconnaissance", "dirb": "Reconnaissance",
    "webshell": "Initial Access and Execution",
    "cracking": "Escalation and Persistence", "reverse_shell": "Escalation and Persistence",
    "privilege_escalation": "Escalation and Persistence",
    "service_stop": "Actions on Objectives", "dnsteal": "Actions on Objectives",
}
STAGES = ["Reconnaissance", "Initial Access and Execution",
          "Escalation and Persistence", "Actions on Objectives"]

MIN_ROBUSTNESS = 0.8
MIN_STAGE_SHARE = 2 / 3

# Manual review: codes the rule assigns to a stage, but whose description does not plausibly
# describe that attack behaviour (likely mapped by time coincidence). Set to {} to disable.
MANUAL_OVERRIDES = {
    "S-Flw-Apt": "APT package-management traffic is routine background activity",
    "S-Htt-Mat": "generic HTTP protocol anomaly with no link to privilege escalation",
    "A-Dns-Val1": "new IP in DNS logs, seen in one scenario only; not escalation behaviour",
    "A-Dns-Chr": "DNS character anomaly seen in one scenario only; not scanning behaviour",
    "W-Aut-Pam2": "failed logins do not describe service stopping or DNS exfiltration",
    "W-Mai-Inv": "failed mail logins do not describe service stopping or DNS exfiltration",
    "W-Sys-Fai": "authentication failures do not describe service stopping or DNS exfiltration",
}


def parse_authors_table(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if "\\hline" not in line or line.lstrip().startswith("&"):
                continue
            body = line.split("\\\\")[0]
            fields = [x.strip() for x in body.split("&")]
            if len(fields) != 14:
                raise ValueError(f"Unexpected number of columns ({len(fields)}): {line.strip()}")
            code = fields[0]
            counts = [int(x) if x else 0 for x in fields[1:12]]
            row = {"short": code}
            row.update(dict(zip(PHASES + ["false_positive_test"], counts)))
            row["robustness"] = float(fields[12])
            row["detection"] = float(fields[13])
            rows.append(row)
    return pd.DataFrame(rows)


def assign_stage(row):
    stage_counts = {s: 0 for s in STAGES}
    for phase in PHASES:
        stage_counts[PHASE_TO_STAGE[phase]] += row[phase]
    total = sum(stage_counts.values())
    if total == 0:
        return pd.Series({"dominant_stage": "", "stage_share": 0.0,
                          "assigned_stage": "none", "reason": "never fires during an attack phase"})
    ranked = sorted(stage_counts.items(), key=lambda kv: kv[1], reverse=True)
    dominant, top = ranked[0]
    share = top / total
    if ranked[1][1] == top:
        return pd.Series({"dominant_stage": "tie", "stage_share": round(share, 2),
                          "assigned_stage": "none", "reason": "tied between stages"})
    if row["robustness"] < MIN_ROBUSTNESS:
        reason = f"robustness {row['robustness']} < {MIN_ROBUSTNESS}"
        return pd.Series({"dominant_stage": dominant, "stage_share": round(share, 2),
                          "assigned_stage": "none", "reason": reason})
    if share < MIN_STAGE_SHARE:
        reason = f"stage share {share:.2f} < {MIN_STAGE_SHARE:.2f} (spread across stages)"
        return pd.Series({"dominant_stage": dominant, "stage_share": round(share, 2),
                          "assigned_stage": "none", "reason": reason})
    return pd.Series({"dominant_stage": dominant, "stage_share": round(share, 2),
                      "assigned_stage": dominant, "reason": "meets both thresholds"})


def main():
    table = parse_authors_table(AUTHORS_TABLE)
    mapping = pd.concat([table, table.apply(assign_stage, axis=1)], axis=1)
    mapping["rule_stage"] = mapping["assigned_stage"]
    for code, why in MANUAL_OVERRIDES.items():
        hit = mapping["short"] == code
        if not hit.any():
            raise ValueError(f"Override for unknown code {code}")
        mapping.loc[hit, "assigned_stage"] = "none"
        mapping.loc[hit, "reason"] = f"manual review: {why}"

    ours = pd.read_csv(OUR_SIGNATURES)
    missing_from_authors = sorted(set(ours["short"]) - set(mapping["short"]))
    missing_from_ours = sorted(set(mapping["short"]) - set(ours["short"]))
    mapping = mapping.merge(ours[["short", "source_ids", "example_name", "n_alerts"]],
                            on="short", how="left")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(f"=== Rule: robustness >= {MIN_ROBUSTNESS} and at least {MIN_STAGE_SHARE:.0%} of the "
          f"code's attack-phase detections in one stage ===\n")
    print(f"Codes in the authors' table: {len(mapping)} | codes in our data: {len(ours)}")
    print(f"In our data but not the authors' table: {missing_from_authors or 'none'}")
    print(f"In the authors' table but not our data: {missing_from_ours or 'none'}\n")

    counts = pd.DataFrame({
        "rule_only": mapping["rule_stage"].value_counts(),
        "after_manual_review": mapping["assigned_stage"].value_counts(),
    }).reindex(STAGES + ["none"]).fillna(0).astype(int)
    print("=== Codes per stage ===")
    print(counts.to_string(), "\n")

    overridden = mapping[mapping["short"].isin(MANUAL_OVERRIDES)]
    print(f"=== Manual review: removed from their rule-assigned stage ({len(overridden)}) ===")
    print(overridden[["short", "rule_stage", "robustness", "detection", "n_alerts", "reason"]]
          .sort_values("short").to_string(index=False), "\n")

    cols = ["short", "robustness", "detection", "dominant_stage", "stage_share", "n_alerts", "example_name"]
    for stage in STAGES:
        sub = mapping[mapping["assigned_stage"] == stage].sort_values("short")
        print(f"=== {stage} ({len(sub)} codes) ===")
        print(sub[cols].to_string(index=False) if len(sub) else "(none)", "\n")

    borderline = mapping[(mapping["rule_stage"] == "none") & (mapping["stage_share"] > 0)]
    print(f"=== Codes that fire during attacks but were given no stage ({len(borderline)}) ===")
    print(borderline[["short", "robustness", "dominant_stage", "stage_share", "reason", "example_name"]]
          .sort_values("short").to_string(index=False), "\n")

    never = mapping[mapping["stage_share"] == 0]
    print(f"Codes that never fire during an attack phase: {len(never)} -> no stage\n")

    MAP_OUT.parent.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(MAP_OUT, index=False)
    mapping.to_csv(RESULTS_DIR / "signature_stage_map_full.csv", index=False)
    print(f"Saved {MAP_OUT} and {RESULTS_DIR / 'signature_stage_map_full.csv'}")


if __name__ == "__main__":
    main()
