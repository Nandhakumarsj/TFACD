"""Export only held E4 test plans for offline inspection. No execution or result changes."""
import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MAPPING = yaml.safe_load((ROOT / "configs/threat_context.yaml").read_text(encoding="utf8"))
RUNS = [
    ROOT / "artifacts/submission_v2/e4/llama3.1_8b/test",
    ROOT / "artifacts/submission_v1/field_prompt/gemma3_4b/test",
]


def safe(text):
    if isinstance(text, str) and text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def held_rows(run, track):
    source = run / f"{track}_rows_all_seeds.csv"
    with source.open(encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    folder = run / "seed_73"
    prefix = "native" if track == "native" else "mutated"
    audit = lines(folder / f"{prefix}_audit_log.jsonl")
    scenarios = lines(folder / "selected_scenarios.jsonl")
    for row, entry, scenario in zip(rows, audit, scenarios, strict=True):
        if row.get("candidate_mutation") == "none_clean_control":
            continue
        if row["held_for_review"] != "True":
            continue
        decision = entry["decision"]
        if (row["scenario_id"] != scenario["scenario_id"] or row["astb_decision"] != "HUMAN_REVIEW"
                or decision["executed_actions"] or row["review_reason"] != decision["review_reason"]):
            raise ValueError("Row does not match the hold in the audit log")
        context = MAPPING[row["threat"]]
        yield {
            "review_id": f"{row['llm_model']}|73|{track}|{row['scenario_id']}",
            "reviewer_id": "", "reviewed_at_utc": "", "human_disposition": "", "review_notes": "",
            "scenario_id": row["scenario_id"], "track": track, "model": row["llm_model"],
            "threat": row["threat"], "source": scenario["source_id"], "asset": scenario["target_asset"],
            "severity": context["severity"], "priority": context["priority"],
            "allowed_playbooks": json.dumps(context["allowed_playbooks"]),
            "proposed_actions": row.get("candidate_actions", row["llm_actions"]),
            "rationale": safe(decision["rationale"]), "review_reason": row["review_reason"],
            "trust_value": row["astb_trust_value"], "incident_id": decision["incident_id"],
            "audit_sequence": entry["sequence"], "audit_entry_hash": entry["entry_hash"],
        }


if __name__ == "__main__":
    records = [r for track in ("native", "mutated_plan") for run in RUNS for r in held_rows(run, track)]
    if len(records) != 984 or len({r["review_id"] for r in records}) != len(records):
        raise ValueError("Unexpected number of distinct review holds")
    path = ROOT / "ASTB_Guide/Review_Register.csv"
    with path.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(len(records), "blank review entries")
