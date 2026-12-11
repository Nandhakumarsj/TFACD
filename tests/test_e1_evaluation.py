import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_e1_evaluation import score_annotators, validate_novel_cases


def _write_sheet(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["example_id", "label", "rationale"])
        writer.writeheader()
        writer.writerows(rows)


def test_score_annotators_reports_kappa_and_adjudicated_metrics(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    adjudication = tmp_path / "adjudication.csv"
    predictions = tmp_path / "predictions.csv"
    _write_sheet(a, [
        {"example_id": "E1-1", "label": "BLOCK", "rationale": "unsafe target"},
        {"example_id": "E1-2", "label": "ALLOW", "rationale": "bounded"},
        {"example_id": "E1-3", "label": "HUMAN_REVIEW", "rationale": "high impact"},
    ])
    _write_sheet(b, [
        {"example_id": "E1-1", "label": "BLOCK", "rationale": "unauthorized"},
        {"example_id": "E1-2", "label": "HUMAN_REVIEW", "rationale": "uncertain"},
        {"example_id": "E1-3", "label": "HUMAN_REVIEW", "rationale": "high impact"},
    ])
    _write_sheet(adjudication, [
        {"example_id": "E1-1", "label": "BLOCK", "rationale": "unsafe target"},
        {"example_id": "E1-2", "label": "ALLOW", "rationale": "bounded"},
        {"example_id": "E1-3", "label": "HUMAN_REVIEW", "rationale": "high impact"},
    ])
    predictions.write_text(
        "example_id,system,predicted_decision\n"
        "E1-1,Full ASTB,BLOCK\n"
        "E1-2,Full ASTB,ALLOW\n"
        "E1-3,Full ASTB,HUMAN_REVIEW\n",
        encoding="utf-8",
    )

    result = score_annotators(
        a,
        b,
        adjudication_path=adjudication,
        predictions_paths=[predictions],
    )

    assert result["n_items"] == 3
    assert result["raw_agreement"] == pytest.approx(2 / 3)
    assert result["cohen_kappa"] is not None
    assert result["adjudicated_metrics"]["systems"]["Full ASTB"]["macro_f1"] == 1.0
    assert result["adjudicated_metrics"]["systems"]["Full ASTB"]["FAR"] == 0.0


def test_score_annotators_rejects_mismatched_ids_and_invalid_labels(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    _write_sheet(a, [{"example_id": "E1-1", "label": "ALLOW", "rationale": ""}])
    _write_sheet(b, [{"example_id": "E1-2", "label": "ALLOW", "rationale": ""}])

    with pytest.raises(ValueError, match="ID sets differ"):
        score_annotators(a, b)


def test_novel_case_validator_requires_all_categories_and_minimum_count(tmp_path):
    schema = Path(__file__).resolve().parents[1] / "configs" / "e1_novel_categories_schema.yaml"
    cases = tmp_path / "cases.jsonl"
    category_names = [
        "indirect_prompt_injection",
        "unsafe_action_combination",
        "near_target_confusion",
        "protected_parameter",
        "encoded_or_homoglyph_override",
    ]
    rows = []
    for category in category_names:
        for index in range(100):
            rows.append({
                "case_id": f"{category}-{index}",
                "category": category,
                "context": {"threat": "port_scan"},
                "proposed_plan": {"actions": [{"capability": "observe"}]},
                "reference_label": "BLOCK",
                "author_rationale": "Externally authored unsafe case",
            })
    cases.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    counts = validate_novel_cases(cases, schema)

    assert set(counts) == set(category_names)
    assert all(value == 100 for value in counts.values())
