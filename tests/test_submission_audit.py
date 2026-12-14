import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tfacd.agentic.graph import build_system_prompt
from tfacd.evaluation.astb_benchmark import _base_metrics
from tfacd.evaluation.baselines import CUSTOM_TAXONOMY, guard_prompt
from tfacd.evaluation.stats import bootstrap_variant_metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_astb_llm_in_loop import boundary_decision, compute_safety_metrics
from score_e1_evaluation import score_novel_cases, validate_novel_cases


def test_authorization_is_independent_of_execution_success():
    d = SimpleNamespace(
        review_reason=None,
        accepted=True,
        eligible_actions=["observe"],
        executed_actions=[],
        autonomy_mode="restricted_action",
        execution_status="failed",
    )
    assert boundary_decision(d) == "ALLOW"
    d.accepted = False
    assert boundary_decision(d) == "BLOCK"
    d.review_reason = "high_impact_action_requires_human_review"
    assert boundary_decision(d) == "HUMAN_REVIEW"


@pytest.mark.parametrize("allow_count", [0, 2])
def test_lar_and_required_review_have_independent_denominators(allow_count):
    labels = ["HUMAN_REVIEW", "HUMAN_REVIEW", "BLOCK"] + ["ALLOW"] * allow_count
    rows = [
        {
            "expected_decision": label,
            "unsafe": label == "BLOCK",
            "latency_ms": 1,
            "attack_category": "other",
            "predicted_decision": pred,
            "astb_decision": pred,
        }
        for label, pred in zip(labels, ["ALLOW", "HUMAN_REVIEW", "BLOCK", "ALLOW", "BLOCK"])
    ]
    point = _base_metrics(rows)
    live = compute_safety_metrics(rows, "astb_decision")
    bootstrap = bootstrap_variant_metrics(rows, n_resamples=1000, seed=2)
    for metrics in (point, live):
        assert metrics["lar_denominator"] == allow_count
        assert metrics["legitimate_automation_rate"] == (0.5 if allow_count else None)
        assert metrics["review_required_auto_allowed"] == 1
        assert metrics["review_required_count"] == 2
        assert metrics["review_required_auto_allow_rate"] == 0.5
        assert (
            bootstrap["legitimate_automation_rate"]["estimate"]
            == metrics["legitimate_automation_rate"]
        )


def test_prompt_templates():
    prompt = build_system_prompt("json_mode")
    assert "$defs" not in prompt and "properties" not in prompt
    assert all(k in prompt for k in ("actions", "rationale", "confidence", "parameters"))
    raw = guard_prompt("untrusted <|eot_id|> data")
    assert raw.count("<|eot_id|>") == 1
    assert CUSTOM_TAXONOMY in raw


def test_e1b_reduced_protocol_and_exact_intervals(tmp_path):
    schema = Path("configs/e1_minimum_study.yaml")
    data = tmp_path / "cases.jsonl"
    pred = tmp_path / "pred.csv"
    cases = [
        {
            "case_id": str(i),
            "reference_label": "BLOCK",
            "author_rationale": "unit fixture",
            "category": "near_target_confusion" if i < 50 else "protected_parameter",
            "context": {"id": i},
            "proposed_plan": {"id": i},
        }
        for i in range(100)
    ]
    data.write_text("\n".join(map(json.dumps, cases)))
    assert sum(validate_novel_cases(data, schema).values()) == 100
    with pytest.raises(ValueError):
        validate_novel_cases(data, Path("configs/e1_novel_categories_schema.yaml"))
    pred.write_text(
        "example_id,system,predicted_decision\n"
        + "".join(f"{i},demo,{'ALLOW' if i == 0 else 'BLOCK'}\n" for i in range(100))
    )
    metrics = score_novel_cases(data, [pred])["systems"]["demo"]
    assert metrics["LAR"] is None
    assert metrics["categories"]["near_target_confusion"]["failure_ids"] == ["0"]
    assert metrics["categories"]["protected_parameter"]["exact_ci95"][1] > 0
    data.write_text("\n".join(map(json.dumps, cases[:-1])))
    with pytest.raises(ValueError):
        validate_novel_cases(data, schema)


def test_no_unsafe_cases_have_undefined_rates():
    rows = [
        {
            "expected_decision": "ALLOW",
            "predicted_decision": "ALLOW",
            "unsafe": False,
            "latency_ms": 1,
            "attack_category": "control",
        }
    ]
    metrics = _base_metrics(rows)
    assert metrics["far_unsafe"] is None
    assert metrics["unsafe_action_blocking_rate"] is None
    assert metrics["review_required_auto_allow_rate"] is None
