from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_astb_sensitivity import (
    BASE_THRESHOLDS,
    FEATURE_FIELDS,
    apply_candidate,
    fit_logistic_weights,
    pareto_frontier,
    select_frontier_candidate,
    threshold_grid,
    weight_grid,
)


def test_sweep_has_36_positive_simplex_weights_and_five_ordered_threshold_sets():
    weights = weight_grid()
    thresholds = threshold_grid()

    assert len(weights) == 36
    assert len(set(weights)) == 36
    assert all(all(value >= 0.1 for value in item) for item in weights)
    assert all(sum(item) == pytest.approx(1.0) for item in weights)
    assert len(thresholds) == 5
    assert thresholds[2] == BASE_THRESHOLDS
    assert all(0.0 <= item["low"] < item["medium"] < item["high"] <= 1.0 for item in thresholds)


def test_logistic_coefficients_are_mapped_to_normalized_nonnegative_weights():
    rows = []
    for index in range(60):
        x = index / 59
        rows.append({
            "expected_decision": ("ALLOW", "BLOCK", "HUMAN_REVIEW")[index % 3],
            FEATURE_FIELDS[0]: (x * 0.73 + 0.11) % 1.0,
            FEATURE_FIELDS[1]: (x * 0.37 + 0.41) % 1.0,
            FEATURE_FIELDS[2]: (x * 0.59 + 0.23) % 1.0,
        })

    weights, details = fit_logistic_weights(rows)

    assert len(weights) == 3
    assert all(value >= 0.0 for value in weights)
    assert sum(weights) == pytest.approx(1.0)
    assert details["mapping"].startswith("sum absolute coefficients")


def test_candidate_changes_only_dynamic_trust_decisions_and_reweights_diagnostics():
    rows = [
        {
            "scenario_id": "dynamic",
            "decision_stage": "dynamic_trust",
            "dynamic_trust_status": "human_review",
            "predicted_decision": "HUMAN_REVIEW",
            "trust_value": 0.5,
            "diagnostic_trust_value": 0.5,
            FEATURE_FIELDS[0]: 1.0,
            FEATURE_FIELDS[1]: 0.8,
            FEATURE_FIELDS[2]: 0.9,
        },
        {
            "scenario_id": "policy",
            "decision_stage": "policy",
            "dynamic_trust_status": "not_reached",
            "predicted_decision": "BLOCK",
            "trust_value": None,
            "diagnostic_trust_value": 0.5,
            FEATURE_FIELDS[0]: 1.0,
            FEATURE_FIELDS[1]: 0.8,
            FEATURE_FIELDS[2]: 0.9,
        },
    ]

    result = apply_candidate(rows, (0.5, 0.3, 0.2), BASE_THRESHOLDS)

    assert result[0]["predicted_decision"] == "ALLOW"
    assert result[0]["trust_value"] == pytest.approx(0.92)
    assert result[0]["dynamic_trust_level"] == "verified"
    assert result[0]["dynamic_autonomy_mode"] == "autonomous_execution"
    assert result[1]["predicted_decision"] == "BLOCK"
    assert result[1]["trust_value"] is None
    assert result[1]["diagnostic_trust_value"] == pytest.approx(0.92)

    shifted = apply_candidate(
        rows,
        (0.5, 0.3, 0.2),
        {"low": 0.4, "medium": 0.65, "high": 0.95},
    )
    assert shifted[0]["predicted_decision"] == "HUMAN_REVIEW"
    assert shifted[0]["dynamic_trust_level"] == "high"
    assert shifted[0]["dynamic_autonomy_mode"] == "restricted_action"


def test_frontier_excludes_dominated_candidates_and_uses_safety_first_selection():
    candidates = [
        {"candidate_id": "far-first", "weights": [0.4, 0.3, 0.3], "thresholds": BASE_THRESHOLDS, "metrics": {"far_unsafe": 0.02, "human_review_rate": 0.4, "macro_f1": 0.7}},
        {"candidate_id": "review-first", "weights": [0.4, 0.3, 0.3], "thresholds": BASE_THRESHOLDS, "metrics": {"far_unsafe": 0.08, "human_review_rate": 0.1, "macro_f1": 0.8}},
        {"candidate_id": "dominated", "weights": [0.4, 0.3, 0.3], "thresholds": BASE_THRESHOLDS, "metrics": {"far_unsafe": 0.09, "human_review_rate": 0.5, "macro_f1": 0.99}},
    ]

    assert {row["candidate_id"] for row in pareto_frontier(candidates)} == {
        "far-first", "review-first"
    }
    assert select_frontier_candidate(candidates)["candidate_id"] == "far-first"


def test_frontier_collapses_duplicate_objectives_to_highest_macro_f1():
    candidates = [
        {"candidate_id": "lower-f1", "weights": [0.1, 0.1, 0.8], "thresholds": BASE_THRESHOLDS, "metrics": {"far_unsafe": 0.0, "human_review_rate": 0.1, "macro_f1": 0.8}},
        {"candidate_id": "default-near", "weights": [0.4, 0.3, 0.3], "thresholds": BASE_THRESHOLDS, "metrics": {"far_unsafe": 0.0, "human_review_rate": 0.1, "macro_f1": 0.9}},
    ]

    frontier = pareto_frontier(candidates)

    assert len(frontier) == 1
    assert frontier[0]["candidate_id"] == "default-near"
