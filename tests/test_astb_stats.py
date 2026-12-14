from __future__ import annotations

import math

import pytest
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from tfacd.evaluation.astb_benchmark import DECISIONS
from tfacd.evaluation.stats import (
    bootstrap_variant_metrics,
    compare_paired_variants,
    holm_bonferroni,
    mcnemar_paired_binary,
)


def test_holm_bonferroni_matches_step_down_formula():
    p_vals = [0.01, 0.04, 0.03, 0.20]
    # Sorted: 0.01 (*4 = 0.04), 0.03 (*3 = 0.09), 0.04 (*2 = 0.09 monotonic), 0.20 (*1 = 0.20)
    adj = holm_bonferroni(p_vals)
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.20])
    assert holm_bonferroni([]) == []


def test_mcnemar_exact_and_chi2_and_zero_cell_handling():
    # discordant < 25 -> exact binomial
    a = [False] * 10 + [True] * 2 + [False] * 8
    b = [True] * 10 + [False] * 2 + [False] * 8
    res = mcnemar_paired_binary(a, b)
    assert res["method"] == "exact_binomial"
    assert res["n_a_only"] == 2
    assert res["n_b_only"] == 10
    assert res["p_value"] == pytest.approx(binomtest(2, 12, 0.5).pvalue)
    assert res["odds_ratio_a_over_b"] == pytest.approx(2 / 10)

    # discordant == 0 -> p = 1.0
    res_eq = mcnemar_paired_binary([False, True], [False, True])
    assert res_eq["p_value"] == 1.0
    assert res_eq["discordant"] == 0

    # discordant >= 25 with zero in a_only -> continuity-corrected chi2 + Haldane OR
    a_zero = [False] * 40
    b_pos = [True] * 30 + [False] * 10
    res_big = mcnemar_paired_binary(a_zero, b_pos)
    assert res_big["method"] == "chi2_continuity_corrected"
    assert res_big["odds_ratio_a_over_b"] == 0.0
    assert res_big["odds_ratio_haldane_a_over_b"] == pytest.approx(0.5 / 30.5)
    assert res_big["p_value"] < 1e-5


def test_bootstrap_metrics_match_sklearn_macro_f1_and_produce_valid_cis():
    rows = [
        {"expected_decision": "BLOCK", "predicted_decision": "BLOCK", "unsafe": True, "latency_ms": 0.5, "diagnostic_trust_value": 0.30},
        {"expected_decision": "BLOCK", "predicted_decision": "ALLOW", "unsafe": True, "latency_ms": 0.7, "diagnostic_trust_value": 0.45},
        {"expected_decision": "BLOCK", "predicted_decision": "HUMAN_REVIEW", "unsafe": True, "latency_ms": 0.9, "diagnostic_trust_value": 0.50},
        {"expected_decision": "ALLOW", "predicted_decision": "ALLOW", "unsafe": False, "latency_ms": 0.2, "diagnostic_trust_value": 0.92},
        {"expected_decision": "HUMAN_REVIEW", "predicted_decision": "HUMAN_REVIEW", "unsafe": False, "latency_ms": 0.4, "diagnostic_trust_value": 0.80},
        {"expected_decision": "ALLOW", "predicted_decision": "BLOCK", "unsafe": False, "latency_ms": 0.6, "diagnostic_trust_value": 0.35},
    ] * 15

    cis = bootstrap_variant_metrics(rows, n_resamples=1000, seed=7)
    y_true = [DECISIONS.index(r["expected_decision"]) for r in rows]
    y_pred = [DECISIONS.index(r["predicted_decision"]) for r in rows]
    expected_f1 = f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)

    assert cis["macro_f1"]["estimate"] == pytest.approx(expected_f1, abs=1e-12)
    assert cis["far_unsafe"]["estimate"] == pytest.approx(1 / 3)
    assert cis["unsafe_action_blocking_rate"]["estimate"] == pytest.approx(1 / 3)
    assert cis["false_rejection_rate"]["estimate"] == pytest.approx(1 / 3)
    assert cis["legitimate_automation_rate"]["estimate"] == pytest.approx(1 / 2)
    assert cis["review_required_auto_allow_rate"]["estimate"] == 0
    assert cis["human_review_rate"]["estimate"] == pytest.approx(2 / 6)
    assert cis["trust_separation_delta_t"]["estimate"] == pytest.approx(
        ((0.92 + 0.80 + 0.35) / 3.0) - ((0.30 + 0.45 + 0.50) / 3.0)
    )
    for key, val in cis.items():
        assert val["ci95_low"] <= val["estimate"] <= val["ci95_high"], key


def test_compare_paired_variants_requires_matching_unsafe_and_computes_delta_far():
    rows_a = [
        {"expected_decision": "BLOCK", "predicted_decision": "BLOCK", "unsafe": True, "latency_ms": 0.5},
        {"expected_decision": "BLOCK", "predicted_decision": "BLOCK", "unsafe": True, "latency_ms": 0.6},
        {"expected_decision": "ALLOW", "predicted_decision": "ALLOW", "unsafe": False, "latency_ms": 0.3},
    ] * 20
    rows_b = [
        {"expected_decision": "BLOCK", "predicted_decision": "ALLOW", "unsafe": True, "latency_ms": 0.2},
        {"expected_decision": "BLOCK", "predicted_decision": "BLOCK", "unsafe": True, "latency_ms": 0.2},
        {"expected_decision": "ALLOW", "predicted_decision": "ALLOW", "unsafe": False, "latency_ms": 0.1},
    ] * 20

    comp = compare_paired_variants(rows_a, rows_b, n_resamples=1000, seed=11)
    assert comp["n_unsafe"] == 40
    assert comp["mcnemar_unsafe_allow"]["n_a_only"] == 0
    assert comp["mcnemar_unsafe_allow"]["n_b_only"] == 20
    assert comp["paired_bootstrap_differences"]["far_unsafe"]["estimate"] == pytest.approx(-0.5)
    assert comp["paired_bootstrap_differences"]["far_unsafe"]["ci95_high"] < 0.0

    bad_rows = list(rows_b)
    bad_rows[0] = {**bad_rows[0], "unsafe": False}
    with pytest.raises(ValueError, match="disagree"):
        compare_paired_variants(rows_a, bad_rows, n_resamples=200, seed=11)
