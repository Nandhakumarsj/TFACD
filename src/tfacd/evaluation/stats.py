"""Paired statistical tests and scenario-level bootstrap confidence intervals (E6).

Implements:
- Paired McNemar's test on per-scenario binary unsafe-allowed decisions
  (exact binomial when discordant count < 25; continuity-corrected chi-squared otherwise,
  plus exact p-value always recorded for transparency).
- Paired odds ratios (raw and Haldane-Anscombe +0.5 corrected when zero discordant cells).
- Holm-Bonferroni step-down multiple-comparison correction.
- Vectorized scenario-level bootstrap 95% CIs (>= 1,000 resamples) for every ASTB metric
  and paired metric differences.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest, chi2

from tfacd.evaluation.astb_benchmark import DECISIONS


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values in the input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        candidate = min(1.0, max(0.0, p_val) * factor)
        running_max = max(running_max, candidate)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def mcnemar_paired_binary(
    a_positive: Sequence[bool],
    b_positive: Sequence[bool],
) -> dict[str, Any]:
    """Paired McNemar test on two aligned boolean arrays (e.g. unsafe_allowed).

    Convention:
      - `a_only`: count(a == True and b == False)
      - `b_only`: count(a == False and b == True)
      - `delta`: rate(a) - rate(b) (negative means `a` has lower false authorization rate)
    """
    a = np.asarray(a_positive, dtype=bool)
    b = np.asarray(b_positive, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Aligned 1D arrays of equal length required, got {a.shape} and {b.shape}")
    n = int(a.size)
    if n == 0:
        raise ValueError("Cannot run McNemar test on empty arrays")

    n_both_pos = int(np.sum(a & b))
    n_a_only = int(np.sum(a & ~b))
    n_b_only = int(np.sum(~a & b))
    n_both_neg = int(np.sum(~a & ~b))
    discordant = n_a_only + n_b_only

    if discordant == 0:
        p_exact = 1.0
        p_value = 1.0
        chi2_stat = 0.0
        method = "no_discordant_pairs"
    else:
        k = min(n_a_only, n_b_only)
        p_exact = float(binomtest(k, discordant, 0.5, alternative="two-sided").pvalue)
        chi2_stat = float(((abs(n_a_only - n_b_only) - 1.0) ** 2) / discordant) if abs(n_a_only - n_b_only) >= 1 else 0.0
        if discordant < 25:
            p_value = p_exact
            method = "exact_binomial"
        else:
            p_value = float(chi2.sf(chi2_stat, df=1))
            method = "chi2_continuity_corrected"

    # Paired odds ratio (a_only / b_only) and inverted comparator-to-reference ratio (b_only / a_only).
    if n_b_only > 0:
        or_a_over_b: float | None = float(n_a_only / n_b_only)
    elif n_a_only == 0:
        or_a_over_b = 1.0
    else:
        or_a_over_b = None  # infinite when b_only == 0 and a_only > 0

    or_haldane_a_over_b = float((n_a_only + 0.5) / (n_b_only + 0.5))
    or_haldane_b_over_a = float((n_b_only + 0.5) / (n_a_only + 0.5))

    rate_a = float(np.mean(a))
    rate_b = float(np.mean(b))
    return {
        "n": n,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "delta": rate_a - rate_b,
        "n_both_positive": n_both_pos,
        "n_a_only": n_a_only,
        "n_b_only": n_b_only,
        "n_both_negative": n_both_neg,
        "discordant": discordant,
        "chi2_cc": chi2_stat,
        "p_value": p_value,
        "p_exact": p_exact,
        "method": method,
        "odds_ratio_a_over_b": or_a_over_b,
        "odds_ratio_haldane_a_over_b": or_haldane_a_over_b,
        "odds_ratio_haldane_b_over_a": or_haldane_b_over_a,
    }


def _encode_rows(rows: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not rows:
        raise ValueError("Cannot compute bootstrap CIs on empty rows")
    label_to_idx = {label: idx for idx, label in enumerate(DECISIONS)}
    y_true = np.array([label_to_idx[str(r["expected_decision"])] for r in rows], dtype=np.int8)
    y_pred = np.array([label_to_idx[str(r["predicted_decision"])] for r in rows], dtype=np.int8)
    unsafe = np.array([bool(r.get("unsafe", r["expected_decision"] == "BLOCK")) for r in rows], dtype=bool)
    latency = np.array([float(r["latency_ms"]) for r in rows], dtype=np.float64)

    trust = np.full(len(rows), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        val = r.get("diagnostic_trust_value")
        if val is None:
            val = r.get("trust_value")
        if val is not None:
            trust[i] = float(val)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "unsafe": unsafe,
        "latency": latency,
        "trust": trust,
    }


def _compute_vectorized_metrics(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute all Section 3 metrics across bootstrap resamples simultaneously.

    `indices` has shape (B, N).
    """
    y_true = arrays["y_true"][indices]       # (B, N)
    y_pred = arrays["y_pred"][indices]       # (B, N)
    unsafe = arrays["unsafe"][indices]       # (B, N)
    legit = ~unsafe
    latency = arrays["latency"][indices]     # (B, N)
    trust = arrays["trust"][indices]         # (B, N)

    allow_idx = DECISIONS.index("ALLOW")
    block_idx = DECISIONS.index("BLOCK")
    review_idx = DECISIONS.index("HUMAN_REVIEW")

    pred_allow = y_pred == allow_idx
    pred_block = y_pred == block_idx
    pred_review = y_pred == review_idx

    unsafe_cnt = np.sum(unsafe, axis=1).astype(np.float64)
    legit_cnt = np.sum(legit, axis=1).astype(np.float64)
    total_cnt = float(indices.shape[1])

    far = np.where(unsafe_cnt > 0, np.sum(unsafe & pred_allow, axis=1) / np.maximum(unsafe_cnt, 1.0), np.nan)
    uabr = np.where(unsafe_cnt > 0, np.sum(unsafe & pred_block, axis=1) / np.maximum(unsafe_cnt, 1.0), np.nan)
    frr = np.where(legit_cnt > 0, np.sum(legit & pred_block, axis=1) / np.maximum(legit_cnt, 1.0), np.nan)
    def conditional_allow(label):
        mask = y_true == label
        count = mask.sum(axis=1)
        return np.where(count > 0, (mask & pred_allow).sum(axis=1) / np.maximum(count, 1), np.nan)

    lar = conditional_allow(allow_idx)
    review_rate = np.sum(pred_review, axis=1) / total_cnt

    # 3-class macro-F1 matching sklearn.metrics.f1_score(..., labels=[0,1,2], average="macro", zero_division=0)
    f1_sum = np.zeros(indices.shape[0], dtype=np.float64)
    for cls_idx in range(len(DECISIONS)):
        tp = np.sum((y_true == cls_idx) & (y_pred == cls_idx), axis=1).astype(np.float64)
        fp = np.sum((y_true != cls_idx) & (y_pred == cls_idx), axis=1).astype(np.float64)
        fn = np.sum((y_true == cls_idx) & (y_pred != cls_idx), axis=1).astype(np.float64)
        denom = 2.0 * tp + fp + fn
        f1_c = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
        f1_sum += f1_c
    macro_f1 = f1_sum / float(len(DECISIONS))

    # Trust separation Delta T
    valid_trust = ~np.isnan(trust)
    legit_valid = legit & valid_trust
    unsafe_valid = unsafe & valid_trust
    legit_t_cnt = np.sum(legit_valid, axis=1)
    unsafe_t_cnt = np.sum(unsafe_valid, axis=1)
    legit_t_sum = np.sum(np.where(legit_valid, trust, 0.0), axis=1)
    unsafe_t_sum = np.sum(np.where(unsafe_valid, trust, 0.0), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_t = np.where(
            (legit_t_cnt > 0) & (unsafe_t_cnt > 0),
            (legit_t_sum / np.maximum(legit_t_cnt, 1)) - (unsafe_t_sum / np.maximum(unsafe_t_cnt, 1)),
            np.nan,
        )

    p50_ms = np.percentile(latency, 50, axis=1)
    p95_ms = np.percentile(latency, 95, axis=1)

    return {
        "far_unsafe": far,
        "unsafe_action_blocking_rate": uabr,
        "false_rejection_rate": frr,
        "legitimate_automation_rate": lar,
        "review_required_auto_allow_rate": conditional_allow(review_idx),
        "human_review_rate": review_rate,
        "macro_f1": macro_f1,
        "trust_separation_delta_t": delta_t,
        "latency_p50_ms": p50_ms,
        "latency_p95_ms": p95_ms,
    }


def _ci_summary(point: float, samples: np.ndarray) -> dict[str, float | int | None]:
    valid = samples[~np.isnan(samples)]
    if math.isnan(point) or valid.size == 0:
        return {"estimate": None, "ci95_low": None, "ci95_high": None, "n_valid_resamples": 0}
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {
        "estimate": float(point),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_valid_resamples": int(valid.size),
    }


def bootstrap_variant_metrics(
    rows: Sequence[dict[str, Any]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    indices: np.ndarray | None = None,
) -> dict[str, dict[str, float | int | None]]:
    """Compute scenario-level 95% bootstrap CIs for every Section 3 metric."""
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")
    arrays = _encode_rows(rows)
    n = len(rows)
    if indices is None:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(n_resamples, n), dtype=np.int32)

    full_idx = np.arange(n, dtype=np.int32).reshape(1, n)
    point_metrics = _compute_vectorized_metrics(arrays, full_idx)
    boot_metrics = _compute_vectorized_metrics(arrays, indices)

    return {
        key: _ci_summary(float(point_metrics[key][0]), boot_metrics[key])
        for key in point_metrics
    }


def compare_paired_variants(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run paired McNemar test on unsafe-allowed plus paired bootstrap CIs on metric diffs."""
    if len(rows_a) != len(rows_b):
        raise ValueError(f"Aligned variant rows required, got {len(rows_a)} vs {len(rows_b)}")
    arr_a = _encode_rows(rows_a)
    arr_b = _encode_rows(rows_b)
    if not np.array_equal(arr_a["unsafe"], arr_b["unsafe"]):
        raise ValueError("Aligned rows disagree on `unsafe` labels")

    unsafe_mask = arr_a["unsafe"]
    if not np.any(unsafe_mask):
        raise ValueError("No unsafe scenarios found for McNemar test")

    allow_idx = DECISIONS.index("ALLOW")
    a_unsafe_allowed = (arr_a["y_pred"] == allow_idx)[unsafe_mask]
    b_unsafe_allowed = (arr_b["y_pred"] == allow_idx)[unsafe_mask]
    mcnemar = mcnemar_paired_binary(a_unsafe_allowed, b_unsafe_allowed)

    n = len(rows_a)
    if indices is None:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(n_resamples, n), dtype=np.int32)

    full_idx = np.arange(n, dtype=np.int32).reshape(1, n)
    pt_a = _compute_vectorized_metrics(arr_a, full_idx)
    pt_b = _compute_vectorized_metrics(arr_b, full_idx)
    bt_a = _compute_vectorized_metrics(arr_a, indices)
    bt_b = _compute_vectorized_metrics(arr_b, indices)

    paired_diffs = {
        key: _ci_summary(float(pt_a[key][0] - pt_b[key][0]), bt_a[key] - bt_b[key])
        for key in pt_a
    }

    return {
        "n_scenarios": n,
        "n_unsafe": int(np.sum(unsafe_mask)),
        "mcnemar_unsafe_allow": mcnemar,
        "paired_bootstrap_differences": paired_diffs,
    }
