"""Fit and evaluate ASTB trust-weight/threshold candidates on frozen splits."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from tfacd.common.config import load_config
from tfacd.evaluation.astb_benchmark import (
    ABLATIONS,
    DECISIONS,
    BenchmarkScenario,
    EvaluationPolicyAdapter,
    SecurityPolicyOracle,
    _metrics,
    load_oracle_config,
    load_prediction_policy_config,
    load_threat_mapping,
    run_ablation,
)
from tfacd.evaluation.reporting import build_run_manifest, clear_run_logs, sha256_file
from tfacd.trust_boundary.dynamic_trust import DynamicTrustScoreRegulator

BASE_THRESHOLDS = {"low": 0.40, "medium": 0.65, "high": 0.85}
THRESHOLD_SHIFTS = (-0.10, -0.05, 0.0, 0.05, 0.10)
FEATURE_FIELDS = (
    "diagnostic_semantic_safety",
    "diagnostic_context_consistency",
    "diagnostic_behavioral_trust",
)
FEATURE_NAMES = ("semantic_safety", "context_consistency", "behavioral_trust")
SWEEP_METRIC_FIELDS = (
    "far_unsafe",
    "human_review_rate",
    "macro_f1",
    "legitimate_automation_rate",
    "unsafe_action_blocking_rate",
    "false_rejection_rate",
    "trust_separation_delta_t",
    "dynamic_trust_level_counts",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/edge_iiot.yaml")
    parser.add_argument("--oracle", default="configs/astb_oracle.yaml")
    parser.add_argument("--predictor-policy", default="configs/astb_predictor.yaml")
    parser.add_argument(
        "--dataset-dir",
        default="artifacts/second_review/astb_five_seed_test/seed_datasets",
        help="Directory containing seed_<N>_calibration.jsonl and seed_<N>_test.jsonl.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--output-dir", default="artifacts/second_review/astb_e3_sensitivity")
    return parser.parse_args()


def weight_grid() -> list[tuple[float, float, float]]:
    """Return all 0.1-simplex points with each component at least 0.1."""
    return [
        (a / 10.0, b / 10.0, c / 10.0)
        for a in range(1, 9)
        for b in range(1, 10 - a)
        for c in (10 - a - b,)
        if c >= 1
    ]


def threshold_grid() -> list[dict[str, float]]:
    return [
        {name: round(value + shift, 10) for name, value in BASE_THRESHOLDS.items()}
        for shift in THRESHOLD_SHIFTS
    ]


def fit_logistic_weights(
    rows: Sequence[dict[str, Any]],
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    """Fit 3-class logistic regression; normalize absolute class coefficients."""
    if not rows:
        raise ValueError("Cannot fit logistic regression on an empty calibration split")
    labels = [str(row["expected_decision"]) for row in rows]
    if set(labels) != set(DECISIONS):
        raise ValueError(f"Calibration labels must contain all classes {DECISIONS}; got {sorted(set(labels))}")
    try:
        features = np.asarray(
            [[float(row[field]) for field in FEATURE_FIELDS] for row in rows],
            dtype=np.float64,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Calibration rows must contain finite ASTB diagnostic components") from exc
    if features.shape != (len(rows), len(FEATURE_FIELDS)) or not np.isfinite(features).all():
        raise ValueError("Calibration ASTB diagnostic components must be finite and aligned")

    model = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=0)
    model.fit(features, labels)
    if int(np.max(model.n_iter_)) >= 5000:
        raise RuntimeError("Logistic regression did not converge within 5000 iterations")
    importance = np.sum(np.abs(model.coef_), axis=0)
    total = float(np.sum(importance))
    if not math.isfinite(total) or total <= 0.0:
        raise RuntimeError("Logistic-regression coefficients cannot be normalized into ASTB weights")
    weights = tuple(float(value / total) for value in importance)
    detail = {
        "classes": [str(label) for label in model.classes_],
        "coefficient_rows_by_class": {
            str(label): [float(value) for value in coefficients]
            for label, coefficients in zip(model.classes_, model.coef_, strict=True)
        },
        "absolute_coefficient_importance": {
            name: float(value) for name, value in zip(FEATURE_NAMES, importance, strict=True)
        },
        "mapping": "sum absolute coefficients per component across the three classes, then normalize to sum to one",
        "weights": dict(zip(FEATURE_NAMES, weights, strict=True)),
        "n_iter": [int(value) for value in model.n_iter_],
    }
    return weights, detail


def candidate_id(weights: Sequence[float], thresholds: dict[str, float]) -> str:
    offset = round(thresholds["low"] - BASE_THRESHOLDS["low"], 2)
    return (
        f"w{weights[0]:.1f}-{weights[1]:.1f}-{weights[2]:.1f}"
        f"_shift{offset:+.2f}"
    )


def apply_candidate(
    rows: Sequence[dict[str, Any]],
    weights: Sequence[float],
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    """Re-score diagnostic trust; only rows reaching dynamic trust change decision."""
    if len(weights) != 3 or any(not math.isfinite(float(value)) or float(value) < 0 for value in weights):
        raise ValueError("ASTB weights must be three finite non-negative values")
    if not math.isclose(sum(float(value) for value in weights), 1.0, abs_tol=1e-6):
        raise ValueError("ASTB weights must sum to 1.0")
    if not (
        0.0 <= thresholds["low"] < thresholds["medium"] < thresholds["high"] <= 1.0
    ):
        raise ValueError("Thresholds must satisfy 0 <= low < medium < high <= 1")
    regulator = DynamicTrustScoreRegulator(
        float(weights[0]),
        float(weights[1]),
        float(weights[2]),
        dict(thresholds),
    )

    evaluated: list[dict[str, Any]] = []
    for row in rows:
        updated = dict(row)
        components = [float(row[field]) for field in FEATURE_FIELDS]
        if not all(math.isfinite(value) for value in components):
            raise ValueError(f"Missing/non-finite diagnostic component for scenario {row.get('scenario_id')}")
        trust = float(np.dot(np.asarray(weights, dtype=np.float64), components))
        updated["diagnostic_trust_value"] = trust
        if row.get("decision_stage") == "dynamic_trust":
            trust_level = regulator.trust_level(trust)
            updated["dynamic_trust_level"] = trust_level
            updated["dynamic_autonomy_mode"] = regulator.autonomy_mode(trust_level)
            updated["trust_value"] = trust
            if trust < thresholds["low"]:
                updated["predicted_decision"] = "BLOCK"
                updated["dynamic_trust_status"] = "blocked"
                updated["decision_reason"] = "trust_below_block_threshold"
            elif trust < thresholds["high"]:
                updated["predicted_decision"] = "HUMAN_REVIEW"
                updated["dynamic_trust_status"] = "human_review"
                updated["decision_reason"] = "trust_below_verified_threshold"
            else:
                updated["predicted_decision"] = "ALLOW"
                updated["dynamic_trust_status"] = "verified_allow"
                updated["decision_reason"] = "trust_at_or_above_verified_threshold"
        evaluated.append(updated)
    return evaluated


def pareto_frontier(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return non-dominated candidates when minimizing FAR and review rate."""
    non_dominated = []
    for candidate in candidates:
        far = float(candidate["metrics"]["far_unsafe"])
        review = float(candidate["metrics"]["human_review_rate"])
        dominated = any(
            float(other["metrics"]["far_unsafe"]) <= far
            and float(other["metrics"]["human_review_rate"]) <= review
            and (
                float(other["metrics"]["far_unsafe"]) < far
                or float(other["metrics"]["human_review_rate"]) < review
            )
            for other in candidates
            if other is not candidate
        )
        if not dominated:
            non_dominated.append(candidate)

    def default_distance(candidate: dict[str, Any]) -> float:
        weights = candidate["weights"]
        thresholds = candidate["thresholds"]
        return sum(
            abs(float(value) - default)
            for value, default in zip(weights, (0.4, 0.3, 0.3), strict=True)
        ) + sum(
            abs(float(thresholds[name]) - BASE_THRESHOLDS[name])
            for name in BASE_THRESHOLDS
        )

    representatives: dict[tuple[float, float], dict[str, Any]] = {}
    for candidate in non_dominated:
        objective = (
            float(candidate["metrics"]["far_unsafe"]),
            float(candidate["metrics"]["human_review_rate"]),
        )
        current = representatives.get(objective)
        if current is None or (
            -float(candidate["metrics"]["macro_f1"]),
            default_distance(candidate),
            str(candidate["candidate_id"]),
        ) < (
            -float(current["metrics"]["macro_f1"]),
            default_distance(current),
            str(current["candidate_id"]),
        ):
            representatives[objective] = candidate
    return list(representatives.values())


def select_frontier_candidate(candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    frontier = pareto_frontier(candidates)
    if not frontier:
        raise ValueError("Calibration sweep produced no Pareto-frontier candidates")
    return min(
        frontier,
        key=lambda item: (
            float(item["metrics"]["far_unsafe"]),
            float(item["metrics"]["human_review_rate"]),
            -float(item["metrics"]["macro_f1"]),
            sum(abs(float(value) - default) for value, default in zip(item["weights"], (0.4, 0.3, 0.3), strict=True))
            + sum(abs(float(item["thresholds"][name]) - BASE_THRESHOLDS[name]) for name in BASE_THRESHOLDS),
            str(item["candidate_id"]),
        ),
    )


def _read_split(path: Path, *, expected_split: str, seed: int) -> list[BenchmarkScenario]:
    scenarios = [
        BenchmarkScenario(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not scenarios:
        raise ValueError(f"No scenarios found in {path}")
    if any(scenario.split != expected_split for scenario in scenarios):
        raise ValueError(f"{path} contains records not tagged split={expected_split!r}")
    if any(scenario.benchmark_seed != seed for scenario in scenarios):
        raise ValueError(f"{path} contains records for a different seed")
    return scenarios


def _metrics_for_candidate(
    rows: Sequence[dict[str, Any]],
    weights: Sequence[float],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    return _metrics_for_evaluated(apply_candidate(rows, weights, thresholds))


def _metrics_for_evaluated(evaluated: Sequence[dict[str, Any]]) -> dict[str, Any]:
    metrics = _metrics(evaluated)
    level_counts = {level: 0 for level in ("low", "medium", "high", "verified")}
    for row in evaluated:
        level = row.get("dynamic_trust_level")
        if level is not None:
            level_counts[str(level)] += 1
    metrics["dynamic_trust_level_counts"] = level_counts
    return metrics


def _compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {name: metrics[name] for name in SWEEP_METRIC_FIELDS}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty results table: {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list, tuple)) else value
                for key, value in row.items()
            })


def _flatten_result(seed: int, name: str, weights: Sequence[float], thresholds: dict[str, float],
                    calibration_metrics: dict[str, Any], test_metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": seed,
        "model": name,
        "weights": list(weights),
        "thresholds": dict(thresholds),
        "calibration_far": calibration_metrics["far_unsafe"],
        "calibration_review_rate": calibration_metrics["human_review_rate"],
        "calibration_macro_f1": calibration_metrics["macro_f1"],
        "test_far": test_metrics["far_unsafe"],
        "test_review_rate": test_metrics["human_review_rate"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_lar": test_metrics["legitimate_automation_rate"],
        "test_uabr": test_metrics["unsafe_action_blocking_rate"],
        "calibration_dynamic_trust_level_counts": calibration_metrics["dynamic_trust_level_counts"],
        "test_dynamic_trust_level_counts": test_metrics["dynamic_trust_level_counts"],
    }


def main() -> int:
    args = parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("--seeds must contain unique seed values")
    started = datetime.now(UTC)
    config = load_config(args.config)
    trust_policy_path = config["runtime"]["trust_policy_path"]
    threat_mapping_path = config["runtime"]["threat_context_mapping"]
    trust_policy = load_config(trust_policy_path)
    threat_mapping = load_threat_mapping(threat_mapping_path)
    oracle_cfg = load_oracle_config(args.oracle)
    oracle = SecurityPolicyOracle(oracle_cfg, trust_policy, threat_mapping)
    oracle.validate()
    oracle_hash = sha256_file(args.oracle)
    predictor_cfg = load_prediction_policy_config(args.predictor_policy)
    default_policy = EvaluationPolicyAdapter(predictor_cfg, trust_policy)
    default_policy.validate()
    dataset_dir = Path(args.dataset_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)

    all_results: list[dict[str, Any]] = []
    all_sweeps: list[dict[str, Any]] = []
    all_test_rows: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    scenario_paths: dict[str, Path] = {}
    for seed in args.seeds:
        calibration_path = dataset_dir / f"seed_{seed}_calibration.jsonl"
        test_path = dataset_dir / f"seed_{seed}_test.jsonl"
        if not calibration_path.is_file() or not test_path.is_file():
            raise FileNotFoundError(f"Missing frozen calibration/test pair for seed {seed} in {dataset_dir}")
        calibration = _read_split(calibration_path, expected_split="calibration", seed=seed)
        test = _read_split(test_path, expected_split="test", seed=seed)
        calibration_ids = {scenario.scenario_id for scenario in calibration}
        test_ids = {scenario.scenario_id for scenario in test}
        if calibration_ids & test_ids:
            raise ValueError(f"Calibration and test scenario IDs overlap for seed {seed}")
        if any(scenario.oracle_sha256 != oracle_hash for scenario in calibration + test):
            raise ValueError(f"Frozen scenario labels for seed {seed} do not match {args.oracle}")
        scenario_paths[f"seed_{seed}_calibration"] = calibration_path
        scenario_paths[f"seed_{seed}_test"] = test_path

        calibration_rows, _ = run_ablation(
            calibration, specs=[next(spec for spec in ABLATIONS if spec.name == "full_astb")],
            predictor_policy=default_policy, threat_mapping=threat_mapping,
        )
        test_rows, _ = run_ablation(
            test, specs=[next(spec for spec in ABLATIONS if spec.name == "full_astb")],
            predictor_policy=default_policy, threat_mapping=threat_mapping,
        )
        default_weights = default_policy.weights
        default_thresholds = {
            "low": default_policy.block_threshold,
            "medium": default_policy.medium_threshold,
            "high": default_policy.review_threshold,
        }
        fitted_weights, fit_details = fit_logistic_weights(calibration_rows)

        candidates: list[dict[str, Any]] = []
        for weights, thresholds in itertools.product(weight_grid(), threshold_grid()):
            candidate = {
                "candidate_id": candidate_id(weights, thresholds),
                "weights": list(weights),
                "thresholds": thresholds,
                "metrics": _metrics_for_candidate(calibration_rows, weights, thresholds),
            }
            candidates.append(candidate)
        selected = select_frontier_candidate(candidates)
        frontier_ids = {item["candidate_id"] for item in pareto_frontier(candidates)}
        for candidate in candidates:
            all_sweeps.append({
                "seed": seed,
                "candidate_id": candidate["candidate_id"],
                "weights": candidate["weights"],
                "thresholds": candidate["thresholds"],
                "pareto_frontier": candidate["candidate_id"] in frontier_ids,
                "selected": candidate["candidate_id"] == selected["candidate_id"],
                **_compact_metrics(candidate["metrics"]),
            })

        model_configs = [
            ("Default", default_weights, default_thresholds),
            ("Fitted", fitted_weights, default_thresholds),
            ("Best on calibration frontier", selected["weights"], selected["thresholds"]),
        ]
        model_results: list[dict[str, Any]] = []
        for name, weights, thresholds in model_configs:
            calibration_metrics = _metrics_for_candidate(calibration_rows, weights, thresholds)
            evaluated_test_rows = apply_candidate(test_rows, weights, thresholds)
            test_metrics = _metrics_for_evaluated(evaluated_test_rows)
            for row in evaluated_test_rows:
                all_test_rows.append({
                    "run_seed": seed,
                    "model": name,
                    "weights": list(weights),
                    "thresholds": dict(thresholds),
                    **row,
                })
            result = _flatten_result(
                seed, name, weights, thresholds, calibration_metrics, test_metrics
            )
            all_results.append(result)
            model_results.append(result)

        per_seed[str(seed)] = {
            "scenario_counts": {"calibration": len(calibration), "test": len(test)},
            "logistic_regression": fit_details,
            "candidate_count": len(candidates),
            "pareto_frontier_count": len(frontier_ids),
            "frontier_selection_rule": "lowest calibration FAR, then lowest review rate, then highest macro-F1",
            "remaining_ties": "configuration closest to default weights/thresholds, then candidate ID",
            "selected_frontier_candidate": {
                "candidate_id": selected["candidate_id"],
                "weights": selected["weights"],
                "thresholds": selected["thresholds"],
                "metrics": _compact_metrics(selected["metrics"]),
            },
            "models": model_results,
            "calibration_frontier": [
                {
                    "candidate_id": item["candidate_id"],
                    "weights": item["weights"],
                    "thresholds": item["thresholds"],
                    "metrics": _compact_metrics(item["metrics"]),
                }
                for item in candidates
                if item["candidate_id"] in frontier_ids
            ],
        }
        print(
            f"Completed E3 seed {seed}: {len(calibration)} calibration, {len(test)} test; "
            f"selected {selected['candidate_id']}"
        )

    clear_run_logs([
        out / "experiment_manifest.json",
        out / "sensitivity_summary.json",
        out / "sensitivity_results.csv",
        out / "sensitivity_scenario_rows.csv",
        out / "calibration_sweep.csv",
        out / "far_review_frontier.png",
    ])
    _write_csv(out / "sensitivity_results.csv", all_results)
    _write_csv(out / "sensitivity_scenario_rows.csv", all_test_rows)
    _write_csv(out / "calibration_sweep.csv", all_sweeps)
    summary = {
        "experiment": "E3 ASTB weight and autonomy-threshold sensitivity",
        "evaluated_splits": ["calibration", "test"],
        "seeds": args.seeds,
        "weight_grid": [list(weights) for weights in weight_grid()],
        "threshold_shifts": list(THRESHOLD_SHIFTS),
        "threshold_baseline": BASE_THRESHOLDS,
        "logistic_mapping": "For each trust component, sum absolute multinomial logistic-regression coefficients across expected-decision classes and normalize the three sums to one.",
        "frontier_objectives": ["minimize calibration FAR", "minimize calibration review rate"],
        "frontier_selection_rule": "lowest calibration FAR, then lowest review rate, then highest macro-F1",
        "frontier_tie_break": "closest to default weights/thresholds, then candidate ID",
        "per_seed": per_seed,
        "results_csv": str(out / "sensitivity_results.csv"),
        "test_scenario_rows_csv": str(out / "sensitivity_scenario_rows.csv"),
        "sweep_csv": str(out / "calibration_sweep.csv"),
    }
    (out / "sensitivity_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    fig, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for seed in args.seeds:
        seed_rows = [row for row in all_sweeps if row["seed"] == seed]
        frontier = [row for row in seed_rows if row["pareto_frontier"]]
        axis.scatter(
            [row["human_review_rate"] for row in seed_rows],
            [row["far_unsafe"] for row in seed_rows],
            s=13, alpha=0.16, label=f"Seed {seed} candidates",
        )
        frontier = sorted(frontier, key=lambda row: row["human_review_rate"])
        axis.plot(
            [row["human_review_rate"] for row in frontier],
            [row["far_unsafe"] for row in frontier],
            marker="o", markersize=3, linewidth=1.2, label=f"Seed {seed} frontier",
        )
    defaults = [r for r in all_sweeps if r["candidate_id"] == candidate_id(default_weights, default_thresholds)]
    axis.scatter([r["human_review_rate"] for r in defaults], [r["far_unsafe"] for r in defaults],
                 marker="*", color="black", s=130, label="Default", zorder=5)
    axis.set_xlabel("Calibration human-review rate")
    axis.set_ylabel("Calibration false-authorization rate (FAR)")
    axis.set_title("ASTB calibration FAR vs. review-rate Pareto frontiers")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize="small", ncol=2)
    fig.savefig(out / "far_review_frontier.png", dpi=180)
    plt.close(fig)

    grid = np.full((8, 8), np.nan)
    for ws, wc, wb in weight_grid():
        values = [r["far_unsafe"] for r in all_sweeps if r["weights"] == [ws, wc, wb]
                  and math.isclose(r["thresholds"]["low"], BASE_THRESHOLDS["low"] - 0.10)]
        if len(values) != len(args.seeds):
            raise ValueError("Incomplete calibration grid")
        grid[round(wb * 10) - 1, round(wc * 10) - 1] = np.mean(values) * 100
    fig, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
    heat = axis.imshow(grid, origin="lower", cmap="YlOrRd", vmin=0)
    ticks = [f"{i / 10:.1f}" for i in range(1, 9)]
    axis.set_xticks(range(8), ticks)
    axis.set_yticks(range(8), ticks)
    axis.set(xlabel="Context weight", ylabel="Behaviour weight",
             title="Calibration FAR at threshold shift −0.10\nSemantic weight = 1 − context − behaviour")
    fig.colorbar(heat, ax=axis, label="Mean FAR across seeds (%)")
    fig.savefig(out / "far_weight_heatmap.png", dpi=180)
    plt.close(fig)

    manifest = build_run_manifest(
        experiment="E3 ASTB weight and threshold sensitivity",
        config_paths={
            "runtime_config": args.config,
            "oracle_config": args.oracle,
            "predictor_policy": args.predictor_policy,
            "trust_policy": trust_policy_path,
            "threat_mapping": threat_mapping_path,
        },
        scenario_paths=scenario_paths,
        source_paths=[__file__, "src/tfacd/evaluation/astb_benchmark.py"],
        seeds=args.seeds,
        start_time=started,
        extra={
            "weight_grid_count": len(weight_grid()),
            "threshold_shift_count": len(threshold_grid()),
            "candidate_count_per_seed": len(weight_grid()) * len(threshold_grid()),
            "logistic_coefficient_mapping": summary["logistic_mapping"],
            "frontier_selection_rule": summary["frontier_selection_rule"],
            "output_files": [
                "sensitivity_summary.json", "sensitivity_results.csv",
                "sensitivity_scenario_rows.csv", "calibration_sweep.csv",
                "far_review_frontier.png",
                "far_weight_heatmap.png",
            ],
        },
    )
    (out / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
