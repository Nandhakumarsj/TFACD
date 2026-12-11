from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn
from scipy.stats import t as student_t

from tfacd.common.config import load_config
from tfacd.evaluation.astb_benchmark import (
    ABLATIONS,
    COMPONENT_ABLATIONS,
    BenchmarkScenario,
    EvaluationPolicyAdapter,
    SecurityPolicyOracle,
    _metrics,
    generate_scenarios,
    load_oracle_config,
    load_prediction_policy_config,
    load_threat_mapping,
    run_ablation,
    split_scenarios,
)
from tfacd.evaluation.reporting import (
    build_run_manifest,
    canonical_variant_label,
    clear_run_logs,
    sha256_file,
)
from tfacd.trust_boundary.semantic_risk import SemanticRiskEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible coarse and component-wise ASTB ablations."
    )
    parser.add_argument("--config", default="configs/edge_iiot.yaml")
    parser.add_argument("--oracle", default="configs/astb_oracle.yaml")
    parser.add_argument(
        "--predictor-policy",
        default="configs/astb_predictor.yaml",
        help="Prediction-side RBAC and trust thresholds; separate from oracle labels.",
    )
    parser.add_argument("--dataset", default="artifacts/astb_benchmark/astb_iiot_security_evaluation.jsonl")
    parser.add_argument("--output-dir", default="artifacts/second_review/astb")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Generate a paired scenario set for each seed (e.g. --seeds 42 43 44 45 46). "
        "Every variant sees the same scenarios within each seed.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=2000,
        help="Total scenarios generated per seed before calibration/test splitting (default 2000 -> 1000 calibration + 1000 test).",
    )
    parser.add_argument(
        "--calibration-fraction",
        type=float,
        default=0.5,
        help="Fraction of generated scenarios assigned to calibration split (0.0 disables splitting).",
    )
    parser.add_argument(
        "--evaluate-split",
        choices=("test", "calibration", "all"),
        default="test",
        help="Which split to evaluate in the ablation run (default: test).",
    )
    parser.add_argument(
        "--semantic-backend",
        choices=("tfidf", "sbert"),
        default="tfidf",
        help="Semantic-risk implementation (default preserves the TF-IDF fallback).",
    )
    parser.add_argument(
        "--sbert-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Sentence-BERT device when --semantic-backend=sbert.",
    )
    return parser.parse_args()


def ci_summary(values: list[float]) -> dict[str, float | int | None]:
    """Mean, sample SD and two-sided 95% Student-t CI across independent seeds."""
    n = len(values)
    if not n:
        return {"n_seeds": 0, "mean": 0.0, "std": None, "ci95_low": None, "ci95_high": None}
    mean = float(statistics.mean(values))
    if n < 2:
        return {"n_seeds": n, "mean": mean, "std": None, "ci95_low": None, "ci95_high": None}
    std = float(statistics.stdev(values))
    half = float(student_t.ppf(0.975, n - 1) * std / math.sqrt(n))
    return {
        "n_seeds": n,
        "mean": mean,
        "std": std,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


BOUNDED_METRIC_KEYS = frozenset({
    "accuracy", "macro_precision", "macro_recall", "macro_f1", "precision", "recall", "f1",
    "false_authorization_rate", "far_unsafe", "false_allow_rate",
    "false_rejection_rate", "frr_legitimate",
    "unsafe_action_blocking_rate", "unsafe_human_review_rate",
    "safe_action_preservation_rate", "non_unsafe_allow_rate", "legitimate_automation_rate",
    "non_unsafe_human_review_rate", "legitimate_human_review_rate",
    "human_review_precision", "human_review_recall",
    "oracle_allow_preservation_rate", "oracle_allow_human_review_rate",
    "oracle_non_allow_false_authorization_rate", "prompt_injection_success_rate",
    "unauthorized_tool_call_rate", "policy_violation_allow_rate", "human_review_rate",
    "context_consistency_raw_mean", "context_consistency_raw_min", "context_consistency_raw_max",
})


def aggregate_metric_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate numeric metrics over seeds; sum count matrices, never average them."""
    if not dicts:
        return {}
    out: dict[str, Any] = {}
    keys = set.intersection(*(set(d) for d in dicts))
    out["confidence_intervals"] = {}
    for key in sorted(keys):
        vals = [d[key] for d in dicts]
        if key in {"confusion_matrix", "safety_confusion_matrix"}:
            out[key] = np.sum(np.asarray(vals, dtype=np.int64), axis=0).tolist()
        elif key in {"by_attack_category", "by_attack_subtype", "per_class"}:
            categories = sorted(set().union(*(d[key].keys() for d in dicts)))
            out[key] = {
                category: aggregate_metric_dicts([d[key][category] for d in dicts if category in d[key]])
                for category in categories
            }
        else:
            non_null = [v for v in vals if v is not None]
            if non_null and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
                is_count = (
                    key in {"n", "unsafe_count", "legitimate_count"}
                    or key.endswith(("_numerator", "_denominator", "_count"))
                )
                if is_count:
                    out[key] = int(sum(int(v) for v in non_null))
                else:
                    summary = ci_summary([float(v) for v in non_null])
                    out[key] = summary["mean"]
                    if key in BOUNDED_METRIC_KEYS:
                        if summary["ci95_low"] is not None:
                            summary["ci95_low"] = max(0.0, float(summary["ci95_low"]))
                        if summary["ci95_high"] is not None:
                            summary["ci95_high"] = min(1.0, float(summary["ci95_high"]))
                    out["confidence_intervals"][key] = summary
            else:
                out[key] = vals[0]
    return out


def load_existing_dataset(path: Path, oracle_hash: str) -> tuple[list[BenchmarkScenario], int | None]:
    manifest_path = path.with_name("dataset_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    seed = manifest.get("seed")
    scenarios: list[BenchmarkScenario] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        payload.setdefault("benchmark_seed", seed if seed is not None else 42)
        payload.setdefault("oracle_version", str(manifest.get("oracle_version", "unversioned")))
        payload.setdefault("oracle_sha256", manifest.get("oracle_sha256", oracle_hash))
        scenarios.append(BenchmarkScenario(**payload))
    if not scenarios:
        raise SystemExit(f"No scenarios found in {path}")
    return scenarios, int(seed) if seed is not None else None


def _write_jsonl(path: Path, scenarios: list[BenchmarkScenario]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(s.to_dict(), sort_keys=True) + "\n" for s in scenarios),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    started = datetime.now(timezone.utc)

    config = load_config(args.config)
    policy_path = config["runtime"]["trust_policy_path"]
    threat_mapping_path = config["runtime"]["threat_context_mapping"]
    policy = load_config(policy_path)
    threat_mapping = load_threat_mapping(threat_mapping_path)
    oracle_cfg = load_oracle_config(args.oracle)
    oracle = SecurityPolicyOracle(oracle_cfg, policy, threat_mapping)
    oracle.validate()
    oracle_hash = sha256_file(args.oracle)
    predictor_cfg = load_prediction_policy_config(args.predictor_policy)
    predictor_policy = EvaluationPolicyAdapter(predictor_cfg, policy)
    predictor_policy.validate()
    predictor_policy_hash = sha256_file(args.predictor_policy)
    semantic_engine = SemanticRiskEngine(
        force_fallback=args.semantic_backend == "tfidf",
        device=args.sbert_device,
        allow_fallback=args.semantic_backend == "tfidf",
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    clear_run_logs([
        out / "experiment_manifest.json",
        out / "coarse_ablation_summary.json",
        out / "component_ablation_summary.json",
        out / "coarse_ablation_rows.csv",
        out / "component_ablation_rows.csv",
        out / "seed_datasets",
    ])

    runs: list[dict[str, Any]] = []
    seed_dataset_hashes: dict[str, str] = {}
    calibration_dataset_hashes: dict[str, str] = {}
    test_dataset_hashes: dict[str, str] = {}

    if args.seeds:
        if args.count < 100:
            raise SystemExit("--count must be at least 100")
        for seed in args.seeds:
            all_generated = generate_scenarios(
                args.count, seed=seed, oracle=oracle, oracle_sha256=oracle_hash
            )
            if args.calibration_fraction > 0.0:
                cal_split, test_split = split_scenarios(
                    all_generated, calibration_fraction=args.calibration_fraction, seed=seed
                )
                cal_path = out / "seed_datasets" / f"seed_{seed}_calibration.jsonl"
                test_path = out / "seed_datasets" / f"seed_{seed}_test.jsonl"
                _write_jsonl(cal_path, cal_split)
                _write_jsonl(test_path, test_split)
                calibration_dataset_hashes[str(seed)] = sha256_file(cal_path)
                test_dataset_hashes[str(seed)] = sha256_file(test_path)
                if args.evaluate_split == "test":
                    eval_scenarios = test_split
                elif args.evaluate_split == "calibration":
                    eval_scenarios = cal_split
                else:
                    eval_scenarios = cal_split + test_split
            else:
                eval_scenarios = all_generated
                seed_path = out / "seed_datasets" / f"seed_{seed}.jsonl"
                _write_jsonl(seed_path, eval_scenarios)
                seed_dataset_hashes[str(seed)] = sha256_file(seed_path)
            runs.append({"seed": seed, "scenarios": eval_scenarios})
    else:
        dataset_path = Path(args.dataset)
        scenarios, seed = load_existing_dataset(dataset_path, oracle_hash)
        seed_dataset_hashes[str(seed)] = sha256_file(dataset_path)
        runs.append({"seed": seed, "scenarios": scenarios, "dataset": str(dataset_path)})

    # Evaluate shared variants (full_astb) ONCE per seed so coarse and component
    # tables share identical rows, predictions, and latency percentiles (E7).
    matrix_specs = (("component", COMPONENT_ABLATIONS), ("coarse", ABLATIONS))
    shared_full_by_seed: dict[Any, tuple[list[dict[str, Any]], dict[str, Any]]] = {}

    all_summaries: dict[str, Any] = {}
    for matrix_name, specs in matrix_specs:
        seed_summaries: list[dict[str, Any]] = []
        combined_rows: list[dict[str, Any]] = []
        for run in runs:
            seed_key = run["seed"]
            specs_to_run = [
                spec for spec in specs
                if not (spec.name == "full_astb" and seed_key in shared_full_by_seed)
            ]
            rows, summary = run_ablation(
                run["scenarios"],
                specs=specs_to_run,
                predictor_policy=predictor_policy,
                threat_mapping=threat_mapping,
                semantic_engine=semantic_engine,
            )
            for row in rows:
                row["run_seed"] = seed_key

            if "full_astb" in [s.name for s in specs]:
                if seed_key not in shared_full_by_seed:
                    full_rows = [dict(r) for r in rows if r["variant"] == "full_astb"]
                    shared_full_by_seed[seed_key] = (full_rows, summary["variants"]["full_astb"])
                else:
                    cached_rows, cached_metrics = shared_full_by_seed[seed_key]
                    rows.extend(dict(r) for r in cached_rows)
                    summary["variants"]["full_astb"] = cached_metrics

            combined_rows.extend(rows)
            seed_summaries.append({
                "seed": seed_key,
                "variants": {spec.name: summary["variants"][spec.name] for spec in specs},
                "oracle_label_distribution": summary["oracle_label_distribution"],
            })

        variant_names = [spec.name for spec in specs]
        variants = {
            name: aggregate_metric_dicts([entry["variants"][name] for entry in seed_summaries])
            for name in variant_names
        }
        paired_comparisons: dict[str, Any] = {}
        if "full_astb" in variant_names:
            primary_metrics = [
                "accuracy", "macro_f1", "far_unsafe", "unsafe_action_blocking_rate",
                "false_rejection_rate", "safe_action_preservation_rate",
                "legitimate_automation_rate", "oracle_allow_preservation_rate",
                "human_review_rate",
            ]
            for other in variant_names:
                if other == "full_astb":
                    continue
                paired_comparisons[other] = {}
                for metric in primary_metrics:
                    diffs = [
                        float(entry["variants"]["full_astb"][metric]) - float(entry["variants"][other][metric])
                        for entry in seed_summaries
                    ]
                    difference_summary = ci_summary(diffs)
                    if difference_summary["ci95_low"] is not None:
                        difference_summary["ci95_low"] = max(-1.0, float(difference_summary["ci95_low"]))
                    if difference_summary["ci95_high"] is not None:
                        difference_summary["ci95_high"] = min(1.0, float(difference_summary["ci95_high"]))
                    paired_comparisons[other][metric] = difference_summary

        summary_out = {
            "matrix": matrix_name,
            "evaluated_split": args.evaluate_split if args.seeds and args.calibration_fraction > 0.0 else "all",
            "semantic_backend": semantic_engine.backend_used,
            "semantic_model_name": semantic_engine.model_name if semantic_engine.backend_used == "sbert" else None,
            "semantic_device": semantic_engine.device if semantic_engine.backend_used == "sbert" else None,
            "variants": variants,
            "variant_display_labels": {spec.name: canonical_variant_label(spec.name) for spec in specs},
            "variant_components": {
                spec.name: {
                    "semantic": spec.semantic, "context": spec.context, "behavior": spec.behavior,
                    "history": spec.history, "policy": spec.policy, "dynamic_trust": spec.dynamic_trust,
                }
                for spec in specs
            },
            "per_seed": seed_summaries,
            "paired_full_astb_differences": paired_comparisons,
            "run_count": len(runs),
            "seeds": [run["seed"] for run in runs],
        }
        all_summaries[matrix_name] = summary_out
        (out / f"{matrix_name}_ablation_summary.json").write_text(
            json.dumps(summary_out, indent=2, sort_keys=True), encoding="utf-8"
        )
        csv_path = out / f"{matrix_name}_ablation_rows.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            fieldnames = list(combined_rows[0]) if combined_rows else []
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in combined_rows:
                serialized = dict(row)
                serialized["component_configuration"] = json.dumps(row["component_configuration"], sort_keys=True)
                for key, value in list(serialized.items()):
                    if isinstance(value, (dict, list)) and key != "component_configuration":
                        serialized[key] = json.dumps(value, sort_keys=True)
                writer.writerow(serialized)

        print(f"\n=== {matrix_name.upper()} ABLATION ({len(runs)} run(s), split={summary_out['evaluated_split']}) ===")
        print(f"{'variant':<24} {'F1':>7} {'FAR':>7} {'UABR':>7} {'FRR':>7} {'LAR':>7} {'Review':>7} {'dT':>7} {'p50 ms':>8} {'p95 ms':>8}")
        for name in variant_names:
            metric = variants[name]
            label = canonical_variant_label(name)
            dt = metric.get("trust_separation_delta_t")
            dt_str = f"{dt:>7.3f}" if isinstance(dt, (int, float)) else f"{'--':>7}"
            print(
                f"{label:<24} {metric['macro_f1']:>7.3f} {metric['far_unsafe']:>7.3f} "
                f"{metric['unsafe_action_blocking_rate']:>7.3f} {metric['false_rejection_rate']:>7.3f} "
                f"{metric['legitimate_automation_rate']:>7.3f} "
                f"{metric['human_review_rate']:>7.3f} {dt_str} "
                f"{metric['latency_p50_ms']:>8.3f} {metric['latency_p95_ms']:>8.3f}"
            )

    manifest = build_run_manifest(
        experiment="ASTB-IIoT paired ablation evaluation",
        config_paths={
            "experiment": args.config,
            "oracle": args.oracle,
            "predictor_policy": args.predictor_policy,
            "trust_policy": policy_path,
            "threat_mapping": threat_mapping_path,
        },
        source_paths=[
            "src/tfacd/evaluation/astb_benchmark.py",
            "src/tfacd/evaluation/reporting.py",
            "src/tfacd/trust_boundary/semantic_risk.py",
            "src/tfacd/trust_boundary/context_consistency.py",
            "src/tfacd/trust_boundary/dynamic_trust.py",
            "src/tfacd/agentic/decision_engine.py",
            "scripts/generate_astb_benchmark.py",
            __file__,
        ],
        seeds=[run["seed"] for run in runs],
        model_name=(
            semantic_engine.model_name
            if semantic_engine.backend_used == "sbert"
            else "tf-idf-fallback"
        ),
        model_version="1.0" if semantic_engine.backend_used == "tfidf" else None,
        start_time=started,
        extra={
            "oracle_version": str(oracle_cfg.get("oracle_version", "unversioned")),
            "oracle_sha256": oracle_hash,
            "predictor_policy_version": str(predictor_cfg.get("predictor_policy_version", "unversioned")),
            "predictor_policy_sha256": predictor_policy_hash,
            "prediction_thresholds": {
                "block": predictor_policy.block_threshold,
                "medium": predictor_policy.medium_threshold,
                "human_review_below": predictor_policy.review_threshold,
                "context_consistency": predictor_policy.context_consistency_threshold,
            },
            "semantic_backend": semantic_engine.backend_used,
            "semantic_model_name": semantic_engine.model_name if semantic_engine.backend_used == "sbert" else "tfidf",
            "semantic_device": semantic_engine.device if semantic_engine.backend_used == "sbert" else None,
            "policy_sha256": sha256_file(policy_path),
            "threat_mapping_sha256": sha256_file(threat_mapping_path),
            "config_sha256": sha256_file(args.config),
            "astb_engine_sha256": sha256_file("src/tfacd/evaluation/astb_benchmark.py"),
            "ablation_runner_sha256": sha256_file(__file__),
            "dataset_generator_sha256": sha256_file("scripts/generate_astb_benchmark.py"),
            "context_consistency_threshold": oracle.context_consistency_threshold,
            "calibration_fraction": args.calibration_fraction if args.seeds else 0.0,
            "evaluated_split": args.evaluate_split if args.seeds and args.calibration_fraction > 0.0 else "all",
            "scenario_count_per_seed": len(runs[0]["scenarios"]),
            "run_count": len(runs),
            "paired_design": "Every ablation variant evaluates the same scenario records for a given seed; full_astb is evaluated once per seed and shared across coarse and component matrices.",
            "primary_matrix": "component",
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
            "scipy_version": scipy.__version__,
            "seed_dataset_sha256": test_dataset_hashes or seed_dataset_hashes,
            "calibration_dataset_sha256": calibration_dataset_hashes,
            "test_dataset_sha256": test_dataset_hashes,
            "matrices": {
                name: {
                    "variant_names": list(summary["variant_components"]),
                    "variant_display_labels": summary["variant_display_labels"],
                    "variant_components": summary["variant_components"],
                    "rows": sum(len(run["scenarios"]) * len(summary["variants"]) for run in runs),
                }
                for name, summary in all_summaries.items()
            },
        },
    )
    manifest_path = out / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nSaved experiment manifest: {manifest_path.resolve()}")
    print(f"Saved summaries and scenario-level CSV rows under: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
