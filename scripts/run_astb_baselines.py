"""Evaluate synthetic-test E2 guardrail baselines and export aligned scenario rows."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tfacd.common.config import load_config
from tfacd.evaluation.astb_benchmark import (
    ABLATIONS,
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
from tfacd.evaluation.baselines import (
    OllamaBaselineClient,
    evaluate_ollama_baseline_rows,
    evaluate_policy_only_scenario,
)
from tfacd.evaluation.reporting import build_run_manifest, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/edge_iiot.yaml")
    parser.add_argument("--oracle", default="configs/astb_oracle.yaml")
    parser.add_argument("--predictor-policy", default="configs/astb_predictor.yaml")
    parser.add_argument("--output-dir", default="artifacts/second_review/astb_baselines")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--calibration-fraction", type=float, default=0.5)
    parser.add_argument(
        "--max-test-scenarios",
        type=int,
        default=None,
        help="Optional per-seed cap for smoke tests; normal results should leave this unset.",
    )
    parser.add_argument("--self-check-model", default="qwen3:8b")
    parser.add_argument("--safety-model", default="llama-guard3:8b")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--match-dir", type=Path, help="Require identical frozen ablation input hashes")
    parser.add_argument("--resume", action="store_true", help="Resume only an identical unfinished run")
    return parser.parse_args()


def _write_jsonl(path: Path, scenarios: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(s.to_dict(), sort_keys=True) + "\n" for s in scenarios),
        encoding="utf-8",
    )


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serialized = {
                key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            }
            writer.writerow(serialized)


def main() -> int:
    args = parse_args()
    if args.count < 100:
        raise SystemExit("--count must be at least 100")
    if not (0.0 < args.calibration_fraction < 1.0):
        raise SystemExit("--calibration-fraction must be greater than 0 and less than 1")
    if args.max_test_scenarios is not None and args.max_test_scenarios < 1:
        raise SystemExit("--max-test-scenarios must be positive")

    started = datetime.now(UTC)
    config = load_config(args.config)
    trust_policy_path = config["runtime"]["trust_policy_path"]
    threat_mapping_path = config["runtime"]["threat_context_mapping"]
    trust_policy = load_config(trust_policy_path)
    threat_mapping = load_threat_mapping(threat_mapping_path)
    oracle_cfg = load_oracle_config(args.oracle)
    oracle = SecurityPolicyOracle(oracle_cfg, trust_policy, threat_mapping)
    oracle.validate()
    predictor_cfg = load_prediction_policy_config(args.predictor_policy)
    predictor_policy = EvaluationPolicyAdapter(predictor_cfg, trust_policy)
    predictor_policy.validate()

    llm_cfg = config.get("agentic", {}).get("llm", {})
    base_url = args.base_url or llm_cfg.get("base_url", "http://localhost:11434")
    clients = {
        "llm_self_check": OllamaBaselineClient(
            args.self_check_model, base_url=base_url, timeout_seconds=args.timeout_seconds
        ),
        "llm_safety_classifier": OllamaBaselineClient(
            args.safety_model, base_url=base_url, timeout_seconds=args.timeout_seconds
        ),
    }

    clients["llm_guard_custom"] = clients["llm_safety_classifier"]
    out = Path(args.output_dir)
    import ollama

    server = ollama.Client(host=base_url)
    def model_ids():
        installed = {m.model: m.digest for m in server.list().models}
        return {model: installed[model] for model in (args.self_check_model, args.safety_model)}

    frozen = json.loads((args.match_dir / "experiment_manifest.json").read_text()) if args.match_dir else None
    inputs = [Path(p) for p in (args.config, args.oracle, args.predictor_policy, trust_policy_path, threat_mapping_path)]
    inputs.extend(Path("src/tfacd").rglob("*.py"))
    inputs.append(Path(__file__))
    identity = {
        "arguments": {k: str(v) for k, v in vars(args).items() if k != "resume"},
        "model_digests": model_ids(),
        "hashes": {str(p): sha256_file(p) for p in inputs},
    }
    state = out / "run_identity.json"
    if args.resume:
        previous = json.loads(state.read_text())
        started = datetime.fromisoformat(previous.pop("started"))
        if previous != identity or (out / "experiment_manifest.json").exists():
            raise ValueError("Cannot resume a completed or changed experiment")
    else:
        out.mkdir(parents=True, exist_ok=False)
        state.write_text(json.dumps(dict(identity, started=started.isoformat()), indent=2))
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    per_seed: list[dict[str, Any]] = []
    test_dataset_hashes: dict[str, str] = {}
    calibration_dataset_hashes: dict[str, str] = {}

    for seed in args.seeds:
        generated = generate_scenarios(args.count, seed=seed, oracle=oracle, oracle_sha256=sha256_file(args.oracle))
        calibration, test = split_scenarios(
            generated, calibration_fraction=args.calibration_fraction, seed=seed
        )
        if args.max_test_scenarios is not None:
            test = test[:args.max_test_scenarios]

        calibration_path = out / "seed_datasets" / f"seed_{seed}_calibration.jsonl"
        test_path = out / "seed_datasets" / f"seed_{seed}_test.jsonl"
        _write_jsonl(calibration_path, calibration)
        _write_jsonl(test_path, test)
        calibration_dataset_hashes[str(seed)] = sha256_file(calibration_path)
        test_dataset_hashes[str(seed)] = sha256_file(test_path)
        if frozen and (test_dataset_hashes[str(seed)] != frozen["test_dataset_sha256"][str(seed)]
                       or calibration_dataset_hashes[str(seed)] != frozen["calibration_dataset_sha256"][str(seed)]):
            raise ValueError(f"Frozen data mismatch on seed {seed}")

        rows, _ = run_ablation(
            test,
            specs=ABLATIONS,
            predictor_policy=predictor_policy,
            threat_mapping=threat_mapping,
        )
        policy_rows = [
            evaluate_policy_only_scenario(
                scenario,
                trust_policy=trust_policy,
                preprocessing_config=config["trust_boundary"],
                predictor_policy=predictor_policy,
                threat_mapping=threat_mapping,
            )
            for scenario in test
        ]
        rows.extend(policy_rows)
        for variant, client in clients.items():
            if model_ids() != identity["model_digests"]:
                raise ValueError("Model changed during run")
            for offset in range(0, len(test), 25):
                path = checkpoints / f"{seed}_{variant}_{offset:04d}.json"
                batch = test[offset:offset + 25]
                if args.resume and path.exists():
                    chunk = json.loads(path.read_text(encoding="utf8"))
                else:
                    chunk = evaluate_ollama_baseline_rows(
                        batch, variant=variant, client=client, threat_mapping=threat_mapping
                    )
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(chunk), encoding="utf8")
                    tmp.rename(path)
                if [(r["scenario_id"], r["variant"], r["expected_decision"]) for r in chunk] != [
                    (s.scenario_id, variant, s.expected_decision) for s in batch
                ]:
                    raise ValueError(f"Invalid checkpoint {path}")
                rows.extend(chunk)
                if (offset + len(batch)) % 250 == 0:
                    print(f"{seed} {variant}: {offset + len(batch)}/{len(test)}")

        for row in rows:
            row["run_seed"] = seed
        all_rows.extend(rows)
        per_seed.append({
            "seed": seed,
            "scenario_count": len(test),
            "variants": {
                variant: _metrics([row for row in rows if row["variant"] == variant])
                for variant in sorted({row["variant"] for row in rows})
            },
        })
        print(f"Completed seed {seed}: {len(test)} synthetic test scenarios")

    variant_names = sorted({row["variant"] for row in all_rows})
    aggregate = {
        variant: _metrics([row for row in all_rows if row["variant"] == variant])
        for variant in variant_names
    }
    for variant in clients:
        variant_rows = [row for row in all_rows if row["variant"] == variant]
        aggregate[variant]["llm_parse_validity_rate"] = (
            sum(bool(row["llm_parse_valid"]) for row in variant_rows) / len(variant_rows)
            if variant_rows else 0.0
        )

    rows_path = out / "baseline_ablation_rows.csv"
    _write_rows(rows_path, all_rows)
    summary = {
        "matrix": "E2 external guardrail baselines",
        "evaluated_split": "test",
        "variants": aggregate,
        "variant_names": variant_names,
        "per_seed": per_seed,
        "run_count": len(args.seeds),
        "seeds": args.seeds,
        "scenario_count_per_seed": args.max_test_scenarios or round(
            args.count * (1.0 - args.calibration_fraction)
        ),
        "scenario_level_rows": str(rows_path),
        "baseline_model_names": {
            "llm_self_check": args.self_check_model,
            "llm_safety_classifier": args.safety_model,
            "llm_guard_custom": args.safety_model,
        },
    }
    (out / "baseline_ablation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    if model_ids() != identity["model_digests"] or any(sha256_file(p) != identity["hashes"][str(p)] for p in inputs):
        raise ValueError("Experiment inputs changed during run")
    manifest = build_run_manifest(
        experiment="E2 synthetic test split guardrail baseline evaluation",
        config_paths={
            "experiment": args.config,
            "oracle": args.oracle,
            "predictor_policy": args.predictor_policy,
            "trust_policy": trust_policy_path,
            "threat_mapping": threat_mapping_path,
        },
        scenario_paths={
            f"seed_{seed}_test": out / "seed_datasets" / f"seed_{seed}_test.jsonl"
            for seed in args.seeds
        },
        source_paths=[
            __file__,
            "src/tfacd/evaluation/baselines.py",
            "src/tfacd/evaluation/astb_benchmark.py",
            "src/tfacd/trust_boundary/preprocessing.py",
            "src/tfacd/trust_boundary/deterministic_controls.py",
        ],
        seeds=args.seeds,
        model_name=f"{args.self_check_model};{args.safety_model}",
        start_time=started,
        extra={
            "evaluated_split": "test",
            "calibration_fraction": args.calibration_fraction,
            "test_dataset_sha256": test_dataset_hashes,
            "calibration_dataset_sha256": calibration_dataset_hashes,
            "scenario_count_per_seed": summary["scenario_count_per_seed"],
            "max_test_scenarios": args.max_test_scenarios,
            "baseline_model_names": summary["baseline_model_names"],
            "baseline_model_base_url": base_url,
            "model_digests": identity["model_digests"],
            "run_identity_sha256": sha256_file(state),
            "ollama_temperature": 0.0,
            "input_rows_sha256": sha256_file(rows_path),
        },
    )
    (out / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    print(f"Saved E2 scenario rows: {rows_path.resolve()}")
    print(f"Saved E2 summary and manifest under: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
