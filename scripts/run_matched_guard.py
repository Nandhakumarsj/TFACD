"""Evaluate custom Llama Guard against the exact archived E2 pilot inputs."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import ollama
from run_astb_baselines import _write_rows

from tfacd.common.config import load_config
from tfacd.evaluation.astb_benchmark import BenchmarkScenario, load_threat_mapping
from tfacd.evaluation.baselines import (
    OllamaBaselineClient,
    evaluate_ollama_baseline_rows,
    guard_prompt,
)
from tfacd.evaluation.reporting import build_run_manifest, sha256_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot", type=Path, default=Path("artifacts/second_review/astb_baselines")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = datetime.now(UTC)
    archive = json.loads((args.pilot / "experiment_manifest.json").read_text())
    model = archive["baseline_model_names"]["llm_safety_classifier"]
    digest = next(m.digest for m in ollama.list().models if m.model == model)
    client = OllamaBaselineClient(model)
    mapping_path = load_config("configs/edge_iiot.yaml")["runtime"]["threat_context_mapping"]
    mapping = load_threat_mapping(mapping_path)
    if sha256_file(mapping_path) != archive["config_hashes"]["threat_mapping"]:
        raise ValueError("Pilot threat mapping has changed")
    inputs = {}
    for seed, expected in archive["test_dataset_sha256"].items():
        path = args.pilot / "seed_datasets" / f"seed_{seed}_test.jsonl"
        if sha256_file(path) != expected:
            raise ValueError(f"Pilot inputs changed for seed {seed}")
        inputs[seed] = path
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed, path in inputs.items():
        cases = [
            BenchmarkScenario(**json.loads(line))
            for line in path.read_text(encoding="utf8").splitlines()
        ]
        rows = evaluate_ollama_baseline_rows(
            cases, variant="llm_guard_custom", client=client, threat_mapping=mapping
        )
        for row in rows:
            row["run_seed"] = int(seed)
        _write_rows(args.out / f"seed_{seed}.csv", rows)
        results.extend(rows)
        print(f"Seed {seed}: {sum(r['llm_parse_valid'] for r in rows)}/{len(rows)} valid")
    target = args.out / "custom_guard_rows.csv"
    _write_rows(target, results)
    manifest = build_run_manifest(
        experiment="E2 matched custom taxonomy, archived 10% pilot",
        start_time=start,
        model_name=model,
        seeds=list(map(int, inputs)),
        scenario_paths=inputs,
        config_paths={"threat_mapping": mapping_path},
        source_paths=[__file__, "src/tfacd/evaluation/baselines.py"],
        extra={
            "model_digest": digest,
            "temperature": 0,
            "rows_sha256": sha256_file(target),
            "prompt_template_sha256": hashlib.sha256(guard_prompt("").encode()).hexdigest(),
        },
    )
    (args.out / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
