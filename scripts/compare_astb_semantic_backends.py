"""Compare matched CPU/CUDA Sentence-BERT ASTB ablation runs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

METRICS = (
    "far_unsafe",
    "legitimate_automation_rate",
    "human_review_rate",
    "macro_f1",
    "latency_p95_ms",
)
VARIANTS = ("semantic_plus_policy", "full_astb")


def compare_runs(
    tfidf_manifest: dict[str, Any],
    tfidf_summary: dict[str, Any],
    cpu_manifest: dict[str, Any],
    cpu_summary: dict[str, Any],
    cuda_manifest: dict[str, Any],
    cuda_summary: dict[str, Any],
) -> dict[str, Any]:
    for label, manifest, summary, backend, device in (
        ("TF-IDF", tfidf_manifest, tfidf_summary, "tfidf", None),
        ("SBERT CPU", cpu_manifest, cpu_summary, "sbert", "cpu"),
        ("SBERT CUDA", cuda_manifest, cuda_summary, "sbert", "cuda"),
    ):
        if manifest.get("semantic_backend") != backend or summary.get("semantic_backend") != backend:
            raise ValueError(f"{label} run did not use the expected {backend} backend")
        if manifest.get("semantic_device") != device or summary.get("semantic_device") != device:
            raise ValueError(f"{label} run manifest has an unexpected device")
        if manifest.get("evaluated_split") != "test" or summary.get("evaluated_split") != "test":
            raise ValueError(f"{label} comparison requires a frozen test-split run")

    manifests = (tfidf_manifest, cpu_manifest, cuda_manifest)
    if cpu_manifest.get("semantic_model_name") != cuda_manifest.get("semantic_model_name"):
        raise ValueError("CPU and CUDA runs used different semantic models")
    cpu_hashes = cpu_manifest.get("test_dataset_sha256")
    if not isinstance(cpu_hashes, dict):
        raise ValueError("Missing test scenario hashes")
    for manifest in manifests:
        if manifest.get("seeds") != cpu_manifest.get("seeds"):
            raise ValueError("TF-IDF and SBERT runs used different seeds")
        if manifest.get("test_dataset_sha256") != cpu_hashes:
            raise ValueError("Runs do not share identical test scenario hashes")
    for key in (
        "oracle_sha256",
        "predictor_policy_sha256",
        "policy_sha256",
        "threat_mapping_sha256",
        "config_sha256",
        "prediction_thresholds",
        "calibration_fraction",
    ):
        if not all(manifest.get(key) == cpu_manifest.get(key) for manifest in manifests):
            raise ValueError(f"Runs have mismatched experiment setting {key!r}")

    tfidf_variants = tfidf_summary.get("variants", {})
    cpu_variants = cpu_summary.get("variants", {})
    cuda_variants = cuda_summary.get("variants", {})
    results: list[dict[str, Any]] = []
    for variant in VARIANTS:
        if any(variant not in variants for variants in (tfidf_variants, cpu_variants, cuda_variants)):
            raise ValueError(f"Missing required E5 variant {variant!r}")
        metrics: dict[str, dict[str, float]] = {}
        for metric in METRICS:
            tfidf_value = tfidf_variants[variant].get(metric)
            cpu_value = cpu_variants[variant].get(metric)
            cuda_value = cuda_variants[variant].get(metric)
            values = (tfidf_value, cpu_value, cuda_value)
            if any(not isinstance(value, (int, float)) for value in values):
                raise ValueError(f"Missing numeric metric {metric!r} for variant {variant!r}")
            metrics[metric] = {
                "tfidf": float(tfidf_value),
                "sbert_cpu": float(cpu_value),
                "sbert_cuda": float(cuda_value),
                "sbert_cpu_minus_tfidf": float(cpu_value) - float(tfidf_value),
                "sbert_cuda_minus_sbert_cpu": float(cuda_value) - float(cpu_value),
            }
        results.append({"variant": variant, "metrics": metrics})
    return {
        "semantic_model_name": cpu_manifest["semantic_model_name"],
        "seeds": cpu_manifest["seeds"],
        "evaluated_split": "test",
        "aggregation": (
            "Metrics are means across seeds; latency_p95_ms is the mean of the "
            "per-seed p95 latencies."
        ),
        "test_dataset_sha256": cpu_hashes,
        "results": results,
    }


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _summary(directory: Path) -> dict:
    from tfacd.evaluation.reporting import refresh_authorization_metrics

    return refresh_authorization_metrics(_read_json(directory / "component_ablation_summary.json"),
                                         directory / "component_ablation_rows.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tfidf-dir", default="artifacts/second_review/astb_five_seed_tfidf")
    parser.add_argument("--cpu-dir", default="artifacts/second_review/astb_five_seed_sbert_cpu")
    parser.add_argument("--cuda-dir", default="artifacts/second_review/astb_five_seed_sbert_cuda")
    parser.add_argument("--output-dir", default="artifacts/second_review/astb_sbert_comparison")
    args = parser.parse_args()

    tfidf_dir = Path(args.tfidf_dir)
    cpu_dir = Path(args.cpu_dir)
    cuda_dir = Path(args.cuda_dir)
    result = compare_runs(
        _read_json(tfidf_dir / "experiment_manifest.json"),
        _summary(tfidf_dir),
        _read_json(cpu_dir / "experiment_manifest.json"),
        _summary(cpu_dir),
        _read_json(cuda_dir / "experiment_manifest.json"),
        _summary(cuda_dir),
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out / "semantic_backend_comparison.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    csv_rows = []
    for result_row in result["results"]:
        for metric, values in result_row["metrics"].items():
            row: dict[str, Any] = {
                "variant": result_row["variant"],
                "metric": metric,
                **values,
            }
            csv_rows.append(row)
    with (out / "semantic_backend_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    headers = [
        "Variant", "Metric", "TF-IDF", "SBERT CPU", "SBERT CUDA",
        "CPU - TF-IDF", "CUDA - CPU",
    ]
    lines = [
        "# Matched semantic backend comparison",
        "",
        result["aggregation"],
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for result_row in result["results"]:
        for metric in METRICS:
            metric_values = result_row["metrics"][metric]
            values = [
                result_row["variant"],
                metric,
                *(f"{metric_values[key]:.6f}" for key in (
                    "tfidf",
                    "sbert_cpu",
                    "sbert_cuda",
                    "sbert_cpu_minus_tfidf",
                    "sbert_cuda_minus_sbert_cpu",
                )),
            ]
            lines.append("| " + " | ".join(values) + " |")
    (out / "semantic_backend_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved matched CPU/CUDA comparison under {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
