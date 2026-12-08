"""Paired L=1 versus longer flow/session-sequence evaluation for TFACD.

Requires apply_research_patches.py to add common session splits, split hashes,
final-row indices, configurable model output directories, and raw prediction CSVs.

The data/preprocessor is fitted ONCE per sequence length using the same canonical
session split. Models are then retrained with each requested training seed. Metrics
for the primary L=1 vs L>1 comparison are recomputed on the *same raw held-out rows*:
only L>1 window endpoints are used for both models. Full-test metrics are retained
separately as descriptive context, not used as the paired comparison.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import platform
import statistics
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import yaml
from scipy.stats import t as student_t
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

from tfacd.common.config import load_config
from tfacd.common.reproducibility import seed_everything
from tfacd.data.preprocess import preprocess
from tfacd.training.centralized import run_centralized


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def npz_array_shape(path: Path, array_name: str) -> tuple[int, ...]:
    """Read an NPZ member NPY header without expanding the potentially huge array."""
    with zipfile.ZipFile(path, "r") as archive:
        with archive.open(f"{array_name}.npy", "r") as handle:
            version = np.lib.format.read_magic(handle)
            shape, _fortran_order, _dtype = np.lib.format._read_array_header(handle, version)
    return tuple(int(v) for v in shape)


def ci95(values: list[float]) -> dict[str, float | int | None]:
    n = len(values)
    mean = float(statistics.mean(values)) if n else float("nan")
    if n < 2:
        return {"n": n, "mean": mean, "std": None, "ci95_low": None, "ci95_high": None}
    sd = float(statistics.stdev(values))
    half = float(student_t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return {"n": n, "mean": mean, "std": sd, "ci95_low": mean - half, "ci95_high": mean + half}


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=True, allow_unicode=True), encoding="utf-8")


def verify_split_manifests(per_length: dict[int, Path], split_seed: int) -> dict[str, Any]:
    manifests = {length: read_json(path / "session_split_manifest.json") for length, path in per_length.items()}
    hashes = {length: m.get("session_split_sha256") for length, m in manifests.items()}
    if len(set(hashes.values())) != 1 or None in hashes.values():
        raise RuntimeError(
            f"Session split mismatch: {hashes}. Do not compare L=1 and L>1 until the split implementation is fixed."
        )
    for length, manifest in manifests.items():
        actual_seed = manifest.get("split_parameters", {}).get("seed")
        if actual_seed != split_seed:
            raise RuntimeError(f"Split manifest for L={length} has seed={actual_seed}, expected canonical split seed={split_seed}.")
    return {"canonical_split_seed": split_seed, "session_split_sha256": next(iter(hashes.values())), "by_length": manifests}


def calculate_metrics(frame: pd.DataFrame, class_names: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    if frame.empty:
        raise ValueError("No aligned test predictions remain after matching raw held-out row indices.")
    y_true = frame["true_class"].astype(str).tolist()
    y_pred = frame["predicted_class"].astype(str).tolist()
    labels = [str(x) for x in class_names]
    report = classification_report(y_true, y_pred, labels=labels, target_names=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    metrics = {
        "n_samples": int(len(frame)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }
    return metrics, {"labels": labels, "matrix": cm, "per_class_report": report}


def prediction_row_ids(path: Path, length: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if length == 1:
        column = "raw_row_index"
    else:
        column = "final_row_index"
    if column not in frame.columns:
        raise RuntimeError(f"{path} must contain {column!r}; apply the full research patch and rerun training.")
    frame[column] = pd.to_numeric(frame[column], errors="raise").astype("int64")
    return frame


def paired_rows(l1_predictions: pd.DataFrame, temporal_predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Match L=1 rows to the final raw observation of each temporal test window."""
    final_rows = temporal_predictions["final_row_index"].astype("int64").tolist()
    if len(final_rows) != len(set(final_rows)):
        raise RuntimeError("Temporal test windows share endpoint row indices. Use a stride that gives unique endpoints for this paired evaluator.")
    l1_indexed = l1_predictions.set_index("raw_row_index", drop=False)
    missing = sorted(set(final_rows) - set(l1_indexed.index.astype("int64")))
    if missing:
        raise RuntimeError(
            f"Cannot align L=1 and temporal test rows: {len(missing)} temporal endpoints are absent from L=1 held-out rows. "
            "The L=1/L>1 split membership or row-index export does not match."
        )
    l1_aligned = l1_indexed.loc[final_rows].reset_index(drop=True)
    temporal_aligned = temporal_predictions.reset_index(drop=True)
    if l1_aligned["true_class"].astype(str).tolist() != temporal_aligned["true_class"].astype(str).tolist():
        raise RuntimeError("Ground-truth labels disagree at matched raw row endpoints; refuse to report a paired comparison.")
    return l1_aligned, temporal_aligned, final_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/edge_iiot.yaml")
    parser.add_argument("--output-dir", default="artifacts/experiments/sequence_length_comparison")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42], help="Use one seed for a pilot; five fixed training seeds for final results.")
    parser.add_argument("--lengths", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--temporal-stride", type=int, default=8,
                        help="Window stride for L>1. Use 8 for a low-overlap primary run; test stride 4 separately as sensitivity analysis.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional short pilot override; do not use pilot metrics as final thesis results.")
    parser.add_argument("--skip-preprocessing", action="store_true", help="Reuse prepared outputs only if their split manifests and metadata exist.")
    args = parser.parse_args()

    if len(args.seeds) < 1 or len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("--seeds must contain one or more unique integer seeds.")
    if len(args.lengths) != 2 or len(set(args.lengths)) != 2 or 1 not in args.lengths or any(x < 1 for x in args.lengths):
        raise SystemExit("Run one paired comparison per invocation, e.g. --lengths 1 8 or --lengths 1 16.")
    if args.temporal_stride < 1:
        raise SystemExit("--temporal-stride must be positive")

    base = load_config(args.config)
    if base.get("data", {}).get("split_strategy") != "session_temporal":
        raise SystemExit("Controlled comparison requires data.split_strategy='session_temporal'.")
    raw_csv = Path(base["data"]["raw_csv"]).expanduser()
    if not raw_csv.exists():
        raise SystemExit(f"Dataset not found: {raw_csv}. Check data.raw_csv in {args.config}.")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    split_seed = args.seeds[0]
    prepared_dirs: dict[int, Path] = {}
    prep_config_paths: dict[int, Path] = {}
    code_paths = [
        Path("src/tfacd/data/preprocess.py"), Path("src/tfacd/data/temporal.py"),
        Path("src/tfacd/data/sequences.py"), Path("src/tfacd/models/cnn_bilstm.py"),
        Path("src/tfacd/training/centralized.py"), Path("src/tfacd/training/engine.py"),
        Path("scripts/run_sequence_length_comparison.py"), Path("scripts/plot_sequence_length_comparison.py"),
    ]
    code_hashes = {str(p): sha256(p) for p in code_paths if p.exists()}
    raw_hash = sha256(raw_csv)

    # Preprocess once per sequence length. The chronological session partition is
    # fixed; training seeds vary model initialization and minibatch order, not data membership.
    for length in args.lengths:
        prepared_dir = output / "prepared" / f"L{length}"
        prep_cfg = copy.deepcopy(base)
        prep_cfg["seed"] = int(split_seed)
        prep_cfg["data"]["sequence_length"] = int(length)
        prep_cfg["data"]["sequence_stride"] = 1 if length == 1 else int(args.temporal_stride)
        prep_cfg["data"]["output_dir"] = str(prepared_dir)
        if args.epochs is not None:
            prep_cfg["training"]["epochs"] = int(args.epochs)
        prep_cfg_path = output / "configs" / f"prepare_L{length}.yaml"
        write_yaml(prep_cfg_path, prep_cfg)
        prep_config_paths[length] = prep_cfg_path
        prepared_dirs[length] = prepared_dir
        if not args.skip_preprocessing:
            seed_everything(split_seed)
            prepared = preprocess(prep_cfg)
            del prepared
            gc.collect()
        elif not (prepared_dir / "prepared.npz").exists() or not (prepared_dir / "session_split_manifest.json").exists():
            raise SystemExit(f"Cannot reuse incomplete prepared output: {prepared_dir}")

        metadata = read_json(prepared_dir / "metadata.json")
        shape = npz_array_shape(prepared_dir / "prepared.npz", "x_train")
        if length == 1:
            if len(shape) != 2 or metadata.get("temporal_windows") is not False:
                raise RuntimeError(f"L=1 output is not the row baseline: shape={shape}, metadata={metadata}")
        elif len(shape) != 3 or shape[1] != length or not metadata.get("temporal_windows"):
            raise RuntimeError(f"L={length} output is not temporal: shape={shape}, metadata={metadata}")
        print(f"Prepared L={length}: train_shape={shape}, data_dir={prepared_dir}")
        gc.collect()

    split_verification = verify_split_manifests(prepared_dirs, split_seed)
    # Feature dimensions and class vocabulary must match for the paired comparison.
    all_metadata = {length: read_json(prepared_dirs[length] / "metadata.json") for length in args.lengths}
    feature_dims = {length: item.get("feature_dim") for length, item in all_metadata.items()}
    class_lists = {length: item.get("classes") for length, item in all_metadata.items()}
    if len(set(feature_dims.values())) != 1:
        raise RuntimeError(f"Feature dimensions differ by sequence length: {feature_dims}")
    if len({tuple(items or []) for items in class_lists.values()}) != 1:
        raise RuntimeError("Class vocabulary differs by sequence length. Refuse comparison to avoid hiding absent classes.")
    class_names = [str(x) for x in next(iter(class_lists.values()))]

    runs: list[dict[str, Any]] = []
    for seed in args.seeds:
        for length in args.lengths:
            run_dir = output / f"seed_{seed}" / f"L{length}"
            model_dir = run_dir / "models"
            cfg = copy.deepcopy(base)
            cfg["seed"] = int(seed)  # exact model-training seed; split provenance is recorded separately
            cfg["data"]["sequence_length"] = int(length)
            cfg["data"]["sequence_stride"] = 1 if length == 1 else int(args.temporal_stride)
            cfg["data"]["output_dir"] = str(prepared_dirs[length])
            cfg["training"]["output_dir"] = str(model_dir)
            if args.epochs is not None:
                cfg["training"]["epochs"] = int(args.epochs)
            cfg_path = run_dir / "config.yaml"
            write_yaml(cfg_path, cfg)
            seed_everything(seed)
            checkpoint_path = run_centralized(cfg)
            metrics_path = model_dir / "centralized_metrics.json"
            predictions_path = model_dir / "test_predictions.csv"
            if not metrics_path.exists() or not predictions_path.exists():
                raise RuntimeError(f"Training did not produce expected metric/prediction artifacts for seed={seed}, L={length}.")
            metrics = read_json(metrics_path)
            prediction_count = sum(1 for _ in predictions_path.open("r", encoding="utf-8")) - 1
            runs.append({
                "seed": seed, "sequence_length": length,
                "sequence_stride": cfg["data"]["sequence_stride"],
                "full_test_metrics": metrics["test"],
                "full_test_report": metrics.get("test_per_class_report", {}),
                "prediction_count": prediction_count,
                "classes": class_names,
                "config_path": cfg_path,
                "checkpoint_path": checkpoint_path,
                "metrics_path": metrics_path,
                "predictions_path": predictions_path,
                "prepared_path": prepared_dirs[length] / "prepared.npz",
                "metadata_path": prepared_dirs[length] / "metadata.json",
                "split_manifest_path": prepared_dirs[length] / "session_split_manifest.json",
                "prep_config_path": prep_config_paths[length],
            })
            print(f"Completed seed={seed}, L={length}: full-test macro-F1={metrics['test']['macro_f1']:.4f}; checkpoint={checkpoint_path}")

    # Primary paired analysis: for each L>1, evaluate L=1 on the same final-row
    # endpoint subset as that temporal model, with label identity checked exactly.
    comparison_rows: list[dict[str, Any]] = []
    per_run_rows: list[dict[str, Any]] = []
    aligned_metrics_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    aligned_reports_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    aligned_counts_by_key: dict[tuple[int, int], int] = {}
    lookup = {(r["seed"], r["sequence_length"]): r for r in runs}
    for seed in args.seeds:
        l1 = lookup[(seed, 1)]
        l1_predictions = prediction_row_ids(l1["predictions_path"], 1)
        for length in args.lengths:
            if length == 1:
                continue
            temporal = lookup[(seed, length)]
            temporal_predictions = prediction_row_ids(temporal["predictions_path"], length)
            l1_aligned, temporal_aligned, endpoint_rows = paired_rows(l1_predictions, temporal_predictions)
            for run, aligned in ((l1, l1_aligned), (temporal, temporal_aligned)):
                m, details = calculate_metrics(aligned, class_names)
                key = (seed, run["sequence_length"])
                aligned_metrics_by_key[key] = m
                aligned_reports_by_key[key] = details
                aligned_counts_by_key[key] = len(aligned)
                # Save aligned predictions for independent reproduction of every paired metric.
                aligned_out = output / f"seed_{seed}" / f"L{run['sequence_length']}" / "aligned_test_predictions.csv"
                aligned.to_csv(aligned_out, index=False)
                run["aligned_prediction_path"] = aligned_out
                run["aligned_raw_test_row_count"] = len(aligned)
                run["aligned_test_metrics"] = m
            del l1_aligned, temporal_aligned, temporal_predictions
            gc.collect()
        del l1_predictions
        gc.collect()

    # For a single requested sequence length, emit the full test metrics but no paired difference.
    for r in runs:
        seed, length = r["seed"], r["sequence_length"]
        for metric, value in r["full_test_metrics"].items():
            if isinstance(value, (int, float)):
                per_run_rows.append({"seed": seed, "sequence_length": length, "scope": "full_test", "metric": metric, "value": value,
                                     "n_samples": int(r["prediction_count"])})
        aligned = r.get("aligned_test_metrics")
        if aligned:
            for metric, value in aligned.items():
                if isinstance(value, (int, float)):
                    per_run_rows.append({"seed": seed, "sequence_length": length, "scope": "aligned_endpoint_test", "metric": metric,
                                         "value": value, "n_samples": aligned_counts_by_key[(seed, length)]})

    for length in [x for x in args.lengths if x != 1]:
        metrics_names = sorted(set.intersection(*[
            set(aligned_metrics_by_key[(seed, 1)]) & set(aligned_metrics_by_key[(seed, length)]) for seed in args.seeds
        ]))
        for metric in metrics_names:
            l1_values = [float(aligned_metrics_by_key[(seed, 1)][metric]) for seed in args.seeds]
            l_values = [float(aligned_metrics_by_key[(seed, length)][metric]) for seed in args.seeds]
            diffs = [b - a for a, b in zip(l1_values, l_values)]
            s1, st, sd = ci95(l1_values), ci95(l_values), ci95(diffs)
            comparison_rows.append({
                "comparison": f"L{length}-minus-L1", "scope": "aligned_endpoint_test", "class": None, "metric": metric,
                "L1_mean": s1["mean"], "L1_sd": s1["std"], f"L{length}_mean": st["mean"], f"L{length}_sd": st["std"],
                "paired_difference_mean": sd["mean"], "paired_difference_sd": sd["std"],
                "paired_difference_ci95_low": sd["ci95_low"], "paired_difference_ci95_high": sd["ci95_high"],
                "n_paired_seeds": len(args.seeds), "aligned_endpoint_count_per_seed": [aligned_counts_by_key[(seed, length)] for seed in args.seeds],
            })
        classes = [str(x) for x in class_names]
        for class_name in classes:
            for metric in ("precision", "recall", "f1-score"):
                l1_values = [float(aligned_reports_by_key[(seed, 1)]["per_class_report"].get(class_name, {}).get(metric, 0.0)) for seed in args.seeds]
                l_values = [float(aligned_reports_by_key[(seed, length)]["per_class_report"].get(class_name, {}).get(metric, 0.0)) for seed in args.seeds]
                diffs = [b - a for a, b in zip(l1_values, l_values)]
                s1, st, sd = ci95(l1_values), ci95(l_values), ci95(diffs)
                support_values_l1 = [int(aligned_reports_by_key[(seed, 1)]["per_class_report"].get(class_name, {}).get("support", 0)) for seed in args.seeds]
                support_values_l = [int(aligned_reports_by_key[(seed, length)]["per_class_report"].get(class_name, {}).get("support", 0)) for seed in args.seeds]
                comparison_rows.append({
                    "comparison": f"L{length}-minus-L1", "scope": "per_class_aligned_endpoint_test", "class": class_name, "metric": metric,
                    "L1_mean": s1["mean"], "L1_sd": s1["std"], f"L{length}_mean": st["mean"], f"L{length}_sd": st["std"],
                    "paired_difference_mean": sd["mean"], "paired_difference_sd": sd["std"],
                    "paired_difference_ci95_low": sd["ci95_low"], "paired_difference_ci95_high": sd["ci95_high"],
                    "L1_support_mean": statistics.mean(support_values_l1), f"L{length}_support_mean": statistics.mean(support_values_l),
                    "n_paired_seeds": len(args.seeds),
                })

    # Raw run table excludes DataFrame objects; those are saved above as CSVs.
    flat_runs = []
    for r in runs:
        record = {k: v for k, v in r.items() if k not in {"classes", "full_test_report", "full_test_metrics", "aligned_test_metrics"}}
        record["full_test_macro_f1"] = r["full_test_metrics"].get("macro_f1")
        for key, value in r["full_test_metrics"].items():
            if isinstance(value, (int, float)):
                record[f"full_test_{key}"] = value
        for key, value in r.get("aligned_test_metrics", {}).items():
            if isinstance(value, (int, float)):
                record[f"aligned_test_{key}"] = value
        for key in ("config_path", "checkpoint_path", "metrics_path", "predictions_path", "prepared_path", "metadata_path", "split_manifest_path", "prep_config_path", "aligned_prediction_path"):
            if key in record:
                record[key] = str(record[key])
        for key, path_key in [("config_sha256", "config_path"), ("checkpoint_sha256", "checkpoint_path"),
                              ("metrics_sha256", "metrics_path"), ("predictions_sha256", "predictions_path"),
                              ("prepared_sha256", "prepared_path"), ("metadata_sha256", "metadata_path"),
                              ("split_manifest_sha256", "split_manifest_path"), ("prep_config_sha256", "prep_config_path")]:
            record[key] = sha256(r[path_key])
        if r.get("aligned_prediction_path"):
            record["aligned_predictions_sha256"] = sha256(r["aligned_prediction_path"])
        flat_runs.append(record)

    pd.DataFrame(flat_runs).to_csv(output / "sequence_length_metrics_per_run.csv", index=False)
    pd.DataFrame(per_run_rows).to_csv(output / "sequence_length_per_run_metric_long.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(output / "sequence_length_comparison_summary.csv", index=False)
    manifest = {
        "experiment": "TFACD paired sequence-length evaluation with aligned endpoint test sets",
        "seeds": args.seeds, "sequence_lengths": args.lengths, "temporal_stride": args.temporal_stride,
        "canonical_split_seed": split_seed,
        "note": "Primary comparisons use the same raw test-row endpoints selected by each L>1 test-window set. L=1 predictions are filtered to those endpoints. Full-test results are retained separately.",
        "temporal_label_rule": "Each sequence is labelled using its final row's label.",
        "raw_dataset_path": str(raw_csv.resolve()), "raw_dataset_sha256": raw_hash,
        "base_config_path": str(Path(args.config).resolve()), "base_config_sha256": sha256(args.config),
        "code_hashes": code_hashes,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
        "command_argv": sys.argv, "paired_session_splits": split_verification,
        "runs": flat_runs,
    }
    (output / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(f"\nSaved per-run metrics: {output / 'sequence_length_metrics_per_run.csv'}")
    print(f"Saved paired comparisons: {output / 'sequence_length_comparison_summary.csv'}")
    print(f"Saved manifest: {output / 'experiment_manifest.json'}")

    try:
        # When invoked as `python scripts/run_sequence_length_comparison.py`,
        # the scripts directory is sys.path[0], so import its sibling directly.
        try:
            from plot_sequence_length_comparison import make_plots
        except ImportError:
            from scripts.plot_sequence_length_comparison import make_plots
        make_plots(output)
    except Exception as exc:
        print(f"Graph generation skipped: {exc}. Run scripts/plot_sequence_length_comparison.py separately.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
