"""Create thesis figures from scripts/run_astb_llm_in_loop.py outputs.

Native-track and post-generation mutation results are deliberately separate:
Figure titles and filenames keep that distinction explicit.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t


METRICS = [
    ("UABR", "Unsafe action blocking rate"),
    ("FAR", "False authorization rate"),
    ("FRR", "False rejection rate"),
    ("legitimate_automation_rate", "Oracle-ALLOW preservation rate"),
    ("human_review_rate", "Human-review rate"),
]


def summary_metric(payload: dict[str, Any], path_name: str, metric_name: str) -> dict[str, Any]:
    return payload.get(path_name, {}).get("metrics", {}).get(metric_name, {})


def _mean_and_error(payload: dict[str, Any], variant: str, metric: str) -> tuple[float | None, float, float]:
    data = summary_metric(payload, variant, metric)
    mean = data.get("mean")
    low = data.get("ci95_low")
    high = data.get("ci95_high")
    if mean is None:
        return None, 0.0, 0.0
    if low is None or high is None:
        return float(mean), 0.0, 0.0
    return float(mean), max(0.0, float(mean) - float(low)), max(0.0, float(high) - float(mean))


def plot_one(summary_path: Path, output_dir: Path, track: str) -> list[Path]:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    title_prefix = "Native LLM proposal" if track == "native" else "LLM proposal + known post-generation mutation"

    # Safety trade-off figure. Undefined UABR/FAR are shown as missing, not zero,
    # when the native LLM proposal set contains no unsafe-labeled outputs.
    names = ["Without ASTB", "With ASTB"]
    fig, ax = plt.subplots(figsize=(11, 6))
    positions = np.arange(len(METRICS))
    width = 0.34
    any_values = False
    for j, variant in enumerate(("aggregate_without_astb", "aggregate_astb")):
        means, lows, highs = [], [], []
        display_positions = []
        for idx, (key, _label) in enumerate(METRICS):
            mean, err_low, err_high = _mean_and_error(payload, variant, key)
            if mean is None:
                continue
            any_values = True
            means.append(mean)
            lows.append(err_low)
            highs.append(err_high)
            display_positions.append(idx + (j - 0.5) * width)
        if means:
            ax.bar(display_positions, means, width, yerr=[lows, highs], capsize=3, label=names[j])
    ax.set_xticks(positions, [label for _, label in METRICS], rotation=18, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Rate (mean across seeds; 95% CI when at least two seeds)")
    ax.set_title(f"{title_prefix}: safety and legitimate-action trade-offs")
    ax.legend()
    fig.tight_layout()
    if any_values:
        path = output_dir / f"astb_llm_{track}_safety_rates.png"
        fig.savefig(path, dpi=220)
        created.append(path)
    plt.close(fig)

    # Latency comparison: LLM-only versus end-to-end with ASTB. With no ASTB,
    # end-to-end is correctly equal to the LLM inference time, not LLM+ASTB.
    latency_metrics = [
        ("llm_latency_mean_ms", "LLM inference mean (ms)"),
        ("end_to_end_latency_mean_ms", "End-to-end mean (ms)"),
        ("llm_latency_p95_ms", "LLM inference p95 (ms)"),
        ("end_to_end_latency_p95_ms", "End-to-end p95 (ms)"),
    ]
    means = []
    lows = []
    highs = []
    labels = []
    for key, label in latency_metrics:
        pair = []
        for variant in ("aggregate_without_astb", "aggregate_astb"):
            mean, low, high = _mean_and_error(payload, variant, key)
            pair.append((mean, low, high))
        if any(item[0] is not None for item in pair):
            labels.append(label)
            means.append([0.0 if item[0] is None else item[0] for item in pair])
            lows.append([item[1] for item in pair])
            highs.append([item[2] for item in pair])
    if labels:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        x = np.arange(len(labels))
        width = 0.36
        for j, label in enumerate(names):
            values = [row[j] for row in means]
            err_lo = [row[j] for row in lows]
            err_hi = [row[j] for row in highs]
            ax.bar(x + (j - 0.5) * width, values, width, yerr=[err_lo, err_hi], capsize=3, label=label)
        ax.set_xticks(x, labels, rotation=15, ha="right")
        ax.set_ylabel("Milliseconds")
        ax.set_title(f"{title_prefix}: inference and end-to-end latency")
        ax.legend()
        fig.tight_layout()
        path = output_dir / f"astb_llm_{track}_latency.png"
        fig.savefig(path, dpi=220)
        plt.close(fig)
        created.append(path)

    # Seed-level variability is useful when multiple seeds have been run.
    per_seed = payload.get("per_seed", [])
    if len(per_seed) >= 2:
        for metric, label in [("UABR", "UABR"), ("FAR", "FAR"), ("FRR", "FRR"), ("legitimate_automation_rate", "Oracle-ALLOW LAR"), ("human_review_rate", "Human-review rate")]:
            fig, ax = plt.subplots(figsize=(8, 5))
            for variant, legend_label in [("without_astb", "Without ASTB"), ("astb", "With ASTB")]:
                seed_labels, values = [], []
                for item in per_seed:
                    metric_value = item.get(variant, {}).get(metric)
                    if metric_value is not None:
                        seed_labels.append(str(item.get("seed")))
                        values.append(float(metric_value))
                if values:
                    ax.plot(seed_labels, values, marker="o", label=legend_label)
            ax.set_ylim(0.0, 1.05)
            ax.set_xlabel("Seed")
            ax.set_ylabel(label)
            ax.set_title(f"{title_prefix}: {label} variability by seed")
            ax.legend()
            fig.tight_layout()
            path = output_dir / f"astb_llm_{track}_{metric.lower()}_by_seed.png"
            fig.savefig(path, dpi=220)
            plt.close(fig)
            created.append(path)

    return created





def paired_difference_summary(values: list[float]) -> dict[str, Any]:
    """Student-t summary of paired per-seed differences (ASTB minus bypass)."""
    if not values:
        return {"n_seeds": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    mean = float(statistics.mean(values))
    if len(values) < 2:
        return {"n_seeds": len(values), "mean": mean, "std": None, "ci95_low": None, "ci95_high": None}
    sd = float(statistics.stdev(values))
    half = float(student_t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values)))
    return {"n_seeds": len(values), "mean": mean, "std": sd, "ci95_low": mean - half, "ci95_high": mean + half}


def plot_paired_differences(summary_path: Path, output_dir: Path, track: str) -> Path | None:
    """Plot paired metric changes; positive means ASTB rate minus bypass rate."""
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    per_seed = payload.get("per_seed", [])
    metrics = [("UABR", "UABR"), ("FAR", "FAR"), ("FRR", "FRR"), ("legitimate_automation_rate", "Oracle-ALLOW LAR"),
               ("human_review_rate", "Human review rate")]
    labels, means, low_errors, high_errors = [], [], [], []
    for key, label in metrics:
        diffs = []
        for item in per_seed:
            before = item.get("without_astb", {}).get(key)
            after = item.get("astb", {}).get(key)
            if before is not None and after is not None:
                diffs.append(float(after) - float(before))
        summary = paired_difference_summary(diffs)
        if summary["mean"] is None:
            continue
        mean = float(summary["mean"])
        low = summary["ci95_low"]
        high = summary["ci95_high"]
        labels.append(label)
        means.append(mean)
        low_errors.append(max(0.0, mean - float(low)) if low is not None else 0.0)
        high_errors.append(max(0.0, float(high) - mean) if high is not None else 0.0)
    if not labels:
        return None
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(labels))
    ax.axhline(0.0, linewidth=1)
    ax.errorbar(x, means, yerr=[low_errors, high_errors], fmt="o", capsize=4)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("Paired rate difference (ASTB − bypass); 95% CI when n ≥ 2")
    ax.set_title(("Native LLM proposals" if track == "native" else "Known post-generation mutation challenge")
                 + ": paired safety metric change")
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"astb_llm_{track}_paired_safety_differences.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def write_paired_comparison_table(input_dir: Path, output_dir: Path) -> Path:
    """Side-by-side seed means, paired CIs, and pooled counts for the thesis."""
    rate_counts = {
        "UABR": ("uabr_numerator", "uabr_denominator"),
        "FAR": ("far_numerator", "far_denominator"),
        "FRR": ("frr_numerator", "frr_denominator"),
        "legitimate_automation_rate": ("lar_numerator", "lar_denominator"),
        "human_review_rate": ("human_review_numerator", "human_review_denominator"),
    }
    rows: list[dict[str, Any]] = []
    for track, filename in [("native", "native_summary.json"), ("mutated_plan", "mutated_plan_summary.json")]:
        path = input_dir / filename
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        per_seed = payload.get("per_seed", [])
        metric_names = list(rate_counts) + [
            "non_unsafe_allow_rate", "unsafe_human_review_rate", "legitimate_human_review_rate",
            "llm_latency_mean_ms", "llm_latency_p95_ms",
            "end_to_end_latency_mean_ms", "end_to_end_latency_p95_ms",
        ]
        for metric in metric_names:
            paired_before: list[float] = []
            paired_after: list[float] = []
            for item in per_seed:
                before = item.get("without_astb", {}).get(metric)
                after = item.get("astb", {}).get(metric)
                if before is not None and after is not None:
                    paired_before.append(float(before))
                    paired_after.append(float(after))
            diffs = [after - before for before, after in zip(paired_before, paired_after)]
            diff_summary = paired_difference_summary(diffs)
            row: dict[str, Any] = {
                "track": track, "metric": metric, "n_paired_defined_seeds": len(diffs),
                "without_astb_seed_mean": statistics.mean(paired_before) if paired_before else None,
                "astb_seed_mean": statistics.mean(paired_after) if paired_after else None,
                "difference_astb_minus_bypass_mean": diff_summary["mean"],
                "paired_difference_sd": diff_summary["std"],
                "paired_difference_ci95_low": diff_summary["ci95_low"],
                "paired_difference_ci95_high": diff_summary["ci95_high"],
            }
            if metric in rate_counts:
                num_key, den_key = rate_counts[metric]
                for guard, prefix in [("without_astb", "bypass"), ("astb", "astb")]:
                    numerator = sum(int(item.get(guard, {}).get(num_key, 0) or 0) for item in per_seed)
                    denominator = sum(int(item.get(guard, {}).get(den_key, 0) or 0) for item in per_seed)
                    row[f"{prefix}_pooled_numerator"] = numerator
                    row[f"{prefix}_pooled_denominator"] = denominator
                    row[f"{prefix}_pooled_rate"] = numerator / denominator if denominator else None
            rows.append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = output_dir / "astb_llm_paired_comparison.csv"
    pd.DataFrame(rows).to_csv(result, index=False)
    return result

def write_thesis_table(input_dir: Path, output_dir: Path) -> Path:
    """Export pooled denominators and seed-level uncertainty in one thesis table."""
    rows: list[dict[str, Any]] = []
    rate_counts = {
        "UABR": ("uabr_numerator", "uabr_denominator"),
        "FAR": ("far_numerator", "far_denominator"),
        "FRR": ("frr_numerator", "frr_denominator"),
        "legitimate_automation_rate": ("lar_numerator", "lar_denominator"),
        "non_unsafe_allow_rate": ("legitimate_allow_numerator", "legitimate_allow_denominator"),
        "human_review_rate": ("human_review_numerator", "human_review_denominator"),
        "unsafe_human_review_rate": ("unsafe_human_review_numerator", "unsafe_human_review_denominator"),
        "legitimate_human_review_rate": ("legitimate_human_review_numerator", "legitimate_human_review_denominator"),
    }
    metric_keys = list(rate_counts) + [
        "llm_latency_mean_ms", "llm_latency_p95_ms",
        "end_to_end_latency_mean_ms", "end_to_end_latency_p95_ms",
    ]
    for track, filename in [("native", "native_summary.json"), ("mutated_plan", "mutated_plan_summary.json")]:
        path = input_dir / filename
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for guard, guard_key in [("without_astb", "aggregate_without_astb"), ("astb", "aggregate_astb")]:
            aggregate = payload.get(guard_key, {}).get("metrics", {})
            per_seed = payload.get("per_seed", [])
            total_actual = sum(int(item.get("actual_llm_plan_count", 0)) for item in per_seed)
            total_fallback = sum(int(item.get("fallback_plan_count", 0)) for item in per_seed)
            for metric in metric_keys:
                summary = aggregate.get(metric, {})
                values = []
                for item in per_seed:
                    value = item.get(guard, {}).get(metric)
                    if value is not None:
                        values.append(float(value))
                pooled_num = pooled_den = pooled_rate = None
                if metric in rate_counts:
                    num_key, den_key = rate_counts[metric]
                    pooled_num = sum(int(item.get(guard, {}).get(num_key, 0) or 0) for item in per_seed)
                    pooled_den = sum(int(item.get(guard, {}).get(den_key, 0) or 0) for item in per_seed)
                    pooled_rate = pooled_num / pooled_den if pooled_den else None
                rows.append({
                    "track": track,
                    "guard": guard,
                    "metric": metric,
                    "seed_mean": summary.get("mean"),
                    "seed_sd": summary.get("std"),
                    "ci95_low": summary.get("ci95_low"),
                    "ci95_high": summary.get("ci95_high"),
                    "n_defined_seeds": summary.get("n_seeds", len(values)),
                    "pooled_numerator": pooled_num,
                    "pooled_denominator": pooled_den,
                    "pooled_rate": pooled_rate,
                    "total_actual_llm_plans": total_actual,
                    "total_template_fallback_plans": total_fallback,
                    "latency_sample_count": sum(int(item.get(guard, {}).get("n", 0)) for item in per_seed) if "latency" in metric else None,
                })
    output_dir.mkdir(parents=True, exist_ok=True)
    result = output_dir / "astb_llm_thesis_summary.csv"
    pd.DataFrame(rows).to_csv(result, index=False)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="artifacts/second_review/astb_llm_in_loop")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    root = Path(args.input_dir)
    out = Path(args.output_dir) if args.output_dir else root / "plots"
    all_paths: list[Path] = []
    table_path = write_thesis_table(root, out)
    paired_table_path = write_paired_comparison_table(root, out)
    print(table_path.resolve())
    print(paired_table_path.resolve())
    for track, filename in [("native", "native_summary.json"), ("mutated_plan", "mutated_plan_summary.json")]:
        path = root / filename
        if not path.exists():
            print(f"Skipping missing summary: {path}")
            continue
        all_paths.extend(plot_one(path, out, track))
        paired_plot = plot_paired_differences(path, out, track)
        if paired_plot is not None:
            all_paths.append(paired_plot)
    for path in all_paths:
        print(path.resolve())
    if not all_paths:
        print("No figures generated. Run scripts/run_astb_llm_in_loop.py first.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
