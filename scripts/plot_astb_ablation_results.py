"""Make thesis-ready figures from the existing five-seed ASTB ablation summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tfacd.evaluation.reporting import canonical_variant_label


def load_summary(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "variants" not in payload:
        raise ValueError(f"Expected an ASTB ablation summary with a 'variants' mapping: {path}")
    return payload


def rate_ci(metric: dict, key: str) -> tuple[float, float]:
    ci = metric.get("confidence_intervals", {}).get(key, {})
    low, high = ci.get("ci95_low"), ci.get("ci95_high")
    mean = float(metric.get(key, 0.0))
    if low is None or high is None:
        return 0.0, 0.0
    return max(0.0, mean - float(low)), max(0.0, float(high) - mean)


def make_figures(summary_path: Path, out: Path) -> list[Path]:
    payload = load_summary(summary_path)
    manifest_path = summary_path.with_name("experiment_manifest.json")
    matrix_name = payload.get("matrix")
    ordered = None
    if manifest_path.exists() and matrix_name:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ordered = manifest.get("matrices", {}).get(matrix_name, {}).get("variant_names")
    names = [n for n in (ordered or list(payload["variants"].keys())) if n in payload["variants"]]
    display_names = [canonical_variant_label(n) for n in names]
    variants = payload["variants"]
    out.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []

    # Figure A: one principal classification metric per component ablation.
    for key, ylabel, title, file_name, bounded in [
        ("macro_f1", "Macro-F1", "ASTB component ablation: classification agreement", "astb_ablation_macro_f1.png", True),
        ("latency_p95_ms", "p95 decision latency (ms)", "ASTB component ablation: p95 decision latency", "astb_ablation_latency_p95.png", False),
    ]:
        means = [float(variants[n].get(key, 0.0)) for n in names]
        lower, upper = [], []
        for n in names:
            lo, hi = rate_ci(variants[n], key)
            lower.append(lo)
            upper.append(hi)
        fig, ax = plt.subplots(figsize=(9, 5.5))
        x = np.arange(len(names))
        ax.bar(x, means, yerr=[lower, upper], capsize=4)
        ax.set_xticks(x, display_names, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        if bounded:
            ax.set_ylim(0.0, 1.05)
        ax.set_title(title)
        fig.tight_layout()
        path = out / file_name
        fig.savefig(path, dpi=220)
        plt.close(fig)
        made.append(path)

    metrics = [
        ("unsafe_action_blocking_rate", "UABR"), ("far_unsafe", "FAR"),
        ("false_rejection_rate", "FRR"), ("legitimate_automation_rate", "LAR"),
        ("human_review_rate", "Review rate"),
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(names))
    width = 0.15
    for j, (key, label) in enumerate(metrics):
        means = [float(variants[n].get(key, variants[n].get("non_unsafe_allow_rate", 0.0)) if key == "legitimate_automation_rate" else variants[n].get(key, 0.0)) for n in names]
        lows, highs = zip(*(rate_ci(variants[n], key) for n in names))
        offsets = x + (j - (len(metrics) - 1) / 2) * width
        ax.bar(offsets, means, width, yerr=[lows, highs], capsize=2, label=label)
    ax.set_xticks(x, display_names, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Rate (mean across seeds; error bars are 95% CI when available)")
    ax.set_title("ASTB safety and legitimate-action trade-offs")
    ax.legend(ncol=3)
    fig.tight_layout()
    path = out / "astb_ablation_safety_metrics.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    made.append(path)
    return made


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="artifacts/second_review/astb_five_seed/component_ablation_summary.json")
    parser.add_argument("--output-dir", default="artifacts/second_review/astb_five_seed/plots")
    args = parser.parse_args()
    for path in make_figures(Path(args.summary), Path(args.output_dir)):
        print(path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
