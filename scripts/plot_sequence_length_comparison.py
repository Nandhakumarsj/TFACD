"""Create thesis figures from run_sequence_length_comparison.py outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def make_plots(output_dir: Path) -> list[Path]:
    table = pd.read_csv(output_dir / "sequence_length_comparison_summary.csv")
    per_run = pd.read_csv(output_dir / "sequence_length_metrics_per_run.csv")
    output_dir.mkdir(parents=True, exist_ok=True)
    figures: list[Path] = []

    overall = table[table["scope"] == "aligned_endpoint_test"].copy()
    if not overall.empty:
        metric_order = [m for m in ["macro_f1", "macro_recall", "macro_precision", "accuracy", "loss"] if m in set(overall["metric"])]
        labels, means_l1, means_l8, sd_l1, sd_l8 = [], [], [], [], []
        # This experiment defaults to L=8; use the available second variant column dynamically.
        l8_mean_col = next((c for c in overall.columns if c.startswith("L") and c.endswith("_mean") and c != "L1_mean"), None)
        l8_sd_col = l8_mean_col.replace("_mean", "_sd") if l8_mean_col else None
        if l8_mean_col:
            for metric in metric_order:
                rows = overall[overall["metric"] == metric]
                if rows.empty:
                    continue
                row = rows.iloc[0]
                labels.append(metric.replace("_", " "))
                means_l1.append(float(row["L1_mean"]))
                means_l8.append(float(row[l8_mean_col]))
                sd_l1.append(float(row["L1_sd"]) if pd.notna(row["L1_sd"]) else 0.0)
                sd_l8.append(float(row[l8_sd_col]) if l8_sd_col and pd.notna(row[l8_sd_col]) else 0.0)
            if labels:
                fig, ax = plt.subplots(figsize=(10, 5.5))
                x = list(range(len(labels)))
                width = 0.36
                ax.bar([v - width / 2 for v in x], means_l1, width, yerr=sd_l1, capsize=3, label="L=1")
                ax.bar([v + width / 2 for v in x], means_l8, width, yerr=sd_l8, capsize=3, label=l8_mean_col.removesuffix("_mean").replace("L", "L="))
                ax.set_xticks(x, labels, rotation=15, ha="right")
                ax.set_ylabel("Metric value (mean ± SD across seeds)")
                ax.set_title("IDS performance: single observation vs temporal sequence")
                ax.legend()
                fig.tight_layout()
                path = output_dir / "sequence_length_overall_metrics.png"
                fig.savefig(path, dpi=220)
                plt.close(fig)
                figures.append(path)

        class_rows = table[table["scope"].astype(str).str.startswith("per_class") & (table["metric"] == "recall")].copy()
        if not class_rows.empty:
            class_rows = class_rows.sort_values("class")
            class_names = class_rows["class"].astype(str).tolist()
            fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 0.65), 6))
            x = list(range(len(class_rows)))
            ax.bar([v - width / 2 for v in x], class_rows["L1_mean"], width, label="L=1")
            ax.bar([v + width / 2 for v in x], class_rows[l8_mean_col], width, label=l8_mean_col.removesuffix("_mean").replace("L", "L="))
            ax.set_xticks(x, class_names, rotation=60, ha="right")
            ax.set_ylabel("Recall (mean across seeds)")
            ax.set_ylim(0, 1.05)
            ax.set_title("Per-class IDS recall by sequence length")
            ax.legend()
            fig.tight_layout()
            path = output_dir / "sequence_length_per_class_recall.png"
            fig.savefig(path, dpi=220)
            plt.close(fig)
            figures.append(path)

            diffs = class_rows["paired_difference_mean"].to_list()
            lows = class_rows["paired_difference_ci95_low"].to_list()
            highs = class_rows["paired_difference_ci95_high"].to_list()
            yerr_low = [max(0.0, d - lo) if pd.notna(lo) else 0.0 for d, lo in zip(diffs, lows)]
            yerr_high = [max(0.0, hi - d) if pd.notna(hi) else 0.0 for d, hi in zip(diffs, highs)]
            fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 0.65), 5.5))
            ax.axhline(0.0, linewidth=1)
            ax.errorbar(x, diffs, yerr=[yerr_low, yerr_high], fmt="o", capsize=3)
            ax.set_xticks(x, class_names, rotation=60, ha="right")
            temporal_name = l8_mean_col.removesuffix("_mean") if l8_mean_col else "L>1"
            ax.set_ylabel(f"Recall difference ({temporal_name} − L1), 95% paired CI")
            ax.set_title("Per-class recall change with temporal windows")
            fig.tight_layout()
            path = output_dir / "sequence_length_per_class_recall_difference.png"
            fig.savefig(path, dpi=220)
            plt.close(fig)
            figures.append(path)

    score_col = "aligned_test_macro_f1" if "aligned_test_macro_f1" in per_run.columns else "full_test_macro_f1"
    if not per_run.empty and score_col in per_run.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        for length, group in per_run.groupby("sequence_length"):
            group = group.sort_values("seed")
            ax.plot(group["seed"].astype(str), group[score_col], marker="o", label=f"L={length}")
        ax.set_xlabel("Training seed")
        ax.set_ylabel("Macro-F1" + (" on aligned endpoint rows" if score_col.startswith("aligned") else " on full test set"))
        ax.set_title("Seed-level macro-F1 variability")
        ax.legend()
        fig.tight_layout()
        path = output_dir / "sequence_length_macro_f1_by_seed.png"
        fig.savefig(path, dpi=220)
        plt.close(fig)
        figures.append(path)
    return figures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/experiments/sequence_length_comparison")
    args = parser.parse_args()
    files = make_plots(Path(args.output_dir))
    for path in files:
        print(path.resolve())
    if not files:
        print("No figures generated; run the sequence-length comparison first.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
