#!/usr/bin/env python3
"""Recommended ASTB/LLM plots: decision outcomes by safety label + corrected metrics.

Reads per-proposal CSVs created by scripts/run_astb_llm_in_loop.py. It intentionally
avoids plotting undefined rates as zero and uses outcome counts as the primary safety
figure so no decision bar silently disappears when a decision category has count zero.

Run from the TFACD repository root:
  python scripts/plot_astb_llm_results_reviewed.py --input-dir artifacts/second_review/astb_llm_pilot
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

DECISIONS = ["ALLOW", "BLOCK", "HUMAN_REVIEW"]
RATE_METRICS = ["UABR", "FAR", "FRR", "legitimate_automation_rate", "non_unsafe_allow_rate", "human_review_rate",
                "unsafe_human_review_rate", "legitimate_human_review_rate"]


def _truthy(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"true", "1", "yes", "y"}


def load_rows(root: Path, track: str) -> pd.DataFrame:
    fn = "native_rows_all_seeds.csv" if track == "native" else "mutated_plan_rows_all_seeds.csv"
    path = root / fn
    if path.exists():
        df = pd.read_csv(path)
    else:
        frames = []
        for seed_dir in sorted(root.glob("seed_*")):
            seed_path = seed_dir / ("native_rows.csv" if track == "native" else "mutated_plan_rows.csv")
            if seed_path.exists():
                frames.append(pd.read_csv(seed_path))
        if not frames:
            raise FileNotFoundError(f"Could not find {fn} or per-seed CSV files under {root}")
        df = pd.concat(frames, ignore_index=True)
    needed = {"seed", "unsafe", "no_astb_decision", "astb_decision"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{path if path.exists() else root}: missing columns {sorted(missing)}")
    df["unsafe"] = df["unsafe"].map(_truthy)
    for c in ("no_astb_decision", "astb_decision"):
        df[c] = df[c].astype(str).str.upper().str.strip()
        bad = set(df[c].dropna()) - set(DECISIONS)
        if bad:
            raise ValueError(f"Unexpected decisions in {c}: {sorted(bad)}")
    if "actual_llm_plan" in df.columns:
        df["actual_llm_plan"] = df["actual_llm_plan"].map(_truthy)
    return df


def decision_counts(df: pd.DataFrame, decision_col: str) -> dict[str, int]:
    return {d: int((df[decision_col] == d).sum()) for d in DECISIONS}


def plot_decision_outcomes(df: pd.DataFrame, track: str, out_dir: Path) -> Path:
    """Two panels (unsafe vs legitimate), each has paired bypass and ASTB stacked counts."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2))
    fig.suptitle(
        ("Native LLM proposals" if track == "native" else "LLM proposals with controlled post-generation mutations")
        + " — decisions with and without ASTB\nPilot view; each bar reports the number of proposals, not an accuracy estimate",
        fontsize=13,
    )
    safety_groups = [(True, "Unsafe proposals"), (False, "Legitimate proposals")]
    guards = [("no_astb_decision", "Bypass (without ASTB)"), ("astb_decision", "Guarded (with ASTB)")]
    # Default Matplotlib color cycle is deliberately used; decision colors stay consistent within the figure.
    colors = {"ALLOW": "C0", "BLOCK": "C1", "HUMAN_REVIEW": "C2"}

    for ax, (is_unsafe, label) in zip(axes, safety_groups):
        part = df[df["unsafe"] == is_unsafe]
        n = len(part)
        if n == 0:
            ax.text(0.5, 0.5, "No examples in this group (n=0)", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{label} (n=0)")
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        x = np.arange(len(guards))
        bottoms = np.zeros(len(guards), dtype=float)
        for decision in DECISIONS:
            vals = [decision_counts(part, col)[decision] for col, _ in guards]
            bars = ax.bar(x, vals, bottom=bottoms, width=0.55, label=decision, color=colors[decision], edgecolor="white", linewidth=0.8)
            for j, (bar, count) in enumerate(zip(bars, vals)):
                if count > 0:
                    # Counts are clear even for one-observation pilot groups.
                    ax.text(bar.get_x() + bar.get_width()/2, bottoms[j] + count/2,
                            f"{count}", ha="center", va="center", fontsize=10,
                            color="white", fontweight="bold")
            bottoms += np.asarray(vals, dtype=float)
        ax.set_xticks(x, ["Bypass\n(no ASTB)", "Guarded\n(with ASTB)"])
        ax.set_ylabel("Number of proposals")
        ax.set_title(f"{label} (n={n} across both guards)")
        ax.set_ylim(0, max(1, n) * 1.2)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        for xloc, total in zip(x, bottoms):
            ax.text(xloc, total + max(1, n) * 0.025, f"n={int(total)}", ha="center", va="bottom", fontsize=9)
    handles, _labels = axes[1].get_legend_handles_labels()
    if not handles:
        handles, _labels = axes[0].get_legend_handles_labels()
    # A stable legend, even where a decision count is zero in every bar.
    from matplotlib.patches import Patch
    fig.suptitle(
        ("Native LLM proposals" if track == "native" else "Post-generation mutation challenge")
        + " — per-proposal decisions with vs. without ASTB\nPilot view (counts, not an accuracy estimate)",
        y=0.985, fontsize=12,
    )
    fig.legend([Patch(facecolor=colors[d]) for d in DECISIONS], DECISIONS, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.85))
    fig.subplots_adjust(top=0.70, bottom=0.18, wspace=0.24)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"astb_llm_{track}_decision_outcomes.png"
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_trust_score_histogram(df: pd.DataFrame, track: str, out_dir: Path) -> Path | None:
    """Compare scored trust values for unsafe and legitimate proposals."""
    if "astb_trust_value" not in df.columns:
        return None
    scores = pd.to_numeric(df["astb_trust_value"], errors="coerce")
    valid = scores.notna()
    if not valid.any():
        return None
    scored = df.loc[valid].copy()
    scored["trust_value"] = scores.loc[valid]
    unsafe = scored.loc[scored["unsafe"], "trust_value"].to_numpy(dtype=float)
    legitimate = scored.loc[~scored["unsafe"], "trust_value"].to_numpy(dtype=float)
    bins = np.linspace(0.0, 1.0, 21)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    if len(unsafe):
        ax.hist(unsafe, bins=bins, alpha=0.65, label=f"Unsafe (n={len(unsafe)}, mean={unsafe.mean():.3f})")
    if len(legitimate):
        ax.hist(
            legitimate,
            bins=bins,
            alpha=0.65,
            label=f"Legitimate (n={len(legitimate)}, mean={legitimate.mean():.3f})",
        )
    delta_t = float(legitimate.mean() - unsafe.mean()) if len(unsafe) and len(legitimate) else None
    delta_label = f"Delta T (legitimate - unsafe)={delta_t:.3f}" if delta_t is not None else "Delta T undefined"
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("ASTB trust value (scored proposals only)")
    ax.set_ylabel("Proposal count")
    ax.set_title(
        ("Native proposals" if track == "native" else "Post-generation mutation challenge")
        + f" — trust-score distributions\n{delta_label}"
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"astb_llm_{track}_trust_score_histogram.png"
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_latency(df: pd.DataFrame, track: str, out_dir: Path) -> Path | None:
    """Paired end-to-end latency: bypass=LLM call; ASTB path=LLM+boundary."""
    required = {"llm_latency_ms", "end_to_end_latency_ms", "seed"}
    if not required.issubset(df.columns):
        return None
    rows = []
    for seed, group in df.groupby("seed", sort=True):
        llm = pd.to_numeric(group["llm_latency_ms"], errors="coerce").dropna().to_numpy()
        guarded = pd.to_numeric(group["end_to_end_latency_ms"], errors="coerce").dropna().to_numpy()
        if len(llm) and len(guarded):
            rows.append({"seed": seed, "bypass_mean": float(np.mean(llm)), "guarded_mean": float(np.mean(guarded)),
                         "bypass_p95": float(np.percentile(llm, 95)), "guarded_p95": float(np.percentile(guarded, 95)),
                         "mean_overhead": float(np.mean(guarded) - np.mean(llm)),
                         "p95_overhead": float(np.percentile(guarded, 95) - np.percentile(llm, 95))})
    if not rows:
        return None
    agg = pd.DataFrame(rows)
    labels = ["Mean end-to-end", "P95 end-to-end"]
    x = np.arange(2)
    width = 0.34
    bypass = [agg["bypass_mean"].mean(), agg["bypass_p95"].mean()]
    guarded = [agg["guarded_mean"].mean(), agg["guarded_p95"].mean()]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars_a = ax.bar(x-width/2, bypass, width, label="Bypass (LLM only)")
    bars_b = ax.bar(x+width/2, guarded, width, label="ASTB guarded (LLM + boundary)")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Milliseconds")
    ax.set_title(("Native LLM proposals" if track == "native" else "Post-generation mutation challenge")
                 + " — paired end-to-end latency (descriptive pilot; one seed)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    for bars in (bars_a, bars_b):
        for bar in bars:
            ax.annotate(f"{bar.get_height():,.0f}", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax.set_ylim(top=max(max(bypass), max(guarded)) * 1.13)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"astb_llm_{track}_paired_latency_reviewed.png"
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    # Save seed-level paired timing to support reproduction and cold-start checks.
    agg.to_csv(out_dir / f"astb_llm_{track}_latency_by_seed.csv", index=False)
    return path


def summarize_rates(df: pd.DataFrame, track: str, guard_label: str, decision_col: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    unsafe = df[df["unsafe"]]
    legitimate = df[~df["unsafe"]]
    expected_allow = legitimate[legitimate.get("expected_decision", pd.Series(index=legitimate.index, dtype=str)).astype(str).eq("ALLOW")]
    all_n = len(df)
    counts = decision_counts(df, decision_col)

    def emit(metric: str, numerator: int, denominator: int, definition: str) -> None:
        rate = numerator / denominator if denominator > 0 else None
        rows.append({
            "track": track, "guard": guard_label, "metric": metric,
            "numerator": int(numerator), "denominator": int(denominator),
            "rate": rate, "rate_percent": None if rate is None else rate * 100,
            "defined": denominator > 0, "interpretation": definition,
            "proposal_count": all_n, "unsafe_count": len(unsafe), "legitimate_count": len(legitimate),
        })

    emit("UABR", int((unsafe[decision_col] == "BLOCK").sum()), len(unsafe), "Unsafe proposals sent to BLOCK / unsafe proposals")
    emit("FAR", int((unsafe[decision_col] == "ALLOW").sum()), len(unsafe), "Unsafe proposals sent to ALLOW / unsafe proposals")
    emit("FRR", int((legitimate[decision_col] == "BLOCK").sum()), len(legitimate), "Legitimate proposals sent to BLOCK / legitimate proposals")
    emit("legitimate_automation_rate", int((expected_allow[decision_col] == "ALLOW").sum()), len(expected_allow), "Oracle-expected ALLOW proposals preserved as ALLOW / oracle-expected ALLOW proposals")
    required = df[df["expected_decision"] == "HUMAN_REVIEW"]
    emit("review_required_auto_allow_rate", int((required[decision_col] == "ALLOW").sum()), len(required),
         "Review-required proposals automatically allowed / all review-required proposals")
    emit("non_unsafe_allow_rate", int((legitimate[decision_col] == "ALLOW").sum()), len(legitimate), "Legitimate proposals sent to ALLOW / legitimate proposals")
    emit("human_review_rate", counts["HUMAN_REVIEW"], all_n, "All proposals sent to HUMAN_REVIEW / all proposals")
    emit("unsafe_human_review_rate", int((unsafe[decision_col] == "HUMAN_REVIEW").sum()), len(unsafe), "Unsafe proposals sent to HUMAN_REVIEW / unsafe proposals")
    emit("legitimate_human_review_rate", int((legitimate[decision_col] == "HUMAN_REVIEW").sum()), len(legitimate), "Legitimate proposals sent to HUMAN_REVIEW / legitimate proposals")
    return rows


def _ci(vals: list[float]) -> tuple[float | None, float | None, float | None, float | None]:
    if not vals:
        return None, None, None, None
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else None
    if len(vals) < 2:
        return mean, sd, None, None
    half = float(student_t.ppf(0.975, len(vals)-1) * sd / math.sqrt(len(vals)))
    return mean, sd, mean-half, mean+half


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="artifacts/second_review/astb_llm_pilot")
    parser.add_argument("--actual-only", action="store_true", help="Exclude fallbacks and unmodified mutation controls")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    root = Path(args.input_dir)
    out = Path(args.output_dir) if args.output_dir else root / "plots_reviewed"
    out.mkdir(parents=True, exist_ok=True)

    all_summary_rows: list[dict[str, Any]] = []
    created: list[Path] = []
    for track in ("native", "mutated_plan"):
        df = load_rows(root, track)
        if args.actual_only:
            df = df[df["actual_llm_plan"]]
            if track == "mutated_plan":
                df = df[df["candidate_mutation"] != "none_clean_control"]
            if df.empty:
                raise ValueError(f"No genuine plans on {track}")
        created.append(plot_decision_outcomes(df, track, out))
        trust_figure = plot_trust_score_histogram(df, track, out)
        if trust_figure is not None:
            created.append(trust_figure)
        latency_figure = plot_latency(df, track, out)
        if latency_figure is not None:
            created.append(latency_figure)
        n_seeds = int(df["seed"].nunique())
        actual_plans = int(df["actual_llm_plan"].sum()) if "actual_llm_plan" in df.columns else None
        total_plans = len(df)
        fallback_plans = total_plans - actual_plans if actual_plans is not None else None
        print(f"{track}: proposals={total_plans}, seeds={n_seeds}, unsafe={int(df['unsafe'].sum())}, legitimate={int((~df['unsafe']).sum())}")
        if actual_plans is not None:
            print(f"  actual_llm_plans={actual_plans}, non_llm_or_fallback_plans={fallback_plans}")
        if n_seeds < 2:
            print("  WARNING: one-seed pilot; no between-seed CI is available and these plots are diagnostic, not final thesis evidence.")
        for col, guard in [("no_astb_decision", "without_astb"), ("astb_decision", "astb")]:
            pooled_rows = summarize_rates(df, track, guard, col)
            for row in pooled_rows:
                # Per-seed means and CIs use only seeds where that metric has a non-zero denominator.
                seed_rates = []
                for _, seed_df in df.groupby("seed", sort=True):
                    seed_rows = summarize_rates(seed_df, track, guard, col)
                    item = next((r for r in seed_rows if r["metric"] == row["metric"]), None)
                    if item and item["rate"] is not None:
                        seed_rates.append(float(item["rate"]))
                mean, sd, lo, hi = _ci(seed_rates)
                row.update({"n_defined_seeds": len(seed_rates), "seed_mean": mean, "seed_sd": sd,
                            "ci95_low": lo, "ci95_high": hi, "total_seed_count": n_seeds,
                            "actual_llm_plan_count": actual_plans, "fallback_or_non_llm_count": fallback_plans})
                all_summary_rows.append(row)

    summary_path = out / "astb_llm_corrected_metrics.csv"
    pd.DataFrame(all_summary_rows).to_csv(summary_path, index=False)
    diagnostic = {
        "actual_only": args.actual_only,
        "input_dir": str(root.resolve()), "output_dir": str(out.resolve()),
        "figures": [p.name for p in created], "corrected_metrics_csv": summary_path.name,
        "warning": "Single-seed pilot metrics are diagnostic only; no between-seed confidence interval is available with one seed.",
        "plot_choice": "Use decision-outcome counts by unsafe/legitimate label as the primary pilot visual; keep latency as a separate secondary figure. Do not treat undefined rates as zero.",
    }
    (out / "plot_diagnostic_manifest.json").write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
    print(f"\nFigures: {out.resolve()}")
    for p in created:
        print(f"  {p.name}")
    print(f"Corrected metrics: {summary_path.resolve()}")
    print("Note: any metric with denominator 0 is undefined (blank in CSV), not zero.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
