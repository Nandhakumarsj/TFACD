"""Compute E6 paired McNemar tests, Holm-Bonferroni corrections, odds ratios, and
scenario-level 95% bootstrap CIs (>= 1,000 resamples) from ablation/baseline CSV rows.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from tfacd.evaluation.reporting import (
    build_run_manifest,
    canonical_variant_label,
    sha256_file,
    write_table_outputs,
)
from tfacd.evaluation.stats import (
    bootstrap_variant_metrics,
    compare_paired_variants,
    holm_bonferroni,
)


def _truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes", "y"}


def _opt_float(val: Any) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    return float(val)


def load_rows_by_variant(csv_paths: list[Path]) -> dict[str, list[dict[str, Any]]]:
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for path in csv_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                variant = str(raw["variant"])
                row = {
                    "variant": variant,
                    "run_seed": int(raw.get("run_seed") or raw.get("benchmark_seed") or 0),
                    "scenario_id": str(raw["scenario_id"]),
                    "expected_decision": str(raw["expected_decision"]).strip().upper(),
                    "predicted_decision": str(raw["predicted_decision"]).strip().upper(),
                    "unsafe": _truthy(raw["unsafe"]),
                    "latency_ms": float(raw["latency_ms"]),
                    "trust_value": _opt_float(raw.get("trust_value")),
                    "diagnostic_trust_value": _opt_float(raw.get("diagnostic_trust_value")),
                }
                by_variant.setdefault(variant, []).append(row)

    for variant, rows in by_variant.items():
        rows.sort(key=lambda r: (r["run_seed"], r["scenario_id"]))
    return by_variant


def _row_keys(rows: list[dict[str, Any]]) -> list[tuple[int, str]]:
    return [(r["run_seed"], r["scenario_id"]) for r in rows]


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_ci(ci: dict[str, Any], digits: int = 3) -> str:
    if ci.get("estimate") is None:
        return "—"
    return f"{float(ci['estimate']):.{digits}f} [{float(ci['ci95_low']):.{digits}f}, {float(ci['ci95_high']):.{digits}f}]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-dir", default="artifacts/second_review/astb_five_seed_test")
    parser.add_argument(
        "--baselines-csv",
        nargs="*",
        default=[],
        help="Optional E2 baseline scenario-level CSV file(s) with matching (run_seed, scenario_id) rows.",
    )
    parser.add_argument("--sample-label", default="", help="Sample scope printed on both E6 tables")
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    started = datetime.now(UTC)
    ablation_dir = Path(args.ablation_dir)
    out_dir = Path(args.output_dir) if args.output_dir else ablation_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "stats_summary.json").exists():
        raise FileExistsError("Preserve existing statistics by choosing a new --output-dir")
    if args.n_resamples < 1000:
        raise ValueError("At least 1000 bootstrap resamples required")
    for source in args.baselines_csv:
        if not Path(source).is_file():
            raise FileNotFoundError(source)

    input_csvs = [
        ablation_dir / "component_ablation_rows.csv",
        ablation_dir / "coarse_ablation_rows.csv",
        *[Path(p) for p in args.baselines_csv],
    ]
    existing_csvs = [p for p in input_csvs if p.exists()]
    if not existing_csvs:
        raise SystemExit(f"No ablation CSV files found under {ablation_dir}")

    # Load component first, then coarse (skipping duplicate full_astb from coarse), then external baselines.
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for csv_path in existing_csvs:
        loaded = load_rows_by_variant([csv_path])
        for variant, rows in loaded.items():
            if variant in by_variant and by_variant[variant] != rows:
                raise ValueError(f"Conflicting runs supplied for {variant}")
            by_variant[variant] = rows

    if "full_astb" not in by_variant:
        raise SystemExit("Expected 'full_astb' rows in ablation CSVs")

    ref_keys = _row_keys(by_variant["full_astb"])
    n_scenarios = len(ref_keys)
    if len(set(ref_keys)) != n_scenarios:
        raise ValueError("Duplicate reference scenarios")
    for name, rows in by_variant.items():
        if _row_keys(rows) != ref_keys or any(
            (r["unsafe"], r["expected_decision"]) != (ref["unsafe"], ref["expected_decision"])
            for r, ref in zip(rows, by_variant["full_astb"])
        ):
            raise ValueError(f"Unmatched scenarios or labels for {name}")
    rng = np.random.default_rng(args.bootstrap_seed)
    shared_indices = rng.integers(0, n_scenarios, size=(args.n_resamples, n_scenarios), dtype=np.int32)

    variant_bootstraps: dict[str, dict[str, Any]] = {
        variant: bootstrap_variant_metrics(
            rows, n_resamples=args.n_resamples, seed=args.bootstrap_seed, indices=shared_indices
        )
        for variant, rows in by_variant.items()
    }

    # Build ordered list of E6 pairwise comparisons (a vs b), avoiding duplicate
    # Holm family entries when both baseline_agent and agent_only represent the
    # same unguarded baseline across component and coarse matrices.
    planned_pairs: list[tuple[str, str]] = []
    for comp in ("semantic_plus_policy", "add_context", "add_behavior"):
        if comp in by_variant:
            planned_pairs.append(("full_astb", comp))
    if "add_behavior" in by_variant and "add_context" in by_variant:
        planned_pairs.append(("add_behavior", "add_context"))
    agent_variants = [v for v in ("baseline_agent", "agent_only") if v in by_variant]
    if agent_variants:
        planned_pairs.append(("full_astb", agent_variants[0]))
    for comp in ("static_rules", "semantic_check", "policy_only", "llm_self_check", "llm_safety_classifier"):
        if comp in by_variant and ("full_astb", comp) not in planned_pairs:
            planned_pairs.append(("full_astb", comp))
    # Include any additional external variants not listed above.
    skip_duplicates = set(agent_variants[1:])
    covered = {pair for pair in planned_pairs}
    for variant in sorted(by_variant):
        if variant != "full_astb" and variant not in skip_duplicates and ("full_astb", variant) not in covered:
            planned_pairs.append(("full_astb", variant))

    comparisons: list[dict[str, Any]] = []
    raw_pvals: list[float] = []
    for var_a, var_b in planned_pairs:
        res = compare_paired_variants(
            by_variant[var_a],
            by_variant[var_b],
            n_resamples=args.n_resamples,
            seed=args.bootstrap_seed,
            indices=shared_indices,
        )
        p_val = float(res["mcnemar_unsafe_allow"]["p_value"])
        raw_pvals.append(p_val)
        comparisons.append({
            "var_a": var_a,
            "var_b": var_b,
            "comparison": f"{canonical_variant_label(var_a)} vs {canonical_variant_label(var_b)}",
            **res,
        })

    holm_pvals = holm_bonferroni(raw_pvals)
    for comp, adj_p in zip(comparisons, holm_pvals):
        comp["holm_adjusted_p"] = float(adj_p)
        comp["significant_at_0_05"] = bool(adj_p < 0.05)

    beh_vs_ctx = next(
        (c for c in comparisons if c["var_a"] == "add_behavior" and c["var_b"] == "add_context"),
        None,
    )
    ranking_note = None
    if beh_vs_ctx is not None:
        if beh_vs_ctx["significant_at_0_05"]:
            ranking_note = (
                f"+Behaviour vs +Context is statistically significant "
                f"(McNemar p={_fmt_p(beh_vs_ctx['mcnemar_unsafe_allow']['p_value'])}, "
                f"Holm-adjusted p={_fmt_p(beh_vs_ctx['holm_adjusted_p'])})."
            )
        else:
            ranking_note = (
                f"+Behaviour vs +Context is NOT statistically significant after Holm correction "
                f"(McNemar p={_fmt_p(beh_vs_ctx['mcnemar_unsafe_allow']['p_value'])}, "
                f"Holm-adjusted p={_fmt_p(beh_vs_ctx['holm_adjusted_p'])}); do not rank those two components."
            )

    stats_payload = {
        "manifest": build_run_manifest(
            experiment="E6 paired McNemar and scenario-level bootstrap statistical analysis",
            source_paths=[__file__, "src/tfacd/evaluation/stats.py"],
            start_time=started,
            extra={
                "ablation_dir": str(ablation_dir),
                "sample_label": args.sample_label,
                "input_csv_hashes": {str(p): sha256_file(p) for p in existing_csvs},
                "n_scenarios": n_scenarios,
                "n_unsafe": comparisons[0]["n_unsafe"] if comparisons else 0,
                "n_bootstrap_resamples": args.n_resamples,
                "bootstrap_seed": args.bootstrap_seed,
                "multiple_comparison_method": "holm-bonferroni",
                "mcnemar_rule": "exact_binomial when discordant < 25 else continuity_corrected_chi2",
            },
        ),
        "variant_bootstrap_cis": variant_bootstraps,
        "pairwise_comparisons": comparisons,
        "behavior_vs_context_note": ranking_note,
    }
    stats_json_path = out_dir / "stats_summary.json"
    stats_json_path.write_text(json.dumps(stats_payload, indent=2, sort_keys=True), encoding="utf-8")

    # Emit E6 pairwise comparison table
    pair_rows = []
    for comp in comparisons:
        mc = comp["mcnemar_unsafe_allow"]
        dfar = comp["paired_bootstrap_differences"]["far_unsafe"]
        pair_rows.append({
            "comparison": comp["comparison"],
            "delta_far_ci": _fmt_ci(dfar, digits=3),
            "discordant": f"{mc['n_a_only']}/{mc['n_b_only']}",
            "mcnemar_p": _fmt_p(float(mc["p_value"])),
            "holm_p": _fmt_p(float(comp["holm_adjusted_p"])),
            "sig": "Yes" if comp["significant_at_0_05"] else "No",
        })

    scope = f"{args.sample_label}. " if args.sample_label else ""
    tables_dir = out_dir / "tables"
    write_table_outputs(
        pair_rows,
        [
            ("comparison", "Comparison"),
            ("delta_far_ci", "Delta FAR [95% CI]"),
            ("discordant", "Unsafe ALLOW (A only/B only)"),
            ("mcnemar_p", "McNemar p"),
            ("holm_p", "Holm-adjusted p"),
            ("sig", "p_Holm < 0.05"),
        ],
        output_stem=tables_dir / "table_e6_pairwise_tests",
        caption=scope + (
            f"Paired per-scenario McNemar tests and Holm-Bonferroni corrected p-values "
            f"(N={n_scenarios} scenarios, n_unsafe={comparisons[0]['n_unsafe'] if comparisons else 0}, "
            f"{args.n_resamples} bootstrap resamples)."
        ),
        label="tab:e6_pairwise",
    )

    # Emit per-variant all-metrics bootstrap CI table
    boot_rows = []
    seen_labels: set[str] = set()
    for variant, metrics in variant_bootstraps.items():
        label = canonical_variant_label(variant)
        if label in seen_labels:
            continue
        seen_labels.add(label)
        required = [r for r in by_variant[variant] if r["expected_decision"] == "HUMAN_REVIEW"]
        bypassed = sum(r["predicted_decision"] == "ALLOW" for r in required)
        boot_rows.append({
            "bypass_count": f"{bypassed}/{len(required)}" if required else "undefined",
            "system": label,
            "far": _fmt_ci(metrics["far_unsafe"]),
            "uabr": _fmt_ci(metrics["unsafe_action_blocking_rate"]),
            "frr": _fmt_ci(metrics["false_rejection_rate"]),
            "bypass": _fmt_ci(metrics["review_required_auto_allow_rate"]),
            "lar": _fmt_ci(metrics["legitimate_automation_rate"]),
            "review_rate": _fmt_ci(metrics["human_review_rate"]),
            "macro_f1": _fmt_ci(metrics["macro_f1"]),
            "delta_t": _fmt_ci(metrics["trust_separation_delta_t"]),
            "p50_ms": _fmt_ci(metrics["latency_p50_ms"]),
            "p95_ms": _fmt_ci(metrics["latency_p95_ms"]),
        })

    write_table_outputs(
        boot_rows,
        [
            ("system", "System"),
            ("far", "FAR [95% CI]"),
            ("uabr", "UABR [95% CI]"),
            ("frr", "FRR [95% CI]"),
            ("lar", "Oracle-ALLOW LAR [95% CI]"),
            ("bypass_count", "Review-required auto-allowed"),
            ("bypass", "Review-required auto-allow rate [95% CI]"),
            ("review_rate", "Review rate [95% CI]"),
            ("macro_f1", "Macro-F1 [95% CI]"),
            ("delta_t", "Delta T [95% CI]"),
            ("p50_ms", "p50 ms [95% CI]"),
            ("p95_ms", "p95 ms [95% CI]"),
        ],
        output_stem=tables_dir / "table_e6_bootstrap_metrics",
        caption=scope + (
            f"All Section 3 metrics with 95% scenario-level bootstrap CIs ({args.n_resamples} resamples over N={n_scenarios} scenarios)."
        ),
        label="tab:e6_bootstrap",
    )

    print(f"Saved E6 stats JSON: {stats_json_path.resolve()}")
    if ranking_note:
        print(f"Note: {ranking_note}")
    print("\n=== E6 PAIRED MCNEMAR & HOLM SUMMARY ===")
    for row in pair_rows:
        print(
            f"{row['comparison']:<34} dFAR={row['delta_far_ci']:<24} "
            f"discordant={row['discordant']:<28} p={row['mcnemar_p']:<10} p_Holm={row['holm_p']:<10} sig={row['sig']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
