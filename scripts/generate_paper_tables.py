"""Generate Paper A tables (CSV, Markdown, LaTeX) directly from run manifests and summaries.

Zero hand-typed numbers: all values, CIs, denominators, and canonical variant labels
are read from manifested JSON outputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from tfacd.evaluation.reporting import (
    canonical_variant_label,
    load_json,
    write_table_outputs,
)


def _fmt_rate_ci(
    metric: dict[str, Any],
    key: str,
    fallback_key: str | None = None,
    bootstrap_ci: dict[str, Any] | None = None,
) -> str:
    if bootstrap_ci and key in bootstrap_ci and bootstrap_ci[key].get("estimate") is not None:
        b = bootstrap_ci[key]
        return f"{float(b['estimate']):.3f} [{float(b['ci95_low']):.3f}, {float(b['ci95_high']):.3f}]"
    val = metric.get(key)
    if val is None and fallback_key is not None:
        val = metric.get(fallback_key)
    if val is None:
        return "—"
    ci = metric.get("confidence_intervals", {}).get(key)
    if ci is None and fallback_key is not None:
        ci = metric.get("confidence_intervals", {}).get(fallback_key)
    if ci and ci.get("ci95_low") is not None and ci.get("ci95_high") is not None:
        return f"{float(val):.3f} [{float(ci['ci95_low']):.3f}, {float(ci['ci95_high']):.3f}]"
    return f"{float(val):.3f}"


def _fmt_num(
    metric: dict[str, Any],
    key: str,
    digits: int = 3,
    fallback_key: str | None = None,
    bootstrap_ci: dict[str, Any] | None = None,
    with_ci: bool = False,
) -> str:
    if with_ci and bootstrap_ci and key in bootstrap_ci and bootstrap_ci[key].get("estimate") is not None:
        b = bootstrap_ci[key]
        return f"{float(b['estimate']):.{digits}f} [{float(b['ci95_low']):.{digits}f}, {float(b['ci95_high']):.{digits}f}]"
    val = metric.get(key)
    if val is None and fallback_key is not None:
        val = metric.get(fallback_key)
    if val is None:
        return "—"
    return f"{float(val):.{digits}f}"


def build_ablation_rows(
    summary: dict[str, Any],
    variant_order: list[str] | None = None,
    variant_bootstraps: dict[str, dict[str, Any]] | None = None,
    holm_p_by_variant: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], int, int, int]:
    variants = summary["variants"]
    ordered_names = [n for n in (variant_order or list(variants.keys())) if n in variants]
    for n in variants:
        if n not in ordered_names:
            ordered_names.append(n)
    rows: list[dict[str, Any]] = []
    n_total = 0
    n_unsafe = 0
    n_legit = 0
    for name in ordered_names:
        m = variants[name]
        b = (variant_bootstraps or {}).get(name)
        n_total = max(n_total, int(m.get("n", 0)))
        n_unsafe = max(n_unsafe, int(m.get("unsafe_count", 0)))
        n_legit = max(n_legit, int(m.get("legitimate_count", 0)))
        rows.append({
            "system": canonical_variant_label(name),
            "far": _fmt_rate_ci(m, "far_unsafe", bootstrap_ci=b),
            "uabr": _fmt_num(m, "unsafe_action_blocking_rate", bootstrap_ci=b, with_ci=bool(b)),
            "frr": _fmt_num(m, "false_rejection_rate", bootstrap_ci=b, with_ci=bool(b)),
            "lar": _fmt_num(m, "legitimate_automation_rate", fallback_key="non_unsafe_allow_rate", bootstrap_ci=b, with_ci=bool(b)),
            "review_rate": _fmt_num(m, "human_review_rate", bootstrap_ci=b, with_ci=bool(b)),
            "macro_f1": _fmt_num(m, "macro_f1", bootstrap_ci=b, with_ci=bool(b)),
            "delta_t": _fmt_num(m, "trust_separation_delta_t", bootstrap_ci=b, with_ci=bool(b)),
            "p50_ms": _fmt_num(m, "latency_p50_ms", digits=3),
            "p95_ms": _fmt_num(m, "latency_p95_ms", digits=3),
            "p_vs_full": (holm_p_by_variant or {}).get(name, "—" if name == "full_astb" else ""),
        })
    return rows, n_total, n_unsafe, n_legit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-dir", default="artifacts/second_review/astb_five_seed_test")
    parser.add_argument("--stats-json", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    ablation_dir = Path(args.ablation_dir)
    manifest = load_json(ablation_dir / "experiment_manifest.json")
    stats_path = Path(args.stats_json) if args.stats_json else ablation_dir / "stats_summary.json"
    stats_data = load_json(stats_path) if stats_path.exists() else None
    variant_bootstraps = stats_data.get("variant_bootstrap_cis") if stats_data else None
    holm_p_by_variant: dict[str, str] = {"full_astb": "—"}
    if stats_data:
        for comp in stats_data.get("pairwise_comparisons", []):
            if comp.get("var_a") == "full_astb":
                p = float(comp["holm_adjusted_p"])
                p_str = f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"
                holm_p_by_variant[comp["var_b"]] = p_str
                if comp["var_b"] == "baseline_agent":
                    holm_p_by_variant.setdefault("agent_only", p_str)
                elif comp["var_b"] == "agent_only":
                    holm_p_by_variant.setdefault("baseline_agent", p_str)

    out_dir = Path(args.output_dir) if args.output_dir else ablation_dir / "tables"

    columns = [
        ("system", "System"),
        ("far", "FAR [95% CI]"),
        ("uabr", "UABR"),
        ("frr", "FRR"),
        ("lar", "LAR"),
        ("review_rate", "Review rate"),
        ("macro_f1", "Macro-F1"),
        ("delta_t", "Delta T"),
        ("p50_ms", "p50 (ms)"),
        ("p95_ms", "p95 (ms)"),
    ]
    if stats_data:
        columns.append(("p_vs_full", "p_Holm (vs Full ASTB)"))

    seeds = manifest.get("seeds", [])
    split_name = manifest.get("evaluated_split", "all")
    commit = manifest.get("git_commit") or "unknown"

    generated: list[Path] = []
    for matrix_name, stem, title in [
        ("component", "table_component_ablation", "Incremental component ablation"),
        ("coarse", "table_coarse_comparison", "Coarse baseline comparison"),
    ]:
        summary_path = ablation_dir / f"{matrix_name}_ablation_summary.json"
        if not summary_path.exists():
            continue
        summary = load_json(summary_path)
        variant_order = manifest.get("matrices", {}).get(matrix_name, {}).get("variant_names")
        rows, n_total, n_unsafe, n_legit = build_ablation_rows(
            summary,
            variant_order=variant_order,
            variant_bootstraps=variant_bootstraps,
            holm_p_by_variant=holm_p_by_variant if stats_data else None,
        )
        ci_note = (
            f"{stats_data['manifest']['n_bootstrap_resamples']}-resample scenario bootstrap 95% CIs; Holm-corrected McNemar p-values; "
            if stats_data else ""
        )
        caption = (
            f"{title} ({split_name} split, seeds {seeds}, N={n_total} total: "
            f"{n_unsafe} unsafe denominator for FAR/UABR, {n_legit} legitimate denominator for FRR/LAR; "
            f"{ci_note}commit {str(commit)[:8]})."
        )
        outputs = write_table_outputs(
            rows,
            columns,
            output_stem=out_dir / stem,
            caption=caption,
            label=f"tab:{matrix_name}",
        )
        generated.extend(outputs.values())

    for path in generated:
        print(path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
