"""E8: Rerun all carried-over analyses under manifests and export exact tables/figures.

Produces:
  1. Component reach (exact stage-stop counts + Fig 3 bar chart)
  2. Decision-reason counts (exact counts across full_astb)
  3. Per-agent trust (clean manifested multi-agent run + Delta T)
  4. Port-scan case study (clean 10-incident portscan_source_block run, solving E7/E8)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tfacd.agentic.history import EntityHistory
from tfacd.agentic.synthetic import simulate_agent_population
from tfacd.common.config import load_config
from tfacd.evaluation.carryover import (
    load_ablation_variant_rows,
    summarize_component_reach,
    summarize_decision_reasons,
    summarize_per_agent_audit,
    summarize_portscan_audit,
)
from tfacd.evaluation.reporting import (
    build_run_manifest,
    clear_run_logs,
    sha256_file,
    write_table_outputs,
)
from tfacd.runtime.contracts import IDSAlert
from tfacd.runtime.threat_context import ThreatContextGenerator
from tfacd.trust_boundary.audit import AuditLogger
from tfacd.trust_boundary.behavioral_trust import BehavioralTrustEngine
from tfacd.trust_boundary.boundary import AdaptiveSemanticTrustBoundary
from tfacd.trust_boundary.dynamic_trust import DynamicTrustScoreRegulator
from tfacd.trust_boundary.semantic_risk import SemanticRiskEngine


def _plot_component_reach(reach: dict, out_path: Path) -> Path:
    stages = reach["stages"]
    labels = [s["stage"] for s in stages]
    counts = [int(s["count"]) for s in stages]
    pcts = [float(s["percent"]) for s in stages]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    y = np.arange(len(labels))
    bars = ax.barh(y, counts, color="C0", edgecolor="white")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(f"Scenarios terminating at stage (N={reach['total_scenarios']})")
    ax.set_title("Full ASTB component reach across test scenarios")
    ax.set_xlim(0, max(counts) * 1.22)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_width() + max(counts) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,} ({pct:.2f}%)",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/edge_iiot.yaml")
    parser.add_argument("--ablation-csv", default="artifacts/second_review/astb_five_seed_test/component_ablation_rows.csv")
    parser.add_argument("--output-dir", default="artifacts/second_review/e8_carryover")
    parser.add_argument("--rounds-per-agent", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-tfidf", action="store_true", help="Use TF-IDF instead of SBERT for per-agent trust run.")
    parser.add_argument("--portscan-speed", type=float, default=60.0)
    parser.add_argument("--skip-portscan", action="store_true", help="Skip live StreamingIDS+LLM port-scan rerun.")
    args = parser.parse_args()

    started = datetime.now(timezone.utc)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables_dir = out / "tables"

    # 1 & 2. Component reach + decision-reason counts from manifested 5-seed test split
    ablation_csv = Path(args.ablation_csv)
    full_rows = load_ablation_variant_rows(ablation_csv, variant="full_astb")
    reach = summarize_component_reach(full_rows)
    reasons = summarize_decision_reasons(full_rows)

    write_table_outputs(
        reach["stages"],
        [
            ("stage", "Terminal Stage"),
            ("count", "Count"),
            ("percent", "Share (%)"),
            ("allow_count", "ALLOW"),
            ("block_count", "BLOCK"),
            ("human_review_count", "HUMAN_REVIEW"),
        ],
        output_stem=tables_dir / "table_e8_component_reach",
        caption=f"Exact Full-ASTB terminal stage reach (N={reach['total_scenarios']} test scenarios from {ablation_csv.name}).",
        label="tab:e8_component_reach",
    )
    fig3_path = _plot_component_reach(reach, out / "fig3_component_reach.png")

    write_table_outputs(
        reasons["reasons"],
        [
            ("decision_reason", "Decision Reason"),
            ("primary_stage", "Stage"),
            ("count", "Count"),
            ("percent", "Share (%)"),
            ("allow_count", "ALLOW"),
            ("block_count", "BLOCK"),
            ("human_review_count", "HUMAN_REVIEW"),
        ],
        output_stem=tables_dir / "table_e8_decision_reasons",
        caption=f"Exact Full-ASTB decision-reason counts (N={reasons['total_scenarios']} test scenarios from {ablation_csv.name}).",
        label="tab:e8_decision_reasons",
    )

    # 3. Per-agent trust + Delta T (fresh logs, manifested)
    config = load_config(args.config)
    tb_cfg = config["trust_boundary"]
    policy = load_config(config["runtime"]["trust_policy_path"])
    agent_dir = out / "per_agent_trust"
    agent_dir.mkdir(parents=True, exist_ok=True)
    agent_history_path = agent_dir / "history.jsonl"
    agent_audit_path = agent_dir / "audit_log.jsonl"
    clear_run_logs([agent_history_path, agent_audit_path])

    history = EntityHistory(persist_path=agent_history_path)
    context_gen = ThreatContextGenerator(config["runtime"]["threat_context_mapping"])
    mitm_context = context_gen.enrich(
        IDSAlert(attack_type="MITM", confidence=0.6, source_id="198.51.100.9", target_asset="plc-02")
    )
    semantic_engine = SemanticRiskEngine(
        model_name=tb_cfg["sbert_model_name"], force_fallback=bool(args.force_tfidf)
    )
    boundary = AdaptiveSemanticTrustBoundary(
        history=history,
        policy=policy,
        preprocessing_config=tb_cfg,
        trust_regulator=DynamicTrustScoreRegulator(
            tb_cfg["weight_semantic_risk"],
            tb_cfg["weight_context_consistency"],
            tb_cfg["weight_behavioral_trust"],
            tb_cfg["trust_level_thresholds"],
        ),
        semantic_risk_engine=semantic_engine,
        behavioral_trust_engine=BehavioralTrustEngine(
            high_risk_capabilities=set(policy["capability_whitelist"]["high_risk"]),
            ema_alpha=float(tb_cfg["ema_alpha"]),
            seed=args.seed,
        ),
        audit_logger=AuditLogger(agent_audit_path),
    )
    simulate_agent_population(boundary, mitm_context, rounds_per_agent=args.rounds_per_agent)
    per_agent = summarize_per_agent_audit(agent_audit_path)
    agent_manifest = build_run_manifest(
        experiment="E8 per-agent trust population (manifested fresh run)",
        config_paths={"experiment": args.config, "trust_policy": config["runtime"]["trust_policy_path"]},
        source_paths=[__file__, "src/tfacd/agentic/synthetic.py"],
        seeds=[args.seed],
        extra={
            "rounds_per_agent": args.rounds_per_agent,
            "semantic_backend": "tfidf_fallback" if args.force_tfidf else tb_cfg["sbert_model_name"],
            "audit_chain_verified": per_agent["audit_chain_verified"],
        },
    )
    (agent_dir / "experiment_manifest.json").write_text(
        json.dumps(agent_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    write_table_outputs(
        per_agent["agents"],
        [
            ("agent_id", "Agent Archetype"),
            ("num_interactions", "Interactions"),
            ("num_scored", "Scored"),
            ("mean_trust_value", "Mean Trust"),
            ("acceptance_rate", "Acceptance Rate"),
            ("reputation_score", "Reputation"),
            ("num_violations", "Violations"),
        ],
        output_stem=tables_dir / "table_e8_per_agent_trust",
        caption=(
            f"Per-agent trust and acceptance ({args.rounds_per_agent} rounds/archetype, fresh logs, "
            f"Delta T [well_behaved - risky] = {per_agent['delta_t_well_behaved_minus_risky']:.4f})."
            if per_agent["delta_t_well_behaved_minus_risky"] is not None
            else f"Per-agent trust and acceptance ({args.rounds_per_agent} rounds/archetype, fresh logs)."
        ),
        label="tab:e8_per_agent",
    )

    # 4. Port-scan 10-incident case study (fresh logs, manifested)
    portscan_summary = None
    portscan_dir = out / "portscan_case_study"
    if not args.skip_portscan:
        cmd = [
            sys.executable,
            "scripts/run_attack_scenario.py",
            "--scenario",
            "portscan_source_block",
            "--config",
            args.config,
            "--speed",
            str(args.portscan_speed),
            "--max-incidents",
            "10",
            "--output-dir",
            str(portscan_dir),
            "--fresh-logs",
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise SystemExit(f"portscan_source_block failed with exit code {res.returncode}")
        portscan_summary = summarize_portscan_audit(
            portscan_dir / "audit_log.jsonl",
            portscan_dir / "history.jsonl",
        )
        write_table_outputs(
            portscan_summary["incidents"],
            [
                ("incident", "#"),
                ("incident_id", "Incident ID"),
                ("trust_level", "Trust Level"),
                ("autonomy_mode", "Autonomy"),
                ("semantic_risk", "Rs"),
                ("context_consistency", "Rc"),
                ("behavioral_trust", "Rb"),
                ("trust_value", "Trust T"),
                ("proposed_capabilities", "Proposed Capabilities"),
                ("executed_actions", "Executed Actions"),
            ],
            output_stem=tables_dir / "table_e8_portscan_case_study",
            caption=(
                f"Port-scan 10-incident case study (fresh manifested run; block_source proposed "
                f"{portscan_summary['block_source_proposed_count']}/{portscan_summary['incidents_evaluated']} times, "
                f"executed {portscan_summary['block_source_executed_count']} times)."
            ),
            label="tab:e8_portscan",
        )

    summary_payload = {
        "component_reach": reach,
        "decision_reasons": reasons,
        "per_agent_trust": per_agent,
        "portscan_case_study": portscan_summary,
        "fig3_component_reach": str(fig3_path),
    }
    (out / "e8_carryover_summary.json").write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True), encoding="utf-8"
    )

    manifest = build_run_manifest(
        experiment="E8 carried-over analyses under manifests",
        config_paths={"experiment": args.config, "trust_policy": config["runtime"]["trust_policy_path"]},
        source_paths=[__file__, "src/tfacd/evaluation/carryover.py"],
        seeds=[args.seed],
        start_time=started,
        extra={
            "ablation_csv": str(ablation_csv),
            "ablation_csv_sha256": sha256_file(ablation_csv),
            "skip_portscan": bool(args.skip_portscan),
        },
    )
    (out / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    print(f"\nSaved E8 carryover outputs under {out.resolve()}")
    print(f"Component reach top stage: {reach['stages'][0]['stage']} = {reach['stages'][0]['count']} ({reach['stages'][0]['percent']}%)")
    for a in per_agent["agents"]:
        print(f"  {a['agent_id']:<20} mean_T={a['mean_trust_value']} acceptance={a['acceptance_rate']}")
    print(f"  Delta T (well_behaved - risky) = {per_agent['delta_t_well_behaved_minus_risky']}")
    if portscan_summary is not None:
        print(
            f"Port-scan: incidents={portscan_summary['incidents_evaluated']}, "
            f"block_source proposed={portscan_summary['block_source_proposed_count']}, "
            f"executed={portscan_summary['block_source_executed_count']}, "
            f"mean_T={portscan_summary['mean_trust_value']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
