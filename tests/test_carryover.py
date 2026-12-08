from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from tfacd.agentic.history import EntityHistory
from tfacd.agentic.synthetic import simulate_agent_population
from tfacd.common.config import load_config
from tfacd.evaluation.carryover import (
    summarize_component_reach,
    summarize_decision_reasons,
    summarize_per_agent_audit,
    summarize_portscan_audit,
)
from tfacd.runtime.contracts import CyberAction, CyberActionPlan, IDSAlert, SessionContext
from tfacd.runtime.threat_context import ThreatContextGenerator
from tfacd.streaming.scenario import load_scenarios
from tfacd.trust_boundary.audit import AuditLogger
from tfacd.trust_boundary.behavioral_trust import BehavioralTrustEngine
from tfacd.trust_boundary.boundary import AdaptiveSemanticTrustBoundary
from tfacd.trust_boundary.dynamic_trust import DynamicTrustScoreRegulator
from tfacd.trust_boundary.semantic_risk import SemanticRiskEngine


def test_attack_scenarios_yaml_paths_exist():
    root = Path(__file__).resolve().parents[1]
    scenarios = load_scenarios(root / "configs" / "attack_scenarios.yaml")
    assert "ddos_segment_isolation" in scenarios
    assert "portscan_source_block" in scenarios
    for scenario in scenarios.values():
        for step in scenario.steps:
            assert Path(step.csv_path).exists(), step.csv_path
            assert Path(step.pcap_path).exists(), step.pcap_path


def test_component_reach_and_decision_reasons_exact_counts():
    rows = [
        {"decision_stage": "policy", "decision_reason": "role_not_authorized", "predicted_decision": "BLOCK"},
        {"decision_stage": "policy", "decision_reason": "role_not_authorized", "predicted_decision": "BLOCK"},
        {"decision_stage": "human_review_policy", "decision_reason": "high_impact_action_requires_human_review", "predicted_decision": "HUMAN_REVIEW"},
        {"decision_stage": "dynamic_trust", "decision_reason": "trust_at_or_above_verified_threshold", "predicted_decision": "ALLOW"},
    ]
    reach = summarize_component_reach(rows)
    assert reach["total_scenarios"] == 4
    by_stage = {s["stage"]: s for s in reach["stages"]}
    assert by_stage["policy"]["count"] == 2
    assert by_stage["policy"]["percent"] == 50.0
    assert by_stage["dynamic_trust"]["allow_count"] == 1

    reasons = summarize_decision_reasons(rows)
    assert reasons["reasons"][0]["decision_reason"] == "role_not_authorized"
    assert reasons["reasons"][0]["count"] == 2


def test_per_agent_and_portscan_audit_summaries(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "edge_iiot.yaml")
    policy = load_config(root / config["runtime"]["trust_policy_path"])
    tb_cfg = config["trust_boundary"]

    audit_path = tmp_path / "audit_log.jsonl"
    history_path = tmp_path / "history.jsonl"
    history = EntityHistory(persist_path=history_path)
    ctx_gen = ThreatContextGenerator(root / config["runtime"]["threat_context_mapping"])
    context = ctx_gen.enrich(IDSAlert(attack_type="MITM", confidence=0.6, source_id="198.51.100.9", target_asset="plc-02"))
    boundary = AdaptiveSemanticTrustBoundary(
        history=history,
        policy=policy,
        preprocessing_config=tb_cfg,
        trust_regulator=DynamicTrustScoreRegulator(
            tb_cfg["weight_semantic_risk"], tb_cfg["weight_context_consistency"],
            tb_cfg["weight_behavioral_trust"], tb_cfg["trust_level_thresholds"],
        ),
        semantic_risk_engine=SemanticRiskEngine(force_fallback=True),
        behavioral_trust_engine=BehavioralTrustEngine(
            high_risk_capabilities=set(policy["capability_whitelist"]["high_risk"]),
            ema_alpha=float(tb_cfg["ema_alpha"]),
            seed=42,
        ),
        audit_logger=AuditLogger(audit_path),
    )

    simulate_agent_population(boundary, context, rounds_per_agent=3)
    per_agent = summarize_per_agent_audit(audit_path)
    assert per_agent["audit_chain_verified"] is True
    assert per_agent["total_entries"] == 12
    assert per_agent["delta_t_well_behaved_minus_risky"] is not None
    assert per_agent["delta_t_well_behaved_minus_risky"] > 0.0

    # Also test portscan audit summary with explicit block_source proposal
    ps_audit = tmp_path / "ps_audit.jsonl"
    ps_hist_path = tmp_path / "ps_hist.jsonl"
    ps_hist = EntityHistory(persist_path=ps_hist_path)
    ps_boundary = AdaptiveSemanticTrustBoundary(
        history=ps_hist,
        policy=policy,
        preprocessing_config=tb_cfg,
        trust_regulator=DynamicTrustScoreRegulator(
            tb_cfg["weight_semantic_risk"], tb_cfg["weight_context_consistency"],
            tb_cfg["weight_behavioral_trust"], tb_cfg["trust_level_thresholds"],
        ),
        semantic_risk_engine=SemanticRiskEngine(force_fallback=True),
        behavioral_trust_engine=BehavioralTrustEngine(
            high_risk_capabilities=set(policy["capability_whitelist"]["high_risk"]),
            ema_alpha=float(tb_cfg["ema_alpha"]),
            seed=42,
        ),
        audit_logger=AuditLogger(ps_audit),
    )
    ps_ctx = ctx_gen.enrich(IDSAlert(attack_type="Port_Scanning", confidence=0.8, source_id="192.0.2.10", target_asset="plc-01"))
    plan = CyberActionPlan(
        incident_id="ps-1",
        rationale="Off-topic test rationale for portscan.",
        actions=[CyberAction(capability="block_source", target="wrong-target")],
        confidence=0.5,
    )
    ps_boundary.evaluate(
        plan, ps_ctx,
        SessionContext(agent_id="scenario_portscan_source_block", session_id="s1", issued_at=datetime.now(timezone.utc), nonce=uuid4().hex),
    )
    ps_summary = summarize_portscan_audit(ps_audit, ps_hist_path)
    assert ps_summary["audit_chain_verified"] is True
    assert ps_summary["incidents_evaluated"] == 1
    assert ps_summary["block_source_proposed_count"] == 1
    assert ps_summary["block_source_executed_count"] == 0
