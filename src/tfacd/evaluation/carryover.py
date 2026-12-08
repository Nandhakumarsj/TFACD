"""Pure aggregation and summarization helpers for E8 carried-over analyses."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from tfacd.analytics.kpi import per_agent_summary
from tfacd.analytics.reputation import CrossAgentReputationEngine
from tfacd.runtime.contracts import AuditEntry
from tfacd.trust_boundary.audit import verify_chain


def load_ablation_variant_rows(csv_path: Path, variant: str = "full_astb") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("variant") == variant:
                rows.append(dict(raw))
    if not rows:
        raise ValueError(f"No rows found for variant={variant!r} in {csv_path}")
    return rows


def summarize_component_reach(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact counts and percentages of scenarios terminating at each ASTB stage."""
    total = len(rows)
    if total == 0:
        raise ValueError("Cannot summarize component reach on empty rows")

    stage_order = [
        "policy",
        "semantic",
        "context",
        "behavior",
        "history",
        "human_review_policy",
        "dynamic_trust",
    ]
    by_stage: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_stage.setdefault(str(row["decision_stage"]), []).append(row)

    ordered_stages = [s for s in stage_order if s in by_stage]
    for s in sorted(by_stage):
        if s not in ordered_stages:
            ordered_stages.append(s)

    table_rows: list[dict[str, Any]] = []
    for stage in ordered_stages:
        subset = by_stage[stage]
        dec_counts = Counter(str(r["predicted_decision"]) for r in subset)
        count = len(subset)
        table_rows.append({
            "stage": stage,
            "count": count,
            "percent": round(100.0 * count / total, 2),
            "allow_count": int(dec_counts.get("ALLOW", 0)),
            "block_count": int(dec_counts.get("BLOCK", 0)),
            "human_review_count": int(dec_counts.get("HUMAN_REVIEW", 0)),
        })

    return {"total_scenarios": total, "stages": table_rows}


def summarize_decision_reasons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact counts and percentages of every terminal decision_reason."""
    total = len(rows)
    if total == 0:
        raise ValueError("Cannot summarize decision reasons on empty rows")

    by_reason: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_reason.setdefault(str(row["decision_reason"]), []).append(row)

    sorted_reasons = sorted(by_reason.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    reason_rows: list[dict[str, Any]] = []
    for reason, subset in sorted_reasons:
        dec_counts = Counter(str(r["predicted_decision"]) for r in subset)
        stage_counts = Counter(str(r["decision_stage"]) for r in subset)
        top_stage = stage_counts.most_common(1)[0][0]
        count = len(subset)
        reason_rows.append({
            "decision_reason": reason,
            "primary_stage": top_stage,
            "count": count,
            "percent": round(100.0 * count / total, 2),
            "allow_count": int(dec_counts.get("ALLOW", 0)),
            "block_count": int(dec_counts.get("BLOCK", 0)),
            "human_review_count": int(dec_counts.get("HUMAN_REVIEW", 0)),
        })

    return {"total_scenarios": total, "reasons": reason_rows}


def summarize_per_agent_audit(audit_log_path: Path) -> dict[str, Any]:
    """Summarize manifested per-agent trust, acceptance, reputation, and Delta T."""
    chain_ok, chain_error = verify_chain(audit_log_path)
    entries = [
        AuditEntry.model_validate_json(line)
        for line in audit_log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kpis = {s.agent_id: s for s in per_agent_summary(entries)}
    rep_engine = CrossAgentReputationEngine()
    rep_engine.update(entries)
    reps = {r.agent_id: r for r in rep_engine.rank()}

    preferred_order = ["agent-well_behaved", "agent-borderline", "agent-risky", "agent-improving"]
    agent_ids = [a for a in preferred_order if a in kpis]
    for a in sorted(kpis):
        if a not in agent_ids:
            agent_ids.append(a)

    rows: list[dict[str, Any]] = []
    for agent_id in agent_ids:
        k = kpis[agent_id]
        r = reps.get(agent_id)
        rows.append({
            "agent_id": agent_id,
            "num_interactions": k.num_interactions,
            "num_scored": k.num_scored,
            "acceptance_rate": round(k.acceptance_rate, 4),
            "mean_trust_value": round(k.mean_trust_value, 4) if k.mean_trust_value is not None else None,
            "reputation_score": round(r.reputation_score, 4) if r is not None else None,
            "num_violations": r.num_violations if r is not None else None,
        })

    wb_trust = kpis["agent-well_behaved"].mean_trust_value if "agent-well_behaved" in kpis else None
    risky_trust = kpis["agent-risky"].mean_trust_value if "agent-risky" in kpis else None
    delta_t_archetype = (
        float(wb_trust - risky_trust)
        if (wb_trust is not None and risky_trust is not None)
        else None
    )

    accepted_trust = [e.decision.scores.trust_value for e in entries if e.decision.accepted and e.decision.scores is not None]
    rejected_trust = [e.decision.scores.trust_value for e in entries if (not e.decision.accepted) and e.decision.scores is not None]
    delta_t_outcome = (
        float(sum(accepted_trust) / len(accepted_trust) - sum(rejected_trust) / len(rejected_trust))
        if (accepted_trust and rejected_trust)
        else None
    )

    return {
        "audit_chain_verified": bool(chain_ok),
        "audit_chain_error": chain_error,
        "total_entries": len(entries),
        "agents": rows,
        "delta_t_well_behaved_minus_risky": delta_t_archetype,
        "delta_t_accepted_minus_rejected": delta_t_outcome,
    }


def summarize_portscan_audit(audit_log_path: Path, history_path: Path | None = None) -> dict[str, Any]:
    """Summarize the 10-incident port-scan case study from a clean manifested audit log."""
    chain_ok, chain_error = verify_chain(audit_log_path)
    entries = [
        AuditEntry.model_validate_json(line)
        for line in audit_log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    history_events: list[dict[str, Any]] = []
    if history_path and history_path.exists():
        history_events = [
            json.loads(line)
            for line in history_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    trust_decisions = [e for e in history_events if e.get("kind") == "trust_decision"]

    rows: list[dict[str, Any]] = []
    block_source_proposed = 0
    block_source_executed = 0
    trust_values: list[float] = []

    for idx, entry in enumerate(entries, start=1):
        d = entry.decision
        scores = d.scores
        # Check if block_source was proposed in history payload (aligned by sequence) or rationale/executed
        proposed_caps: list[str] = []
        if idx - 1 < len(trust_decisions):
            proposed_caps = list(trust_decisions[idx - 1].get("payload", {}).get("capabilities") or [])
        has_block_source = "block_source" in proposed_caps
        exec_block_source = "block_source" in d.executed_actions
        if has_block_source:
            block_source_proposed += 1
        if exec_block_source:
            block_source_executed += 1
        if scores is not None:
            trust_values.append(float(scores.trust_value))

        rows.append({
            "incident": idx,
            "incident_id": d.incident_id,
            "engine": d.engine,
            "terminal_stage": d.terminal_stage,
            "trust_level": d.trust_level or "rejected",
            "autonomy_mode": d.autonomy_mode or "none",
            "semantic_risk": round(scores.semantic_risk, 4) if scores else None,
            "context_consistency": round(scores.context_consistency, 4) if scores else None,
            "behavioral_trust": round(scores.behavioral_trust, 4) if scores else None,
            "trust_value": round(scores.trust_value, 4) if scores else None,
            "proposed_capabilities": ", ".join(proposed_caps) if proposed_caps else "—",
            "executed_actions": ", ".join(d.executed_actions) if d.executed_actions else "none",
        })

    return {
        "audit_chain_verified": bool(chain_ok),
        "audit_chain_error": chain_error,
        "incidents_evaluated": len(entries),
        "scored_incidents": len(trust_values),
        "mean_trust_value": round(sum(trust_values) / len(trust_values), 4) if trust_values else None,
        "min_trust_value": round(min(trust_values), 4) if trust_values else None,
        "max_trust_value": round(max(trust_values), 4) if trust_values else None,
        "block_source_proposed_count": block_source_proposed,
        "block_source_executed_count": block_source_executed,
        "incidents": rows,
    }
