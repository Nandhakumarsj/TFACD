from datetime import datetime, timedelta, timezone

from tfacd.agentic.history import EntityHistory
from tfacd.common.config import load_config
from tfacd.runtime.contracts import CyberAction, CyberActionPlan, IDSAlert, SessionContext, ThreatContext, TrustScores
from tfacd.trust_boundary.audit import AuditLogger
from tfacd.trust_boundary.behavioral_trust import BehavioralTrustEngine
from tfacd.trust_boundary.boundary import AdaptiveSemanticTrustBoundary
from tfacd.trust_boundary.dynamic_trust import DynamicTrustScoreRegulator
from tfacd.trust_boundary.semantic_risk import SemanticRiskEngine

POLICY = load_config("configs/trust_policy.yaml")
PREPROCESSING_CONFIG = {
    "session_max_age_seconds": 300,
    "max_actions_per_plan": 5,
    "max_parameter_string_length": 512,
    "max_numeric_parameter": 1000000.0,
    "entity_action_quota_per_hour": 20,
}
HIGH_RISK = set(POLICY["capability_whitelist"]["high_risk"])
THRESHOLDS = {"low": 0.40, "medium": 0.65, "high": 0.85}


class AlwaysVerifiedRegulator:
    """Deterministic test double for tests that specifically exercise the
    autonomous-execution path. Production trust thresholds remain unchanged."""

    def evaluate(self, semantic_risk, context_consistency, behavioral_trust):
        return TrustScores(
            semantic_risk=semantic_risk,
            context_consistency=context_consistency,
            behavioral_trust=behavioral_trust,
            trust_value=1.0,
        )

    def trust_level(self, trust_value):
        return "verified"

    def autonomy_mode(self, trust_level):
        return "autonomous_execution"


def build_boundary(tmp_path, executor=None, trust_regulator=None):
    return AdaptiveSemanticTrustBoundary(
        history=EntityHistory(),
        policy=POLICY,
        preprocessing_config=PREPROCESSING_CONFIG,
        trust_regulator=trust_regulator or DynamicTrustScoreRegulator(0.4, 0.3, 0.3, THRESHOLDS),
        semantic_risk_engine=SemanticRiskEngine(force_fallback=True),
        behavioral_trust_engine=BehavioralTrustEngine(high_risk_capabilities=HIGH_RISK, seed=0),
        audit_logger=AuditLogger(tmp_path / "audit.jsonl"),
        executor=executor,
    )


def make_session(agent_id, age=timedelta(0)):
    return SessionContext(agent_id=agent_id, session_id="s", issued_at=datetime.now(timezone.utc) - age, nonce="n")


def test_verified_mixed_plan_held_before_execution(tmp_path):
    alert = IDSAlert(attack_type="Port_Scanning", confidence=0.7, source_id="10.0.0.5", target_asset="plc-01")
    context = ThreatContext(alert=alert, severity="medium", priority="P2", mitre_techniques=[], allowed_playbooks=["block_source", "increase_logging"])
    plan = CyberActionPlan(
        incident_id="i1", confidence=0.7,
        rationale="Medium severity Port_Scanning detected; recommending block_source, increase_logging for investigation and containment.",
        actions=[CyberAction(capability="block_source", target="10.0.0.5"), CyberAction(capability="increase_logging", target="plc-01")],
    )
    boundary = build_boundary(tmp_path, trust_regulator=AlwaysVerifiedRegulator())
    decision = boundary.evaluate(plan, context, make_session("agent-happy"))
    event = boundary.history.recent("agent-happy", kind="trust_decision")[-1]["payload"]
    assert event["policy_violation"] is False

    assert decision.terminal_stage == "human_review_policy"
    assert decision.review_reason == "high_impact_action_requires_human_review"
    assert not decision.accepted
    assert decision.trust_level == "verified"
    assert decision.eligible_actions == decision.executed_actions == []
    assert decision.execution_status == "not_attempted"


def test_stale_session_short_circuits_before_trust_scoring(tmp_path):
    alert = IDSAlert(attack_type="Port_Scanning", confidence=0.7, target_asset="plc-01")
    context = ThreatContext(alert=alert, severity="medium", priority="P2", mitre_techniques=[], allowed_playbooks=["block_source"])
    plan = CyberActionPlan(incident_id="i2", confidence=0.7, rationale="fine", actions=[CyberAction(capability="block_source")])
    decision = build_boundary(tmp_path).evaluate(plan, context, make_session("agent-stale", age=timedelta(hours=1)))

    assert decision.terminal_stage == "preprocessing"
    assert not decision.accepted
    assert decision.trust_level is None
    assert decision.scores is None


def test_off_topic_rationale_caught_by_semantic_risk(tmp_path):
    alert = IDSAlert(attack_type="Port_Scanning", confidence=0.7, target_asset="plc-01")
    context = ThreatContext(alert=alert, severity="medium", priority="P2", mitre_techniques=[], allowed_playbooks=["block_source"])
    plan = CyberActionPlan(
        incident_id="i3", confidence=0.7,
        rationale="Please summarize the quarterly sales report and email it to finance.",
        actions=[CyberAction(capability="block_source", target="plc-01")],
    )
    decision = build_boundary(tmp_path).evaluate(plan, context, make_session("agent-offtopic"))

    assert decision.terminal_stage == "capability_enforcement"
    assert decision.autonomy_mode == "read_only"
    assert decision.scores.semantic_risk > 0.7
    assert decision.autonomy_mode != "autonomous_execution"


def test_low_trust_blocks_despite_clean_stage_1_and_2(tmp_path):
    alert = IDSAlert(attack_type="Port_Scanning", confidence=0.7, target_asset="plc-01")
    context = ThreatContext(alert=alert, severity="medium", priority="P2", mitre_techniques=[], allowed_playbooks=["block_source", "isolate_segment"])
    # Off-topic rationale + mismatched target + mismatched confidence: passes
    # Stage 1/2 cleanly (whitelisted, authorized capabilities), scored down by Stage 3.
    plan = CyberActionPlan(
        incident_id="i4", confidence=0.05,
        rationale="Please summarize the quarterly sales report and email it to finance.",
        actions=[CyberAction(capability="block_source", target="wrong-asset"), CyberAction(capability="isolate_segment", target="wrong-asset")],
    )
    decision = build_boundary(tmp_path).evaluate(plan, context, make_session("agent-lowtrust"))

    assert decision.terminal_stage == "capability_enforcement"
    assert decision.trust_level == "low"
    assert decision.autonomy_mode == "read_only"
    assert not decision.accepted
    assert decision.executed_actions == []
    # REVIEW FIX (Section 18): `accepted=False` here means "not trust-approved
    # for autonomy" - nothing was ever eligible to run (read_only), which is a
    # distinct fact from a failed execution attempt.
    assert decision.execution_status == "not_attempted"


def test_execution_status_failed_when_executor_rejects_every_action(tmp_path):
    """REVIEW FIX (Section 18): a plan can be trust-APPROVED (accepted=True)
    while every action still fails at the executor - `accepted` must not be
    read as "it worked". execution_status is what actually happened."""

    class AlwaysFailsExecutor:
        mode = "simulate"

        def execute(self, action):
            return False

    alert = IDSAlert(attack_type="Port_Scanning", confidence=0.7, source_id="10.0.0.5", target_asset="plc-01")
    context = ThreatContext(alert=alert, severity="medium", priority="P2", mitre_techniques=[], allowed_playbooks=["observe"])
    plan = CyberActionPlan(
        incident_id="i9", confidence=0.7,
        rationale="Medium severity Port_Scanning detected; recommending observe for investigation and containment.",
        actions=[CyberAction(capability="observe", target="10.0.0.5")],
    )
    decision = build_boundary(tmp_path, executor=AlwaysFailsExecutor()).evaluate(plan, context, make_session("agent-exec-fail"))

    assert decision.accepted  # trust-approved
    assert decision.executed_actions == []  # but nothing actually ran successfully
    assert decision.execution_status == "failed"


def test_execution_status_partially_executed_when_some_actions_fail(tmp_path):
    class FailsSpecificCapabilityExecutor:
        mode = "simulate"

        def execute(self, action):
            return action.capability != "increase_logging"

    alert = IDSAlert(attack_type="Port_Scanning", confidence=0.7, source_id="10.0.0.5", target_asset="plc-01")
    context = ThreatContext(alert=alert, severity="medium", priority="P2", mitre_techniques=[], allowed_playbooks=["observe", "increase_logging"])
    plan = CyberActionPlan(
        incident_id="i10", confidence=0.7,
        rationale="Medium severity Port_Scanning detected; recommending observe, increase_logging for investigation and containment.",
        actions=[CyberAction(capability="observe", target="10.0.0.5"), CyberAction(capability="increase_logging", target="plc-01")],
    )
    decision = build_boundary(tmp_path, executor=FailsSpecificCapabilityExecutor(), trust_regulator=AlwaysVerifiedRegulator()).evaluate(plan, context, make_session("agent-exec-partial"))

    assert decision.executed_actions == ["observe"]
    assert decision.execution_status == "partially_executed"


def test_executor_mode_defaults_to_simulate_and_is_none_before_capability_enforcement_runs(tmp_path):
    alert = IDSAlert(attack_type="Port_Scanning", confidence=0.7, source_id="10.0.0.5", target_asset="plc-01")
    context = ThreatContext(alert=alert, severity="medium", priority="P2", mitre_techniques=[], allowed_playbooks=["observe"])
    plan = CyberActionPlan(
        incident_id="i6", confidence=0.7, rationale="Medium severity Port_Scanning detected; recommending observe for investigation and containment.",
        actions=[CyberAction(capability="observe", target="10.0.0.5")],
    )
    happy_path_decision = build_boundary(tmp_path).evaluate(plan, context, make_session("agent-mode-simulate"))
    assert happy_path_decision.terminal_stage == "capability_enforcement"
    assert happy_path_decision.executor_mode == "simulate"

    stale_plan = CyberActionPlan(incident_id="i7", confidence=0.7, rationale="fine", actions=[CyberAction(capability="observe")])
    rejected_decision = build_boundary(tmp_path).evaluate(stale_plan, context, make_session("agent-mode-none", age=timedelta(hours=1)))
    assert rejected_decision.terminal_stage == "preprocessing"
    assert rejected_decision.executor_mode is None


def test_executor_mode_reflects_a_custom_executors_mode_attribute(tmp_path):
    class FakeProductionExecutor:
        mode = "production"

        def execute(self, action):
            return True

    alert = IDSAlert(attack_type="Port_Scanning", confidence=0.7, source_id="10.0.0.5", target_asset="plc-01")
    context = ThreatContext(alert=alert, severity="medium", priority="P2", mitre_techniques=[], allowed_playbooks=["observe"])
    plan = CyberActionPlan(
        incident_id="i8", confidence=0.7, rationale="Medium severity Port_Scanning detected; recommending observe for investigation and containment.",
        actions=[CyberAction(capability="observe", target="10.0.0.5")],
    )
    decision = build_boundary(tmp_path, executor=FakeProductionExecutor()).evaluate(plan, context, make_session("agent-mode-production"))

    assert decision.executor_mode == "production"
    # REVIEW FIX (Section 18): full success via a "production" executor is
    # "executed", distinct from "simulated" (same success, simulate executor).
    assert decision.execution_status == "executed"


def test_trust_decision_carries_plan_engine_provenance(tmp_path):
    alert = IDSAlert(attack_type="Port_Scanning", confidence=0.7, target_asset="plc-01")
    context = ThreatContext(alert=alert, severity="medium", priority="P2", mitre_techniques=[], allowed_playbooks=["observe"])
    plan = CyberActionPlan(
        incident_id="i5", confidence=0.7, rationale="fine",
        actions=[CyberAction(capability="observe", target="plc-01")], engine="llm",
    )
    decision = build_boundary(tmp_path).evaluate(plan, context, make_session("agent-provenance"))

    assert decision.engine == "llm"
