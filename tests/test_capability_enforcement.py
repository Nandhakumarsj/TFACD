from tfacd.common.config import load_config
from tfacd.runtime.contracts import CyberAction, CyberActionPlan, IDSAlert, ThreatContext
from tfacd.trust_boundary.capability_enforcement import SimulatedExecutor, eligible_actions, enforce

POLICY = load_config("configs/trust_policy.yaml")


class RecordingExecutor:
    def __init__(self):
        self.calls = []

    def execute(self, action):
        self.calls.append(action.capability)
        return True


def make_plan():
    return CyberActionPlan(
        incident_id="i", rationale="r", confidence=0.8,
        actions=[CyberAction(capability="observe"), CyberAction(capability="block_source")],
    )


def make_context(allowed_playbooks=("observe", "block_source")):
    alert = IDSAlert(attack_type="Port_Scanning", confidence=0.7)
    return ThreatContext(alert=alert, severity="medium", priority="P2", mitre_techniques=[], allowed_playbooks=list(allowed_playbooks))


def test_read_only_and_recommendation_execute_nothing():
    for mode in ("read_only", "recommendation"):
        executor = RecordingExecutor()
        executed = enforce(make_plan(), mode, POLICY, executor, make_context())
        assert executed == []
        assert executor.calls == []


def test_restricted_mixed_plan_held():
    executor = RecordingExecutor()
    executed = enforce(make_plan(), "restricted_action", POLICY, executor, make_context())
    assert executed == []


def test_autonomous_mixed_plan_held():
    executor = RecordingExecutor()
    executed = enforce(make_plan(), "autonomous_execution", POLICY, executor, make_context())
    assert executed == executor.calls == []


def test_unwhitelisted_capability_skipped_even_when_autonomous():
    plan = CyberActionPlan(incident_id="i", rationale="r", confidence=0.8, actions=[CyberAction(capability="delete_all_data")])
    executor = RecordingExecutor()
    executed = enforce(plan, "autonomous_execution", POLICY, executor, make_context())
    assert executed == []


def test_whitelisted_but_not_context_allowed_capability_skipped():
    """The defense-in-depth re-check this task added: block_source is a real
    whitelisted capability, but if THIS incident's context never authorized it
    (e.g. a low-severity context that only allows "observe"), it must still be
    skipped even at autonomous_execution - closing the gap where only the
    static whitelist, not context.allowed_playbooks, was re-verified here."""
    executor = RecordingExecutor()
    context = make_context(allowed_playbooks=("observe",))  # block_source deliberately not authorized for this context
    executed = enforce(make_plan(), "autonomous_execution", POLICY, executor, context)
    assert executed == []
    assert "block_source" not in executor.calls


def test_simulated_executor_returns_success():
    result = SimulatedExecutor().execute(CyberAction(capability="observe"))
    assert result is True


def test_eligible_actions_matches_enforce_filtering_without_invoking_executor():
    """REVIEW FIX (Section 18): eligible_actions() must apply the exact same
    whitelist/context/autonomy filtering enforce() does, so boundary.py can
    compare "what should run" against "what actually succeeded" to derive
    execution_status - without eligible_actions() itself ever touching the
    executor."""
    executor = RecordingExecutor()
    for mode in ("read_only", "recommendation", "restricted_action", "autonomous_execution"):
        assert eligible_actions(make_plan(), mode, POLICY, make_context()) == enforce(make_plan(), mode, POLICY, executor, make_context())
    assert executor.calls == []


def test_eligible_actions_respects_context_allowed_playbooks():
    context = make_context(allowed_playbooks=("observe",))
    assert eligible_actions(make_plan(), "autonomous_execution", POLICY, context) == []


def test_low_risk_execution_still_checks_playbook_and_mode():
    executor = RecordingExecutor()
    plan = make_plan()
    plan.actions = plan.actions[:1]
    for mode in ("restricted_action", "autonomous_execution"):
        assert eligible_actions(plan, mode, POLICY, make_context(())) == []
        assert enforce(plan, mode, POLICY, executor, make_context(())) == []
        assert eligible_actions(plan, mode, POLICY, make_context()) == ["observe"]
        assert enforce(plan, mode, POLICY, executor, make_context()) == ["observe"]
    assert executor.calls == ["observe", "observe"]
