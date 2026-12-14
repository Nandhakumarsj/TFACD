from __future__ import annotations

import logging
from typing import Any, Protocol

from tfacd.runtime.contracts import CyberAction, CyberActionPlan, ThreatContext

logger = logging.getLogger(__name__)


class CapabilityExecutor(Protocol):
    def execute(self, action: CyberAction) -> bool: ...


class SimulatedExecutor:
    """No real firewall/SOC integration exists in this project. Logs what would
    happen and returns success - a real executor is a deployment-specific
    extension point, not something this repo pretends to have.
    """

    mode = "simulate"

    def execute(self, action: CyberAction) -> bool:
        logger.info("would execute: capability=%s target=%s params=%s", action.capability, action.target, action.parameters)
        return True


def requires_review(plan: CyberActionPlan, policy: dict[str, Any]) -> bool:
    """Hold mixed plans atomically until explicit approval is available."""
    high = policy["capability_whitelist"]["high_risk"]
    return any(action.capability in high for action in plan.actions)


def eligible_actions(plan: CyberActionPlan, autonomy_mode: str, policy: dict[str, Any], context: ThreatContext) -> list[str]:
    """REVIEW FIX (Section 18): the same whitelist/context/autonomy filtering
    `enforce()` applies, WITHOUT invoking the executor - i.e. "what should be
    attempted", independent of whether it actually succeeded. Callers use this
    alongside `enforce()`'s return value (what actually succeeded) to derive
    execution_status: not_attempted (nothing eligible) / fully executed / failed
    / partially_executed. Kept as a separate function rather than changing
    `enforce()`'s return type, so `enforce()` remains a drop-in list[str] for
    existing callers/tests.
    """
    if requires_review(plan, policy) or autonomy_mode not in ("restricted_action", "autonomous_execution"):
        return []
    whitelist = policy["capability_whitelist"]
    low_risk = set(whitelist["low_risk"])
    known = low_risk | set(whitelist["high_risk"])
    allowed_for_context = set(context.allowed_playbooks)

    eligible: list[str] = []
    for action in plan.actions:
        if action.capability not in known:
            continue
        if action.capability not in allowed_for_context:
            continue
        if autonomy_mode == "restricted_action" and action.capability not in low_risk:
            continue
        eligible.append(action.capability)
    return eligible


def enforce(plan: CyberActionPlan, autonomy_mode: str, policy: dict[str, Any], executor: CapabilityExecutor, context: ThreatContext) -> list[str]:
    """Function interception: gates execution by autonomy mode and re-checks the
    whitelist immediately before invoking the executor, as defense-in-depth
    against drift between Stage 2's plan-validation time and this call-site time.

    `context` is required (not optional) so this re-check can never silently
    degrade to whitelist-only: Stage 2 (deterministic_controls.py) enforces TWO
    independent things - the static low_risk/high_risk whitelist AND
    context.allowed_playbooks (the threat-context-specific authorization for
    THIS incident's severity). Before this parameter existed, only the first
    was re-verified here, so the docstring's "re-checks the whitelist" claim
    was accurate only for the static whitelist, not the full set of checks
    Stage 2 performs - verified live during an architecture audit.
    """
    if requires_review(plan, policy) or autonomy_mode not in ("restricted_action", "autonomous_execution"):
        return []

    whitelist = policy["capability_whitelist"]
    low_risk = set(whitelist["low_risk"])
    known = low_risk | set(whitelist["high_risk"])
    allowed_for_context = set(context.allowed_playbooks)

    executed: list[str] = []
    for action in plan.actions:
        if action.capability not in known:
            continue
        if action.capability not in allowed_for_context:
            continue
        if autonomy_mode == "restricted_action" and action.capability not in low_risk:
            continue
        if executor.execute(action):
            executed.append(action.capability)
    return executed


# --- Real & Pluggable Executor Factory ---
#
# REVIEW FIX (Section 39 - duplicate executor architecture): this function and
# executor_factory.build_executor() are two independent ways to construct a
# CapabilityExecutor from config, and only executor_factory.build_executor()
# is on the actual runtime path every script uses
# (run_streaming_demo.py, run_attack_scenario.py, and - after the Section 40
# fix - run_submission_workflow.py). build_executor_from_config() is legacy:
# it is not called anywhere in src/ or scripts/ anymore, only from
# tests/test_executors.py, which is why it's kept rather than deleted - it
# supports two drivers (command, webhook) that executor_factory.build_executor()
# does not, so it isn't a strict subset/duplicate to just delete outright, and
# doing so was explicitly out of scope ("cleanup, not a rewrite"). Do not wire
# any new runtime code to this function - use
# tfacd.trust_boundary.executor_factory.build_executor(config) instead.


def build_executor_from_config(config: dict) -> "CapabilityExecutor":
    """LEGACY - see the module-level REVIEW FIX note directly above. New code
    should use tfacd.trust_boundary.executor_factory.build_executor() instead,
    which is the one actual runtime scripts construct their executor from.

    Factory: reads executor config and returns the appropriate executor.

    Accepts two config shapes:
    1. Flat:   ``{"mode": "simulate" | "production" | "command" | "webhook", ...}``
    2. Nested: ``{"capability_execution": {"driver": "command" | "webhook" | ..., "dry_run": True, ...}}``

    Both shapes above are exercised by tests/test_executors.py directly against
    this function; neither is what any runtime script actually passes anymore.
    """
    if not config:
        return SimulatedExecutor()

    # --- Normalise both shapes into (driver, sub_config) ---
    if "capability_execution" in config:
        sub = config["capability_execution"]
        driver = sub.get("driver", "simulate")
    else:
        sub = config
        driver = sub.get("mode", "simulate")

    dry_run: bool = bool(sub.get("dry_run", False))

    if driver == "production":
        from tfacd.trust_boundary.production_executor import ProductionExecutor
        return ProductionExecutor()

    if driver in ("command", "pluggable"):
        from tfacd.trust_boundary.executors import CommandExecutor
        return CommandExecutor(dry_run=dry_run)

    if driver == "webhook":
        from tfacd.trust_boundary.executors import WebhookExecutor
        url = sub.get("webhook_url", "")
        if not url:
            raise ValueError("webhook_url is required for driver='webhook'")
        return WebhookExecutor(webhook_url=url, dry_run=dry_run)

    # Default: simulate
    return SimulatedExecutor()


# Re-export real executor classes so importers can reach them from one place.
try:
    from tfacd.trust_boundary.executors import (  # noqa: F401  # pragma: no cover
        CommandExecutor,
        WebhookExecutor,
        PluggableCapabilityExecutor,
    )
except ImportError:
    pass  # executors.py not yet on disk – callers that need it will import directly.
