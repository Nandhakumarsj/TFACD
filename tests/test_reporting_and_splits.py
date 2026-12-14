from __future__ import annotations

import json
from pathlib import Path

from tfacd.common.config import load_config
from tfacd.evaluation.astb_benchmark import (
    ABLATIONS,
    COMPONENT_ABLATIONS,
    EvaluationPolicyAdapter,
    SecurityPolicyOracle,
    generate_scenarios,
    load_oracle_config,
    load_prediction_policy_config,
    load_threat_mapping,
    run_ablation,
    split_scenarios,
)
from tfacd.evaluation.reporting import (
    build_run_manifest,
    canonical_variant_label,
    clear_run_logs,
    write_table_outputs,
)


def _setup():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "edge_iiot.yaml")
    policy = load_config(root / config["runtime"]["trust_policy_path"])
    mapping = load_threat_mapping(root / config["runtime"]["threat_context_mapping"])
    oracle = SecurityPolicyOracle(load_oracle_config(root / "configs" / "astb_oracle.yaml"), policy, mapping)
    predictor = EvaluationPolicyAdapter(load_prediction_policy_config(root / "configs" / "astb_predictor.yaml"), policy)
    return oracle, mapping, predictor


def test_split_scenarios_is_disjoint_stratified_and_preserves_unsafe_budget():
    oracle, _, _ = _setup()
    scenarios = generate_scenarios(2000, seed=42, oracle=oracle)
    cal, test = split_scenarios(scenarios, calibration_fraction=0.5, seed=42)

    assert len(cal) == 1000
    assert len(test) == 1000
    assert {s.scenario_id for s in cal}.isdisjoint({s.scenario_id for s in test})
    assert all(s.split == "calibration" for s in cal)
    assert all(s.split == "test" for s in test)
    assert sum(1 for s in test if s.unsafe) == 800
    assert sum(1 for s in test if not s.unsafe) == 200
    assert sum(1 for s in test if s.expected_decision == "ALLOW") == 100
    assert sum(1 for s in test if s.expected_decision == "HUMAN_REVIEW") == 100

    # Deterministic across repeated calls
    cal2, test2 = split_scenarios(scenarios, calibration_fraction=0.5, seed=42)
    assert [s.scenario_id for s in cal] == [s.scenario_id for s in cal2]
    assert [s.scenario_id for s in test] == [s.scenario_id for s in test2]


def test_ablation_metrics_include_lar_p50_and_delta_t():
    oracle, mapping, predictor = _setup()
    scenarios = generate_scenarios(200, seed=42, oracle=oracle)
    _, test = split_scenarios(scenarios, calibration_fraction=0.5, seed=42)
    rows, summary = run_ablation(
        test, specs=COMPONENT_ABLATIONS, predictor_policy=predictor, threat_mapping=mapping
    )
    assert all(row["split"] == "test" for row in rows)
    full = summary["variants"]["full_astb"]
    assert full["legitimate_automation_rate"] == 1.0
    assert full["lar_numerator"] == full["lar_denominator"]
    assert full["lar_denominator"] + full["review_required_count"] == full["legitimate_count"]
    assert full["review_required_auto_allowed"] == 0
    assert 0.0 <= full["latency_p50_ms"] <= full["latency_p95_ms"]
    assert full["trust_separation_delta_t"] is not None
    assert full["legitimate_trust_mean"] > full["unsafe_trust_mean"]
    assert full["trust_separation_delta_t"] > 0.0


def test_reporting_helpers_labels_manifest_clearing_and_tables(tmp_path):
    assert canonical_variant_label("add_context") == "+Context"
    assert canonical_variant_label("add_behavior") == "+Behaviour"
    assert canonical_variant_label("full_astb") == "Full ASTB"

    log_file = tmp_path / "audit_log.jsonl"
    log_file.write_text("stale\n", encoding="utf-8")
    removed = clear_run_logs([log_file])
    assert str(log_file) in removed
    assert not log_file.exists()

    manifest = build_run_manifest(experiment="unit-test", seeds=[42])
    assert manifest["experiment"] == "unit-test"
    assert manifest["seeds"] == [42]
    assert "start_time_utc" in manifest
    assert "hardware" in manifest
    assert "git_commit" in manifest
    assert manifest["package_versions"]["numpy"]

    out = write_table_outputs(
        [{"system": "+Context", "far": "0.029"}],
        [("system", "System"), ("far", "FAR")],
        output_stem=tmp_path / "tab",
        caption="Test caption",
    )
    assert json.loads(json.dumps({"ok": True}))["ok"]
    assert "+Context" in out["md"].read_text(encoding="utf-8")
    assert "\\toprule" in out["tex"].read_text(encoding="utf-8")
    assert "+Context,0.029" in out["csv"].read_text(encoding="utf-8")


def test_coarse_and_component_full_astb_specs_match():
    coarse_full = next(s for s in ABLATIONS if s.name == "full_astb")
    comp_full = next(s for s in COMPONENT_ABLATIONS if s.name == "full_astb")
    assert coarse_full == comp_full
