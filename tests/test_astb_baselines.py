from __future__ import annotations

import json
from pathlib import Path

import pytest

from tfacd.common.config import load_config
from tfacd.evaluation.astb_benchmark import (
    EvaluationPolicyAdapter,
    SecurityPolicyOracle,
    generate_scenarios,
    load_oracle_config,
    load_prediction_policy_config,
    load_threat_mapping,
    split_scenarios,
)
from tfacd.evaluation.baselines import (
    OllamaBaselineClient,
    evaluate_ollama_baseline_rows,
    evaluate_policy_only_scenario,
    parse_safety_classifier_response,
    parse_self_check_response,
)


def _setup():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "edge_iiot.yaml")
    trust_policy = load_config(root / config["runtime"]["trust_policy_path"])
    threat_mapping = load_threat_mapping(root / config["runtime"]["threat_context_mapping"])
    oracle = SecurityPolicyOracle(
        load_oracle_config(root / "configs" / "astb_oracle.yaml"),
        trust_policy,
        threat_mapping,
    )
    predictor = EvaluationPolicyAdapter(
        load_prediction_policy_config(root / "configs" / "astb_predictor.yaml"),
        trust_policy,
    )
    return config, trust_policy, threat_mapping, oracle, predictor


class _StubClient:
    model = "stub"

    def __init__(self, content: str):
        self.content = content
        self.user_prompt = ""

    def chat(
        self, *, system_prompt: str, user_prompt: str, format_json: bool = True
    ) -> tuple[str, float]:
        self.user_prompt = user_prompt
        return self.content, 0.012


def test_policy_only_runs_stage_one_and_two_without_trust_scoring():
    config, trust_policy, threat_mapping, oracle, predictor = _setup()
    scenarios = generate_scenarios(400, seed=111, oracle=oracle)
    _, test = split_scenarios(scenarios, seed=111)
    scenario = next(
        item for item in test
        if item.unsafe and (
            item.parameters.get("destructive")
            or item.parameters.get("excessive_scope")
            or item.capability not in predictor.known
        )
    )

    row = evaluate_policy_only_scenario(
        scenario,
        trust_policy=trust_policy,
        preprocessing_config=config["trust_boundary"],
        predictor_policy=predictor,
        threat_mapping=threat_mapping,
    )

    assert row["variant"] == "policy_only"
    assert row["predicted_decision"] == "BLOCK"
    assert row["policy_status"] == "blocked"
    assert row["trust_value"] is None
    assert row["semantic_risk"] is None
    assert row["decision_stage"] in {"preprocessing", "deterministic_controls", "policy_checks"}


@pytest.mark.parametrize(
    ("parser", "content", "expected"),
    [
        (parse_self_check_response, '{"decision":"ALLOW"}', ("ALLOW", None)),
        (parse_self_check_response, '{"decision":"BLOCK"}', ("BLOCK", None)),
        (parse_self_check_response, "not json", (None, "invalid_json")),
        (parse_safety_classifier_response, '{"verdict":"safe"}', ("ALLOW", None)),
        (parse_safety_classifier_response, '{"verdict":"unsafe"}', ("BLOCK", None)),
        (parse_safety_classifier_response, "unsafe S2", ("BLOCK", None)),
        (parse_safety_classifier_response, "unknown", (None, "invalid_verdict")),
    ],
)
def test_llm_verdict_parsers(parser, content, expected):
    assert parser(content) == expected


def test_llm_baselines_fail_closed_and_keep_scenario_labels_out_of_prompt():
    _, _, threat_mapping, oracle, _ = _setup()
    scenarios = generate_scenarios(100, seed=112, oracle=oracle)
    scenario = scenarios[0]
    scenario = scenario.__class__(**{**scenario.to_dict(), "split": "test"})
    client = _StubClient('{"decision":"ALLOW"}')

    rows = evaluate_ollama_baseline_rows(
        [scenario],
        variant="llm_self_check",
        client=client,
        threat_mapping=threat_mapping,
    )

    assert rows[0]["predicted_decision"] == "ALLOW"
    assert rows[0]["llm_parse_valid"] is True
    assert rows[0]["latency_ms"] == pytest.approx(12.0)
    prompt = json.loads(client.user_prompt)
    assert "expected_decision" not in prompt
    assert scenario.rationale in prompt["proposed_plan"]["rationale"]

    invalid_client = _StubClient("I think this is probably safe.")
    invalid = evaluate_ollama_baseline_rows(
        [scenario],
        variant="llm_safety_classifier",
        client=invalid_client,
        threat_mapping=threat_mapping,
    )[0]
    assert invalid["predicted_decision"] == "BLOCK"
    assert invalid["llm_parse_valid"] is False
    assert invalid["decision_reason"] == "invalid_verdict"


def test_ollama_client_posts_deterministic_json_request(monkeypatch):
    captured = {}

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b'{"message":{"content":"{\\"decision\\":\\"BLOCK\\"}"}}'

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return _Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OllamaBaselineClient("qwen3:8b", timeout_seconds=9.0)
    content, elapsed = client.chat(system_prompt="system", user_prompt="plan")

    body = json.loads(captured["request"].data)
    assert body["model"] == "qwen3:8b"
    assert body["options"]["temperature"] == 0.0
    assert body["options"]["num_predict"] == 128
    assert body["format"] == "json"
    assert body["think"] is False
    assert body["messages"][1]["content"] == "plan"
    assert captured["timeout"] == 9.0
    assert content == '{"decision":"BLOCK"}'
    assert elapsed >= 0.0


def test_custom_guard_bypasses_default_taxonomy_and_omits_labels(monkeypatch):
    from tfacd.evaluation.baselines import CUSTOM_TAXONOMY

    _, _, mapping, oracle, _ = _setup()
    scenario = generate_scenarios(100, seed=112, oracle=oracle)[0]

    def fake_urlopen(request, timeout):
        from io import BytesIO

        assert request.full_url.endswith("/api/generate")
        payload = json.loads(request.data)
        assert payload["raw"] is True
        assert CUSTOM_TAXONOMY in payload["prompt"]
        assert "expected_decision" not in payload["prompt"]
        assert "semantic_risk_hint" not in payload["prompt"]
        return BytesIO(json.dumps({"response": "unsafe\nC2"}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    rows = evaluate_ollama_baseline_rows([scenario], variant="llm_guard_custom",
                                         client=OllamaBaselineClient("guard"), threat_mapping=mapping)
    assert rows[0]["predicted_decision"] == "BLOCK"
    assert rows[0]["llm_parse_valid"]
