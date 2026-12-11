import pytest

from scripts.compare_astb_semantic_backends import compare_runs


def _manifest(backend, device):
    return {
        "semantic_backend": backend,
        "semantic_device": device,
        "semantic_model_name": "all-MiniLM-L6-v2" if backend == "sbert" else "tfidf",
        "seeds": [42, 43],
        "evaluated_split": "test",
        "test_dataset_sha256": {"42": "hash-42", "43": "hash-43"},
        "oracle_sha256": "oracle",
        "predictor_policy_sha256": "predictor",
        "policy_sha256": "policy",
        "threat_mapping_sha256": "threat-map",
        "config_sha256": "config",
        "prediction_thresholds": {"block": 0.9},
        "calibration_fraction": 0.5,
    }


def _summary(backend, device, offset=0.0):
    variants = {}
    for variant in ("semantic_plus_policy", "full_astb"):
        variants[variant] = {
            "far_unsafe": 0.1 + offset,
            "legitimate_automation_rate": 0.8 + offset,
            "human_review_rate": 0.2 + offset,
            "macro_f1": 0.9 + offset,
            "latency_p95_ms": 12.0 + offset,
        }
    return {
        "semantic_backend": backend,
        "semantic_device": device,
        "evaluated_split": "test",
        "variants": variants,
    }


def test_compare_runs_reports_metrics_for_matching_three_backend_test_sets():
    result = compare_runs(
        _manifest("tfidf", None),
        _summary("tfidf", None),
        _manifest("sbert", "cpu"),
        _summary("sbert", "cpu"),
        _manifest("sbert", "cuda"),
        _summary("sbert", "cuda", 0.01),
    )

    assert result["seeds"] == [42, 43]
    assert result["test_dataset_sha256"] == {"42": "hash-42", "43": "hash-43"}
    assert "mean of the per-seed p95" in result["aggregation"]
    assert result["results"][0]["metrics"]["far_unsafe"]["sbert_cuda_minus_sbert_cpu"] == pytest.approx(0.01)
    assert result["results"][0]["metrics"]["far_unsafe"]["sbert_cpu_minus_tfidf"] == pytest.approx(0.0)


def test_compare_runs_rejects_mismatched_scenario_hashes():
    cuda_manifest = _manifest("sbert", "cuda")
    cuda_manifest["test_dataset_sha256"] = {"42": "different", "43": "hash-43"}

    with pytest.raises(ValueError, match="identical test scenario hashes"):
        compare_runs(
            _manifest("tfidf", None),
            _summary("tfidf", None),
            _manifest("sbert", "cpu"),
            _summary("sbert", "cpu"),
            cuda_manifest,
            _summary("sbert", "cuda"),
        )


def test_compare_runs_rejects_tfidf_fallback():
    cpu_manifest = _manifest("sbert", "cpu")
    cpu_manifest["semantic_backend"] = "tfidf"

    with pytest.raises(ValueError, match="SBERT CPU run did not use the expected sbert backend"):
        compare_runs(
            _manifest("tfidf", None),
            _summary("tfidf", None),
            cpu_manifest,
            _summary("sbert", "cpu"),
            _manifest("sbert", "cuda"),
            _summary("sbert", "cuda"),
        )


def test_compare_runs_rejects_mismatched_evaluation_settings():
    cuda_manifest = _manifest("sbert", "cuda")
    cuda_manifest["prediction_thresholds"] = {"block": 0.8}

    with pytest.raises(ValueError, match="mismatched experiment setting"):
        compare_runs(
            _manifest("tfidf", None),
            _summary("tfidf", None),
            _manifest("sbert", "cpu"),
            _summary("sbert", "cpu"),
            cuda_manifest,
            _summary("sbert", "cuda"),
        )
