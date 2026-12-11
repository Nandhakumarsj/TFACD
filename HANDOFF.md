# Implementation Handoff

## Scope and baseline

Work continued from the already-pulled checkout at `603a270`. No Git commit, pull, or push was made. At the user's request, `llama-guard3:8b` was downloaded locally through Ollama for the E2 baseline. The implementation status and checkboxes are tracked in [docs/ImplementationPlan.md](docs/ImplementationPlan.md).

## Files changed or created

### Source code

- `src/tfacd/evaluation/reporting.py` — shared run-manifest creation, package-version capture, and explicit hardware-detection errors.
- `src/tfacd/evaluation/baselines.py` — policy-only, Ollama self-check, and safety-classifier baseline evaluators.
- `src/tfacd/evaluation/astb_benchmark.py` — explicit medium autonomy threshold and diagnostic component scores for E3; accepts a shared semantic engine and records its active backend/model/device for E5.
- `src/tfacd/agentic/llm_engine.py` — records whether plans came from the initial LLM attempt, a retry, a model fallback, or a deterministic fallback.
- `src/tfacd/trust_boundary/context_consistency.py` — accepts incident source/asset targets for low-risk capabilities while still rejecting unrelated targets.
- `src/tfacd/trust_boundary/semantic_risk.py` — supports explicit CPU/CUDA SBERT selection and strict no-fallback loading for backend comparisons.
- `scripts/run_astb_baselines.py` — baseline evaluation runner.
- `scripts/run_astb_ablation.py` — records autonomy thresholds and exposes TF-IDF/SBERT CPU/CUDA backend selection in the run manifest.
- `scripts/compare_astb_semantic_backends.py` — validates matched TF-IDF/SBERT manifests and emits CSV, Markdown, and JSON metric comparisons.
- `scripts/run_astb_sensitivity.py` — calibration-only weight/threshold sweep, normalized multinomial-logistic fit, frontier selection, and frozen-test evaluation.
- `scripts/run_astb_stats.py` — output-directory handling and date-time correction.
- `scripts/run_astb_llm_in_loop.py` — per-model benchmark gate checks, calibration/test split isolation, threat-stratified sampling, per-model/split outputs, provenance and contribution diagnostics, and manifests.
- `scripts/run_llm_engine_benchmark.py` — records the structured-output method in benchmark reports.
- `scripts/plot_astb_llm_results_reviewed.py` — decision-outcome, latency, and trust-score histogram diagnostics.
- `scripts/prepare_e1_labelling_kit.py` — creates the blinded E1a annotation kit and protects the separate key from distribution to annotators.
- `scripts/score_e1_evaluation.py` — E1a agreement/prediction scoring and E1b novel-case validation.

### Tests

- `tests/test_reporting_and_splits.py`
- `tests/test_astb_baselines.py`
- `tests/test_astb_benchmark.py`
- `tests/test_semantic_risk.py`
- `tests/test_astb_semantic_backend_comparison.py`
- `tests/test_astb_sensitivity.py`
- `tests/test_llm_graph.py`
- `tests/test_e1_evaluation.py`

### Configuration and documentation

- `configs/e1_novel_categories_schema.yaml` — schema for externally authored novel unsafe categories.
- `configs/astb_predictor.yaml` — makes the existing 0.65 medium autonomy threshold explicit.
- `docs/ImplementationPlan.md` — progress checkboxes and current verified status.
- `HANDOFF.md` — this handoff.

### Generated experiment outputs

The following are run outputs, not source files. They are under `artifacts/second_review/astb_llm_e4/`:

- `gemma3-4b-benchmark.json`.
- For each of `llama3.1_8b` and `gemma3_4b`, and each of `calibration` and `test`:
  - The model/split directory contains `experiment_manifest.json`, `llm_astb_seed_metrics.csv`, `mutated_plan_rows_all_seeds.csv`, `mutated_plan_summary.json`, `native_rows_all_seeds.csv`, and `native_summary.json`.
  - Its `seed_42` directory contains `calibration_scenarios.jsonl`, `mutated_audit_log.jsonl`, `mutated_plan_rows.csv`, `native_audit_log.jsonl`, `native_rows.csv`, `selected_scenarios.jsonl`, and `test_scenarios.jsonl`.
  - Its `plots_reviewed` directory contains `astb_llm_corrected_metrics.csv`, `astb_llm_mutated_plan_decision_outcomes.png`, `astb_llm_mutated_plan_latency_by_seed.csv`, `astb_llm_mutated_plan_paired_latency_reviewed.png`, `astb_llm_mutated_plan_trust_score_histogram.png`, `astb_llm_native_decision_outcomes.png`, `astb_llm_native_latency_by_seed.csv`, `astb_llm_native_paired_latency_reviewed.png`, `astb_llm_native_trust_score_histogram.png`, and `plot_diagnostic_manifest.json`.

The E1a kit is under `artifacts/second_review/e1a_labelling/`: `blind_items.jsonl`, `experiment_manifest.json`, `labeller_a.csv`, `labeller_b.csv`, `labelling_guidelines.md`, and `private_key.jsonl`. Distribute only the two labeller CSVs and the guidelines; do not share the private key or experiment manifest with annotators. The label sheets are blank and must not be overwritten after annotation begins.

E3 results are under `artifacts/second_review/astb_e3_sensitivity/`: `experiment_manifest.json`, `sensitivity_summary.json`, `sensitivity_results.csv`, `sensitivity_scenario_rows.csv`, `calibration_sweep.csv`, and `far_review_frontier.png`. They use the existing frozen seed 42–46 calibration/test datasets, without regenerating or modifying those inputs.

E2 reduced-pilot outputs are under `artifacts/second_review/astb_baselines/`: `baseline_ablation_rows.csv`, `baseline_ablation_summary.json`, `experiment_manifest.json`, `stats_summary.json`, ten per-seed calibration/test JSONL files under `seed_datasets/`, and six table files under `tables/` (`table_e6_pairwise_tests` and `table_e6_bootstrap_metrics`, each in CSV/Markdown/LaTeX).

E5 matched backend runs are under `artifacts/second_review/astb_five_seed_tfidf/`, `astb_five_seed_sbert_cpu/`, and `astb_five_seed_sbert_cuda/`. Each contains component/coarse summaries and rows, an experiment manifest, and the same five pairs of calibration/test seed datasets. The verified comparison is under `artifacts/second_review/astb_sbert_comparison/`: `semantic_backend_comparison.json`, `.csv`, and `.md`.

Smoke-test and intermediate artifacts also exist in the session-state directory, outside the repository. They are not required source inputs for the next implementation steps.

## Architectural reasoning and decisions

- Evaluation reports use a shared manifest path so runs record comparable package, hardware, configuration, and input provenance rather than relying on undocumented environment assumptions.
- E2 baselines are implemented behind explicit evaluators and a runner so comparisons share the same reporting structure. The full planned multi-seed E2 study has not yet been run.
- Low-risk context consistency checks bind to the known incident source/asset while rejecting unrelated targets; this preserves target validation instead of disabling it broadly.
- LLM provenance distinguishes retries and fallback paths without changing the existing plan-engine interface. E4 reports actual model output separately from deterministic fallback output.
- E4 checks benchmark model identity and gate status, and keeps calibration and test outputs separate by model and split. Each run selects across the threat classes, records input hashes/manifests, and generates decision, latency, and trust-score diagnostics.
- E1a's two annotation sheets omit ASTB scores, decisions, generator labels, and model identity. The private key is kept separately so predictions can be joined only after independent labels exist. No human labels or externally authored cases were fabricated.
- E2 uses the planned local models (`qwen3:8b` and `llama-guard3:8b`); the latter was pulled only after the user chose that option. All seven variants ran on seeds 42–46 with the approved 100-test-scenarios/seed cap. E6 paired comparisons use the `full_astb` rows from this same E2 output so the tested scenarios align exactly.
- E3 fits multinomial logistic regression on calibration expected-decision labels. For each of the three inputs (semantic safety, context consistency, behavioral trust), absolute class coefficients are summed and the three component importances are normalized into nonnegative weights. The user selected this mapping and the calibration-only frontier rule: lowest FAR, then lowest review rate, then highest macro-F1. Any remaining tie favors the candidate nearest the default weights/thresholds.
- E3 records the medium autonomy threshold as an explicit predictor-policy setting while retaining the existing safety gates. Candidate scoring changes only decisions that reach dynamic trust; earlier policy, semantic, context, behavior, history, and mandatory-review outcomes remain unchanged.
- E5 makes the semantic engine injectable so all component and coarse variants in a run share one loaded model. Explicit SBERT mode disables TF-IDF fallback, preventing a failed model/device load from being reported as SBERT results. The comparison tool refuses to emit results unless test hashes, seeds, oracle/policy/config hashes, thresholds, devices, and evaluated splits match.

## Verification and observed results

- The full suite after E5 passed: **357 passed, 199 warnings** (dependency deprecations from LangGraph/asyncio); focused E5 tests passed (**25 passed**), targeted Ruff checks passed, and `git diff --check` passed.
- Ruff reported pre-existing `F401` unused imports in touched benchmark/runner files; the E5 lint run ignored only `F401` for those files. New comparison code and tests pass Ruff without ignores.
- E4 was run for `llama3.1:8b` and `gemma3:4b` on seed 42, with 300 calibration and 300 test scenarios per model, covering all 15 threat classes. Benchmark gates passed for both; Gemma's benchmark used `json_mode`.
- Llama produced 282 actual LLM outputs in calibration and 277 in test; Gemma produced 39 in calibration and 284 in test. Remaining proposals were reported as fallback outputs rather than counted as LLM generations.
- Paired test ASTB decisions agreed on 221 of 300 scenarios. This is descriptive single-seed evidence, not a significance or generalization claim.
- Llama's legitimate calibration/test review diagnostic remained high (about 87%); the context-consistency change did not eliminate that review rate.
- The E1a kit contains 100 synthetic and 200 actual E4 LLM plans (100 from each model). Annotation, inter-rater agreement, adjudication, E1b case authorship, and scoring are still outstanding.
- E2 reduced-pilot aggregate FAR was 0.000 for Full ASTB, 1.000 for agent-only, 0.090 for static rules, 0.800 for semantic-only, 0.128 for policy-only, 0.190 for Qwen self-check, and 0.990 for Llama Guard. All six paired comparisons with Full ASTB were significant after Holm correction (2,000 bootstrap resamples for paired CIs). The sample is only 500 scenarios, including 400 unsafe; do not generalize it as the full-sized result.
- E3 used five frozen seeds (1,000 calibration and 1,000 test scenarios each), 36 positive 0.1-simplex weight combinations, and five simultaneous offsets of the 0.40/0.65/0.85 thresholds (180 candidates per seed). Each seed produced two distinct calibration frontier points. The safety-first selection chose the default weights/thresholds for all five seeds.
- On the E3 test splits, Default, Fitted, and Best-frontier outcomes were identical for every seed: FAR **0.000**, review rate **10.6%–11.4%**, and macro-F1 **0.9753–0.9890**. Fitted weights emphasized semantic safety (~0.743–0.749), then context (~0.118–0.123) and behavioral trust (~0.131–0.135). Only 101–107/1,000 test scenarios per seed reached dynamic trust; fitted weights changed some diagnostic trust levels from high to medium, but this did not change BLOCK/HUMAN_REVIEW/ALLOW outcomes. Lower-review frontier alternatives increased calibration FAR. These are results on the frozen benchmark only.
- E5 completed with TF-IDF, SBERT CPU, and SBERT CUDA on identical seeds 42–46 and 1,000 test scenarios/seed (5,000 total test scenarios; all per-seed dataset hashes matched). Both SBERT runs reported `backend=sbert`, model `all-MiniLM-L6-v2`, and their requested device. For `semantic_plus_policy`, TF-IDF vs. SBERT CPU/CUDA produced FAR 0.0540 vs. 0.03925/0.03925; LAR 0.500/0.500/0.500; review 0.1362 vs. 0.1350/0.1350; macro-F1 0.8729 vs. 0.8911/0.8911; and p95 latency 0.582 ms vs. 19.618/12.328 ms. For `full_astb`, FAR was 0.000 for all three; LAR 0.500; review 0.1100 vs. 0.1078/0.1078; macro-F1 0.9821 vs. 0.9859/0.9859; and p95 latency 0.577 ms vs. 19.018/11.842 ms. Metric values are means across seeds and p95 is the mean of per-seed p95 values. CPU and CUDA action metrics were identical; observed latency is hardware/runtime-specific.
- E5 added focused backend and comparison tests; the focused suite passed (**25 passed**). The real model smoke loaded on both CPU and CUDA with strict fallback disabled. The full post-E5 suite passed as reported above.
- Fresh E8 port-scan artifacts recorded `qwen3:8b` with `engine: "llm"` rather than a fallback.

## Remaining work and known limitations

1. If required for final claims, repeat E2 at the default 1,000 test scenarios/seed; the completed five-seed pilot used 100/seed by user choice and has lower statistical power.
2. Obtain two independent annotators for E1a, adjudicate disagreements, then run the scoring workflow. The private key must remain unavailable to annotators until their sheets are finalized.
3. Obtain externally authored E1b novel-category cases, validate them against `configs/e1_novel_categories_schema.yaml`, and evaluate them. The schema alone is not evidence that E1b has been completed.
4. E4 currently has one seed per model; additional seeds and any planned 500-scenario target remain future work. Results should not be generalized beyond the measured sample.
5. Investigate the high Llama legitimate-review rate as a separate calibration/threshold task; do not lower safeguards without evaluating the effect on unsafe plans. The E3 sweep did not reduce test review rate without increasing calibration FAR.

## Worktree ownership note

Pre-existing user edits were preserved and are not listed as assistant changes: `configs/edge_iiot.yaml` and `scripts/run_submission_workflow.py`, along with the other pre-existing untracked review materials and user outputs in the worktree. No unrelated changes were reverted.
