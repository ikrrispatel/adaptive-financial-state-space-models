# Graph Report - adaptive-financial-state-space-models  (2026-12-18)

## Corpus Check
- 48 files · ~14,352 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 4 file(s) not represented in the graph (top: (none) 2, .jsonl 1, .lock 1)

## Summary
- 340 nodes · 817 edges · 25 communities (20 shown, 5 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 44 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `4dc125ff`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- experiment.py
- LinearGaussianSSM
- benchmark
- numpy
- AdaptiveKalmanFilter
- registry.py
- steps
- GaussianRegimeFilter
- security.py
- baselines.py
- Adaptive Financial State-Space Models: working paper
- README.md
- synthetic.py
- Adaptive Financial State-Space Models
- Interview preparation notes
- Engineering decisions
- Resume evidence — Adaptive Financial State-Space Models
- Adaptive Financial State-Space Models — project plan
- Architecture
- Independent scientific and engineering review
- Adaptive financial state-space model milestones
- Project status
- AGENTS.md
- IMPROVEMENT_MATRIX.md
- adaptive-state-space

## God Nodes (most connected - your core abstractions)
1. `LinearGaussianSSM` - 32 edges
2. `KalmanFilter` - 28 edges
3. `benchmark()` - 19 edges
4. `run_panel_experiment()` - 18 edges
5. `fit_em()` - 16 edges
6. `run_synthetic_experiment()` - 15 edges
7. `FinancialPanel` - 14 edges
8. `GaussianRegimeFilter` - 14 edges
9. `AdaptiveKalmanFilter` - 13 edges
10. `NeuralStateSpace` - 12 edges

## Surprising Connections (you probably didn't know these)
- `test_benchmark_schema_and_percentile_ordering()` --calls--> `benchmark()`  [EXTRACTED]
  tests/test_benchmark.py → asm/benchmark.py
- `test_regime_experiment_reports_detection_without_claiming_real_labels()` --calls--> `run_regime_experiment()`  [EXTRACTED]
  tests/test_experiment.py → asm/experiment.py
- `test_adaptive_filter_changes_noise_scale_only_after_observations()` --calls--> `LinearGaussianSSM`  [EXTRACTED]
  tests/test_adaptation.py → asm/kalman.py
- `test_adaptive_filter_handles_missing_observation()` --calls--> `LinearGaussianSSM`  [EXTRACTED]
  tests/test_adaptation.py → asm/kalman.py
- `test_linear_generator_has_known_shape_and_reproducible_seed()` --calls--> `LinearGaussianSSM`  [EXTRACTED]
  tests/test_synthetic.py → asm/kalman.py

## Import Cycles
- None detected.

## Communities (25 total, 5 thin omitted)

### Community 0 - "experiment.py"
Cohesion: 0.09
Nodes (21): main(), align_series(), download_fred_panel(), FinancialPanel, parse_fred_csv(), _parse_value(), SeriesManifest, _json_ready() (+13 more)

### Community 1 - "LinearGaussianSSM"
Cohesion: 0.10
Nodes (21): EMResult, fit_em(), _second_moment(), stabilize_transition(), _as_square(), FilterResult, KalmanFilter, LinearGaussianSSM (+13 more)

### Community 2 - "benchmark"
Cohesion: 0.17
Nodes (14): benchmark(), _percentiles(), count_parameters(), gaussian_nll(), NeuralForecast, NeuralStateSpace, require_torch(), select_device() (+6 more)

### Community 3 - "numpy"
Cohesion: 0.24
Nodes (19): assert_no_leakage(), block_bootstrap_ci(), chronological_split(), ChronologicalSplit, crps_gaussian(), gaussian_nll(), interval_coverage(), interval_width() (+11 more)

### Community 4 - "AdaptiveKalmanFilter"
Cohesion: 0.16
Nodes (8): AdaptiveKalmanFilter, AdaptiveObservation, PageHinkley, ShiftEvent, test_adaptive_filter_changes_noise_scale_only_after_observations(), test_adaptive_filter_handles_missing_observation(), test_page_hinkley_detects_shift_after_it_occurs(), test_page_hinkley_has_no_stationary_startup_alarm()

### Community 5 - "registry.py"
Cohesion: 0.21
Nodes (3): ExperimentRegistry, fingerprint(), test_registry_round_trip_and_fingerprint_is_stable()

### Community 6 - "steps"
Cohesion: 0.12
Nodes (16): GITHUB_TOKEN, jobs, test, name, on, pull_request, push, permissions (+8 more)

### Community 7 - "GaussianRegimeFilter"
Cohesion: 0.24
Nodes (5): GaussianRegimeFilter, _logsumexp(), test_missing_regime_observation_preserves_probabilities(), test_regime_filter_detects_causal_shift(), test_regime_fit_is_prefix_scoped()

### Community 8 - "security.py"
Cohesion: 0.26
Nodes (6): contained_path(), load_json_object(), load_torch_state_dict(), validate_config(), test_bounded_json_and_allowlist_validation(), test_contained_path_rejects_escape()

### Community 9 - "baselines.py"
Cohesion: 0.55
Nodes (8): ar1(), exponential_smoothing(), _finite_history(), Forecast, historical_mean(), last_value(), moving_average(), test_baselines_return_finite_horizon_forecasts()

### Community 10 - "Adaptive Financial State-Space Models: working paper"
Cohesion: 0.17
Nodes (12): Abstract, Adaptive Financial State-Space Models: working paper, Conclusion, Discussion and limitations, Experimental design, Introduction, Mathematical background, Methodology (+4 more)

### Community 11 - "README.md"
Cohesion: 0.22
Nodes (4): FRED data, License and data-use review, Literature anchors, Reference analysis

### Community 12 - "synthetic.py"
Cohesion: 0.46
Nodes (5): generate_linear_gaussian(), generate_regime_shift(), SyntheticData, test_linear_generator_has_known_shape_and_reproducible_seed(), test_regime_generator_exposes_ground_truth_only_for_synthetic_data()

### Community 13 - "Adaptive Financial State-Space Models"
Cohesion: 0.25
Nodes (8): Adaptive Financial State-Space Models, License and attribution, Limitations, Mathematical contract, Measured held-out result, Quick start, Reproducibility and evidence, What is implemented

### Community 14 - "Interview preparation notes"
Cohesion: 0.29
Nodes (7): Evaluation and trade-offs, Interview preparation notes, Kalman filtering, Linear algebra and probability, Neural training, Online learning and shifts, Parameter learning and regimes

### Community 15 - "Engineering decisions"
Cohesion: 0.29
Nodes (6): D001 — Use a small FRED macro/market panel, D002 — Independent NumPy/SciPy Kalman implementation, D003 — Optional PyTorch neural path, D004 — Causal adaptation only after labels are observable, D005 — No raw financial data in the public repository, Engineering decisions

### Community 16 - "Resume evidence — Adaptive Financial State-Space Models"
Cohesion: 0.29
Nodes (6): ATS keywords, Evidence-backed XYZ bullets, Limitations on interpretation, Measured performance evidence, Resume evidence — Adaptive Financial State-Space Models, Verified stack

### Community 17 - "Adaptive Financial State-Space Models — project plan"
Cohesion: 0.33
Nodes (5): Adaptive Financial State-Space Models — project plan, Integration order, Portfolio differentiation, Quality commands, Scope

### Community 18 - "Architecture"
Cohesion: 0.50
Nodes (3): Architecture, Causal contract, Complexity

### Community 19 - "Independent scientific and engineering review"
Cohesion: 0.50
Nodes (3): Findings and remediation, Independent review conclusion, Independent scientific and engineering review

## Knowledge Gaps
- **1 isolated node(s):** `adaptive-state-space`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 113 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Findings and remediation` connect `Independent scientific and engineering review` to `benchmark`?**
  _High betweenness centrality (0.216) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `LinearGaussianSSM` (e.g. with `AdaptiveKalmanFilter` and `EMResult`) actually correct?**
  _`LinearGaussianSSM` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `adaptive-state-space` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `experiment.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09071117561683599 - nodes in this community are weakly interconnected._
- **Are the 2 inferred relationships involving `benchmark()` (e.g. with `.observe()` and `.filter()`) actually correct?**
  _`benchmark()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `LinearGaussianSSM` be split into smaller, more focused modules?**
  _Cohesion score 0.09728506787330317 - nodes in this community are weakly interconnected._
- **Are the 5 inferred relationships involving `run_panel_experiment()` (e.g. with `FinancialPanel` and `.complete_rows()`) actually correct?**
  _`run_panel_experiment()` has 5 INFERRED edges - model-reasoned connections that need verification._