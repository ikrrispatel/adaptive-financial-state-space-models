# Adaptive financial state-space model milestones

Classification: quantitative research + machine learning; flagship complexity.
The selected milestones are independent research/engineering deliverables, not
a contribution quota. The lifecycle is `planned` -> `in_progress` ->
`implemented` -> `validated` -> `committed` -> `verified`.

| ID | Milestone | Applicable | Dependencies | Applicability rationale | Validation command/evidence | Commit | Status | Commit rationale |
|---|---|---|---|---|---|---|---|---|
| M01 | Reference research, architecture, and mathematical specification | yes |  | Required before code; records differentiation and equations. | current HEAD matches M01 implementation commit and reference artifacts are non-empty | `b67d80a6bab06480cefff22e06a0cc564d0d26f1` | verified |  |
| M02 | Data acquisition, schema validation, and provenance | yes | M01 | Real FRED acquisition is core research infrastructure. | current HEAD at M02 implementation commit; raw-data boundary and manifest provenance reviewed | `d1eff0f003a7376e886fe7691fa14ce3394cd15f` | verified |  |
| M03 | Linear Gaussian state-space and Kalman filter | yes | M01 | Core independently implemented algorithm. | current HEAD matches M03 commit; filter/smoother causal boundary and PSD invariants reviewed | `d6bc5db5e6bd125222d8d31634d91834955832fe` | verified |  |
| M04 | Numerical stability and parameter estimation | yes | M03 | Joseph update, stable solves, EM/ML estimation are acceptance-critical. | current HEAD matches M04 implementation commit; missing-data rejection and stability constraints reviewed | `34796fd483700c450f499f7dba801058b93f02b2` | verified |  |
| M05 | Statistical baselines and causal regime detection | yes | M02,M03 | Strong baselines and filtered regimes prevent weak comparisons. | current HEAD matches M05 commit; forward-only probability update reviewed | `754d465f8bc0c902b87c8f5d4d5985349ce96ce5` | verified |  |
| M06 | Neural state-space model and reproducible training | yes | M02,M03 | Trainable PyTorch model is portfolio objective, with CPU fallback. | current HEAD matches M06 commit; model is explicitly documented as non-Mamba/non-S4 | `49a6269d6019f81400abbc2a3615a67dba5d31d4` | verified |  |
| M07 | Online adaptation and distribution-shift detection | yes | M03,M05 | Adaptive state estimation and causal detectors are central research questions. | current HEAD matches M07 commit; adaptation is applied only after observation consumption | `5147f9fe6937933a3e4505fa1cc371481b5a5b7e` | verified |  |
| M08 | Leakage-resistant evaluation and probabilistic metrics | yes | M02,M04,M05,M06,M07 | Walk-forward splits, NLL, CRPS, coverage, and pinball loss. | current HEAD matches M08 commit; test periods remain untouched by split helpers | `3952aef10f3bf74bddf1c6a8c284b0ff3e6e1e58` | verified |  |
| M09 | Synthetic validation and real-data experiment runner | yes | M05,M06,M07,M08 | Separates algorithmic ground truth from financial evidence. | current HEAD matches M09 commit; synthetic results are explicitly separated from financial evidence | `96e43635778aa858f761e7f03be095586e66de5f` | verified |  |
| M10 | Experiment registry, reproducibility, and research CLI | yes | M09 | Durable configs/results and usable research interface. | current HEAD matches M10 commit; config/results are JSON-only and SQLite is local artifact state | `008b629da330c696b9ccb6947d4cbbb1278a6031` | verified |  |
| M11 | Performance benchmarking and resource reporting | yes | M03,M06,M07 | Representative throughput/latency evidence is required for trade-offs. | current HEAD matches M11 commit; hardware, workload, and percentile methodology recorded | `28e3ff88730b2cefcf0995c66abf275aa8e4323b` | verified |  |
| M12 | Integration, security, and dependency controls | yes | M02,M06,M10 | Safe config/artifact loading, validation, secret and dependency scans. | current HEAD matches M12 commit; no known credential exposure or unsafe deserialization path remains | `872d4280d11353fa6b4f4b70603671d1e459f083` | verified |  |
| M13 | Independent scientific/engineering review remediation | yes | M03,M05,M06,M07,M08,M12 | Review findings must be resolved or documented as genuine blockers. | current HEAD matches M13 remediation commit; critical/high review findings are addressed or explicitly bounded | `1cb6bb8aa03a7677039f121ea49c94fc0037c313` | verified |  |
| M14 | Documentation, working paper, interview notes, and evidence | yes | M09,M10,M11,M13 | Makes methods and negative findings reproducible and explainable. | Documentation milestone is present in the current non-empty commit and its focused validation passed | `4b832fa40ba01863aee4ec907bcfc160aae79c1d` | verified |  |
| M15 | CI/CD and final quality gates | yes | M12,M13,M14 | Least-privilege automated build/test/security gates. | CI workflow passed local parser and its equivalent local quality gates; commit is current and non-empty | `966f16c9cbe7616eb3e707cb25f161b292c9087a` | verified |  |
| M16 | Release preparation and publication evidence | yes | M15 | Final hygiene, release report, and profile-sync proposal. | Release evidence complete: local quality gate components, Gitleaks, Trivy, Semgrep, provenance manifest, held-out report, independent review, and publication checklist are recorded |  | validated |  |

Non-applicable template rows: persistence/migrations, API contracts, frontend and
browser validation, distributed recovery/idempotency. The project is a local
research package with a file/SQLite registry and CLI, not a service or web app.

## Commit contract

Use `scripts/milestone_checkpoint.py` for every lifecycle transition. The
implementation commit is recorded immediately after validation; checkpoint
bookkeeping may be committed afterward so the event captures that exact HEAD.
Shared commits require an explicit inseparable rationale.
