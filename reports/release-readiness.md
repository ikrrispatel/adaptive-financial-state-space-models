# Release readiness — adaptive financial state-space models

Date: 2026-12-18  
Release candidate: `0.1.0`  
Repository: `adaptive-financial-state-space-models`

## Release decision

The final ProjectForge publication gate passes, so the implementation is ready
for public repository publication. The release is a research package, not a
trading system, investment recommendation, or claim of economic utility. The
measured real-data result is intentionally negative for the fixed configuration:
the last-value baseline beats the Kalman model on all three held-out series.

## Evidence checked

- `37 passed` with `85%` statement coverage and `70%` branch coverage under
  `uv run python -m pytest -q --cov=asm --cov-branch --cov-report=term-missing`.
- `uv lock --check`, Ruff lint, Ruff format check, Python compileall, and
  `git diff --check` passed.
- Synthetic CLI experiment and the 60-row/2-state benchmark smoke test passed.
- `.github/workflows/ci.yml` parses with Ruby YAML and runs locked dependency,
  research-extra, coverage, compile, reproducibility, benchmark, artifact, and
  Gitleaks gates with read-only repository permissions.
- Gitleaks scanned 29 commits and approximately 1.67 MB with no leaks.
- Trivy filesystem scan reported 0 vulnerabilities, secrets, and
  misconfigurations in the lockfile.
- Semgrep Python scan ran 151 rules over 15 source files with 0 findings.
- The complete `../../scripts/project_quality_gate.sh . --stage publication`
  passed with `quality_gate_failures=0`, including 16/16 verified milestones and
  the publication quality manifest.
- The first branch-triggered GitHub run exposed a shallow-checkout incompatibility
  in `gitleaks/gitleaks-action@v2`; the workflow now fetches full history so the
  action can scan the intended commit range. The tag-triggered run (`50345720283`)
  and corrected branch run (`50346148588`) both passed all workflow steps.
- The independent review is recorded in
  [`reports/independent-review.md`](independent-review.md); critical and high
  findings were remediated or bounded with tests and explicit documentation.

## Data and provenance

The reproducible real-data artifact is
[`reports/real-data-results.json`](real-data-results.json), with checksums and
retrieval metadata in [`reports/fred-manifest.json`](fred-manifest.json). It
uses the 2025-12-31 ALFRED vintage, 8,989 complete aligned rows, and 3,596
held-out rows. Raw CSV files are ignored and are not part of the release.
Review current FRED/ALFRED terms before redistribution; the project publishes
derived results and provenance rather than raw series.

## Known limitations

- One macro/market panel and one vintage do not establish cross-market or
  economic utility.
- The Kalman comparison uses one fixed specification and standardized levels;
  the last-value baseline wins on every reported series.
- The neural component is a compact gated latent model, explicitly not Mamba or
  S4; broader sequence-model comparisons remain future work.
- The constrained/projected EM routine is documented as such and does not claim
  globally monotone classical EM behavior.
- No raw data, credentials, private sources, or trading simulation are shipped.

## License and attribution

The original package is MIT-licensed. Third-party dependencies retain their
upstream licenses. FRED/ALFRED attribution and usage restrictions remain
applicable; see [`references/LICENSE_REVIEW.md`](../references/LICENSE_REVIEW.md)
and the official terms before reuse.

## Publication checklist

- [x] README, architecture, working paper, interview notes, and resume evidence
- [x] Real-data manifest, held-out results, and negative finding
- [x] Independent review and remediation record
- [x] CI, dependency lock, static checks, tests, benchmark smoke, and secret scan
- [x] No raw data or credentials in the repository
- [x] Final ProjectForge publication-stage validator and complete quality gate
- [ ] GitHub Actions run after push
- [ ] Public repository, release tag, and profile synchronization
