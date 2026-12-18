# Engineering milestone plan

Complete this plan after scope classification and before implementation. The
runtime lifecycle is `planned` -> `in_progress` -> `implemented` -> `validated`
-> `committed` -> `verified`. Select only milestones justified by this
project's actual scope; do not create work to fill a contribution target.

| ID | Milestone | Applicable | Dependencies | Applicability rationale | Validation command/evidence | Commit | Status | Commit rationale |
|---|---|---|---|---|---|---|---|---|
| M01 | Architecture and specification | yes | | | | | planned | |
| M02 | Core data structures | no | M01 | | | | not_applicable | |
| M03 | Domain models and invariants | no | M01 | | | | not_applicable | |
| M04 | Algorithms and analytical methods | no | M02,M03 | | | | not_applicable | |
| M05 | Core implementation | yes | M01 | | | | planned | |
| M06 | Persistence and migrations | no | M01 | | | | not_applicable | |
| M07 | API contracts and schemas | no | M01 | | | | not_applicable | |
| M08 | External integrations | no | M01 | | | | not_applicable | |
| M09 | Error handling and observability | yes | M05 | | | | planned | |
| M10 | Security controls and threat remediation | yes | M05 | | | | planned | |
| M11 | Unit testing | yes | M05 | | | | planned | |
| M12 | Integration testing | no | M05 | | | | not_applicable | |
| M13 | Property-based testing | no | M05 | | | | not_applicable | |
| M14 | Failure recovery and idempotency | no | M05 | | | | not_applicable | |
| M15 | Performance optimization | no | M05 | | | | not_applicable | |
| M16 | Reproducible benchmarking | no | M05 | | | | not_applicable | |
| M17 | Frontend functionality | no | M05 | | | | not_applicable | |
| M18 | Accessibility and browser validation | no | M17 | | | | not_applicable | |
| M19 | Documentation and architecture guide | yes | M01,M05 | | | | planned | |
| M20 | CI/CD and release automation | yes | M05,M10,M11 | | | | planned | |
| M21 | Independent review remediation | yes | M05,M10,M11,M20 | | | | planned | |
| M22 | Release preparation and publication evidence | yes | M21 | | | | planned | |

## Commit contract

Use `scripts/milestone_checkpoint.py` for each lifecycle transition. It writes
`.projectforge/MILESTONE_EVENTS.jsonl`, updates this ledger, and records a
status handoff. The command never creates a Git commit: commit the validated
implementation, then record `committed` with the actual hash immediately.

Each verified row must name one coherent non-empty commit and link to focused
validation evidence. A commit may cover multiple rows only when the changes are
technically inseparable and independently explainable; record `shared: ...` or
`inseparable: ...` in the final column and provide implementation paths during
the `implemented` checkpoint. Never split trivial edits, create empty commits,
backdate work, or commit a milestone whose required validation is absent.

## Session handoff

Update `.projectforge/STATUS.md` after each committed milestone with the phase,
validation result, commit, remaining blockers, and next milestone. Update
`.projectforge/DECISIONS.md` when the milestone changes architecture, scope,
dependencies, or risk.
