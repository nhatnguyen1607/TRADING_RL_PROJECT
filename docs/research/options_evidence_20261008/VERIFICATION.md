# Verification and preservation

**PASS_WITH_LIMITATIONS.** Scientific selection remains NO_CANDIDATE; independent-test status BLOCKED.

| Requirement | Change or check | Evidence | Status / limit |
|---|---|---|---|
| Private versus ensemble account | Explicit input substitution diagnostic; no private proposal-book mutation | test_state_substitution; ACCOUNT_EXAMPLE;40 private parity runs and40 feedback replays | PASS; not a fully shared-book implementation |
| Score causality and cap | Adversarial current/future return mutations, exact negative cap threshold, new zero-evidence rule | test_score_lag_adversarial; positive gate lag/warmup/cap tests | PASS; checkpoint selection itself reused future-to-2020 validation |
| Availability/calendar/scaler | Existing as-of/prefix/quote-age/calendar/train-only tests retained | 48-test receipt, CARRY_EXAMPLE, immutable split/scaler hashes | PASS under explicit timing assumptions; vendor delivery/revision UNKNOWN |
| Smoothing and net ledger | Strict delta/risky capacity, fee preview, terminal cancellation, source targets replay | test_options_assumed/protocol;230 saved-log checks | PASS for target-weight ledger; drift accounting caveat persists |
| Incremental cost guard | Synthetic tiny benefit rejected at nonzero fee, accepted with zero fee; no preview mutation | test_cost_filter_fraction_units_preview_no_mutation | PASS; realized cumulative cost still exceeds incumbent |
| Seed/config matching | Checkpoint metadata/hash, sequence seed/calendar, frozen source/config comparison | CHECKPOINT_LINEAGE; candidate mismatch test; source manifests | PASS;25 original selected checkpoints unchanged |
| Replay every delivered log |180 diagnostic logs independently reconstructed;50 expert neural passes;40 feedback ensemble re-queries;50 candidate/comparator logs reconstructed,10 gate double passes plus final gate checks | diagnostic REPLAY_CHECKS; CANDIDATE_REPLAY; FINAL_REPLAY_CHECKS | PASS; float64 accounting tolerance <=1e-10 absolute/1e-12 relative, saved gate arrays exact |
| Bootstrap | Vectorized computation matches reference for blocks10/20/40 on independent fixtures | test_vector_bootstrap_reference_parity_all_blocks; CI CSVs | PASS; conditional fixed-policy/reused-history inference only |
| Preserved evidence | All373 original SHA256 match, original research HEAD40da5866d145765e2d21c0c2dbfde036a1bc9fff; all1452 additional protected entries match | DIAGNOSTIC_LOCK protected map; FINAL_REPLAY_RECEIPT; source/input hashes | PASS; no baseline/CORE48/Table2 artifact overwritten |
| Word/reviewer | No Word write; original Word path absent, separate reviewer file not supplied | Scope recorded in audit | No claim of hashing an unavailable external Word/review |
| Holdout | Raw source hash and prior full-file coverage audited; no new source found | INDEPENDENT_AUDIT_RECEIPT | BLOCKED; no2025 access, outside acquisition or push |

43 diagnostic tests passed before diagnostic execution;48 tests (same43 plus5 new candidate tests) passed before candidate execution. These are48 distinct tests, not91. Earlier narrow passes are not counted again. Exact commands/outputs in the two TEST_RECEIPT/OUTPUT pairs. RERUN.ps1 syntax parsed successfully; all constituent experiment/replay commands were actually executed. The entire convenience script was not rerun merely to duplicate completed experiments. No hardware/GPU bottleneck: CPU PyTorch, one inference thread, no training; environment versions in ENVIRONMENT.json.

Measured stage durations (some phases ran concurrently; do not treat their sum as end-to-end elapsed time):

| stage                     |   seconds |
|:--------------------------|----------:|
| diagnostic                |  329.922  |
| checkpoint_and_log_replay |  204.316  |
| candidate                 |   66.7327 |
| final_replay              |   40.4967 |
| diagnostic_software       |  118.47   |
| candidate_software        |   86.9539 |

No pilot/training budget was used in this replay-only phase. Hash verification time is included in experiment/replay receipts. Candidate outcomes were opened after the candidate lock; old source/input/spec hashes remain identical. SOURCE/OPEN receipts record execution SHAs and UTC times; later reporting additions do not change scientific code or criteria.

Output artifacts are local and versioned under artifacts/options_evidence_20261008. They are ignored by Git, so the committed manifest records their hashes and locations; copying the Git branch alone does not include checkpoints/data/logs. Preserve the artifact directory alongside the commit. Reports/CSV summaries/manifests are committed. RERUN.ps1 requires the existing frozen source data and25 checkpoints and writes a fresh namespace. No uploads or redistribution occurred.
