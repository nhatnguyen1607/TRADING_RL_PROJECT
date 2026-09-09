# TASK_STATUS.md

## Current research state

State: `BASELINE_FROZEN`

Last updated: 2026-09-09
Updated by: Codex
Current branch: main
Current HEAD: See the governance commit containing this status; historical research identity remains separate below.

---

## Phase checklist

- [x] Baseline frozen
- [ ] Repository capability map completed
- [ ] No-lookahead/data-leakage audit completed
- [ ] Walk-forward evaluation framework completed
- [ ] Multi-seed infrastructure completed
- [ ] Strong classical baselines completed
- [ ] Adaptive cost-aware meta-gate completed
- [ ] Dynamic relation context completed
- [ ] Explicit cash audit completed
- [ ] Enhanced friction scenarios completed
- [ ] Feature ablations completed
- [ ] Smoke tests completed
- [ ] Historical baseline regression passed
- [ ] Full experiments completed
- [ ] Statistical comparison completed
- [ ] Research conclusion updated

---

## Frozen baseline identity

ORIGINAL_RESEARCH_HEAD_SHA=40da5866d145765e2d21c0c2dbfde036a1bc9fff
ORIGINAL_RESEARCH_BRANCH=main
ORIGINAL_RESEARCH_GIT_STATUS=Historical pre-upgrade research commit preserved
HOUSEKEEPING_COMMIT_SHA=2440a2934bc0fdb4387cac0b0106c6fd60cb1b19
ARTIFACT_IGNORE_COMMIT_SHA=bebb5a0747e68b8c5d6ba7ce8aa6c88e64f28b88
CONTEXT_SCAFFOLD_COMMIT_SHA=ddd1a907744740ba4bb039625e3b3e672c9886ee
UPGRADE_BRANCH_START_SHA=PENDING
PRE_UPGRADE_BASELINE_TAG=pre-upgrade-paper-baseline-20260909
PRE_UPGRADE_BASELINE_ARCHIVE=artifacts/baseline_pre_upgrade
PRE_UPGRADE_RESULT_SOURCE=RAW_TRADE_LOG_EVIDENCE + CONFIG_SOURCE_SNAPSHOT + DATA_HASH_EVIDENCE + METRIC_RECOMPUTATION + OFFLINE_ENSEMBLE_REPLAY
PRE_UPGRADE_REPRODUCIBILITY_VERDICT=BASELINE_EVIDENCE_SUFFICIENT_WITHOUT_RETRAIN

---

## Current phase

Phase: Phase 0 - preserve and reconcile historical paper evidence
Verdict: BASELINE_FROZEN (saved result evidence; not end-to-end training reproducibility)
Starting SHA: ddd1a907744740ba4bb039625e3b3e672c9886ee
Ending SHA: The governance commit containing this status. No self-referential SHA commit is required.

### Goal

Preserve the original source, recoverable datasets/configs, saved results and reports, and independently reconcile Meta+Options and fixed 50/50 metrics without changing research code or retraining.

### Existing capability audit

RESEARCH_CODE_MATCH=YES against 40da5866d145765e2d21c0c2dbfde036a1bc9fff. The selected positive DQN/AC logs are documented reproductions from archived_runs/positive_baseline_8a2018b. Fixed, options and Meta offline recombination already exist and were replayed unchanged; no upgrade capability was implemented.

### Changes

Local ignored archive created, including complete results/reports/archived-positive-baseline copies, current config/execution sources, source snapshots, data/environment inventories, independent reconciliation and SHA256 evidence. Historical evidence was not overwritten. Only this governance status is committed. Local annotated baseline tag points to ORIGINAL_RESEARCH_HEAD_SHA.

### Tests

- Canonical source archive: all 34 files match original Git blobs byte for byte.
- SHA256 verification: 375 file entries and 174 source/archive copy pairs passed; original files unchanged except authorized governance status.
- Independent CSV accounting: multiplicative equity reconstruction agrees within 2.1e-11 USD.
- Unchanged historical fixed/options/Meta offline replay: dates agree; maximum equity deviation below 2e-12 USD.
- Historical summary metric function reproduces saved Meta/fixed headline metrics within 1e-7.
- No training, checkpoint replay, bootstrap re-estimation, walk-forward evaluation or upgrade experiment was run.

### Artifacts

- artifacts/baseline_pre_upgrade/BASELINE_MANIFEST.md
- artifacts/baseline_pre_upgrade/baseline_manifest.json
- artifacts/baseline_pre_upgrade/source_snapshot/original_research_40da5866_blob_exact.tar.gz
- artifacts/baseline_pre_upgrade/data_manifest/DATA_MANIFEST.csv
- artifacts/baseline_pre_upgrade/hashes/SHA256SUMS.csv
- artifacts/baseline_pre_upgrade/reconciliation/META_METRIC_RECONCILIATION.md
- artifacts/baseline_pre_upgrade/reconciliation/FIXED_50_50_METRIC_RECONCILIATION.md
- artifacts/baseline_pre_upgrade/reproduction/OFFLINE_REPLAY.json

### Metrics

Meta: 360 rows, 2021-07-28 to 2022-12-29; initial capital 10000; logged final 10732.185384211663; additive-return reconstruction 10732.238062387141; Sharpe 0.704473757554; Sortino 1.076675605435; logged-equity max DD -5.4503603643%; mean turnover 7.2815760460%; mean options weight 11.9510197360%.

Fixed 50/50: logged final 10735.689116689588; additive-return reconstruction 10735.759624158647; Sharpe 0.695260996261; Sortino 1.066727111864; logged-equity max DD -5.4562800312%.

Reconciliation: DIFFERENT_RECOMPUTATION_PATH. Logged equity compounds (1+gross_return)*(1-cost), while logged Portfolio_Return is gross_return-cost. Summary compounds the latter, omitting the gross_return*cost cross-term. Preserve both definitions and all saved values.

### Negative results

Historical adaptive, macro, HedgeGraph/template/shield and other negative ablation summaries remain preserved. No new research result was generated.

### Limitations

HISTORICAL_CHECKPOINT_STATUS=NOT_AVAILABLE. Freeze is sufficient for saved-result evidence and offline recombination, not deterministic expert retraining. DATA_SOURCE_NOT_FULLY_RECOVERED applies to exact historical Yahoo OHLCV/VIX/macro downloads and cleaned/scaled training panels. Local fallback/input hashes are recovered, but training-time source selection and exact train/validation dates remain unknown. Current environment capture is not the historical environment lock.

The 1.925 GB SPY options input is preserved by hash and path, not copied. Archive and tag remain local and unpushed. Missing SAC/macro/HedgeGraph raw logs limit those comparators to summary evidence. Summary RUN_SPECS omits saved Meta/options rows; headline calculation path matches, full generation invocation is not recovered. Paper Markdown uses 10732.24; the CITA DOCX contains both 10732.24 and 10732.19. The supplied cross-check uses 10732.19. No manuscript value was changed. Macro AC Sharpe discrepancy (-0.1448 vs -0.1446) remains unresolved without its raw log.

Paper walk-forward/no-lookahead claims are not certified: inspected code uses one chronological split, and scaler fitting includes the validation portion. These are later audit topics; no source correction was made.

### Blockers

No blocker to preserving the historical saved-result baseline. Full training reproducibility remains unverified for the reasons above.

### Next action

GO_FOR_REPO_CAPABILITY_AUDIT. Await the next phase instruction. Do not create an upgrade branch or start implementation/experiments yet.

---

## Upgrade idea registry

| Idea | Existing status | Evidence | Planned action |
|---|---|---|---|
| Fixed DQN/AC ensemble | Known existing | Audit repo | Preserve |
| Historical adaptive blend | Known negative ablation | Audit repo | Do not duplicate |
| Bounded options overlay | Known existing | Audit repo | Preserve/validate |
| Macro-regime branch | Known negative ablation | Audit repo | Preserve as evidence |
| HedgeGraph hard templates | Known negative ablation | Audit repo | Do not repeat |
| Adaptive cost-aware meta-gate | Planned delta | TBD | Implement after audits |
| Dynamic relation context | Planned delta | TBD | Implement after audits |
| Walk-forward | Audit needed | TBD | Add if absent |
| Multi-seed robustness | Audit needed | TBD | Add if absent |
| 1/N | Audit needed | TBD | Add if absent |
| Risk Parity | Audit needed | TBD | Add if absent |
| Min Variance | Audit needed | TBD | Add if absent |
| Explicit cash | Audit needed | TBD | Add only if absent |
| Enhanced friction scenarios | Audit needed | TBD | Add only if absent |
