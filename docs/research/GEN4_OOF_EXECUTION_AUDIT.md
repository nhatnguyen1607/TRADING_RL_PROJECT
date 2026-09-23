# Gen4 auxiliary OOF execution audit

Date: 2026-09-23. Starting HEAD: cdf1d2ff1837a158d4a21463e7fb49c64bc5404b. This execution-only commit supplies the code identity; the postcommit immutable manifest records its full SHA before any research epoch.

## Scope and reuse

EXISTS_BUT_PARTIAL: extend existing registry/OS-lock/chronological-prefix infrastructure. Reuse gen3_execution.fit_hold, HoldDQNAgent, HoldPortfolioEnv and unchanged fit_expert directly. No gate implementation, gate objective, method change or portfolio comparison. The observational Gen3 trace is omitted; the existing synthetic parity regression proves it does not change learning or RNG state. Auxiliary training writes loss/step history with validation=None, never performance summaries. evaluate_agent emits individual canonical ledger rows for later OOF objectives; no ledger_metrics, Sharpe, return summary or candidate ranking is called.

The frozen planning CSV remains untouched. All500 logical cells/200 physical identities verified against actual Panel A chronology, exact scaler values/index/rows, data/config/seed and method hashes. Registry/hash audit reconfirmed DQN130 required/30 reusable/100 new, AC70 required/70 reusable/0 new. No reclassification. AC mismatch is a hard stop; a failed DQN reuse claim would be transparently recorded as missing in the manifest before execution. All50 final DQN and50 final AC checkpoints are recorded and hash checked before and after auxiliary execution.

The implementation uses the matrix's physical key and recomputes its complete semantic identity. New fit keys additionally hash purpose,method,prefix,seed,lambda,config,scaler,data and execution manifest. Logical consumers share exact-compatible physical artifacts. Outer lambda policy and retrospective hyperparameter-selection limitations remain exactly as preregistered.

## Safety and recovery

All writes are isolated under artifacts/upgrade_v1/gen4_residual_metagate/oof_experts/. Existing source directories are read only. One coordinator OS lock, four workers and per-semantic-fit/prediction locks. Completed registry artifacts reused; duplicate completions rejected. Dead partial attempts preserved, hash inventoried and completed FAILED with technical reason/PURPOSE/RERUN_AUTHORIZED before identical-key retry. Live creators block retries. Performance retrains fixed at0. No automatic method repair or code change. A technical failure stops the coordinator and records the exception; an explicitly resumed invocation reuses verified completions.

All fits finish before prediction materialization. Prediction generation resets each annual block with the existing expert/environment semantics and drops its first row exactly as the existing OOF contract. Every retained row must satisfy train_end < prediction_date = decision_cutoff < execution_date <= each consumer's outer_train_end. No train-period row is emitted. Prediction artifacts include allocations,cutoffs,fit/config/scaler/data/code hashes,seed,lambda and consumer aliases. Both fit and prediction work are resumable.

After verification of200 sources,200 physical prediction artifacts and500 logical cells, finish writes an immutable OOF_COVERAGE_COMPLETE.json receipt, checks the100 final expert hashes, then writes GEN4_OOF_COVERAGE_COMPLETION.md and updates TASK_STATUS. No gate continuation exists. The completion documentation may make the worktree dirty only after all worker processes have exited; it never changes execution identity during research. Final documentation commit is a separate subsequent action.

## Validation

131 tests PASS before execution commit:24 new auxiliary safety tests plus107 existing V1/V2/V3 regressions. All research-like test fits use manufactured2010 arrays in temporary directories, never actual research outcomes. Tests cover matrix cardinality/duplicates,lambda aliases,source reuse/config mismatch,AC training rejection,nine actions/HOLD ties,deterministic initialization,prefix/scaler future perturbation,strict OOF/equality rejection,provenance,2025 rejection,artifact isolation,final checkpoint mutation,forbidden gate/performance APIs,registry reuse,dead/live creator recovery,duplicate completions,OS lock exclusion,and synthetic100-epoch checkpoint/prediction/reuse with performance computation patched to raise. Existing authoritative-data/lockbox tests passed; their fabricated timestamp opt-in fixtures do not open real2025 data.

After this commit rerun the entire131-test suite, then freeze and validate manifest. Runtime must match the exact frozen Gen3 Python/Torch/NumPy/Pandas/psutil versions and interpreter. No install/upgrade.

## Commands and stop boundary

Interpreter: C:\Users\ADMIN\anaconda3\python.exe

    python -m unittest discover -s tests/v1 -t . -q
    python -u -m scripts.run_gen4_oof --stage audit
    python -u -m scripts.run_gen4_oof --stage freeze
    python -u -m scripts.run_gen4_oof --stage run --workers 4

Use the absolute interpreter above. Manifest: artifacts/upgrade_v1/gen4_residual_metagate/oof_experts/manifests/GEN4_OOF_AUXILIARY_MANIFEST.json and .sha256. Append-only launch/failure/completion receipts are separate from the mutable COORDINATOR.json monitor. Launch stdout/stderr go to new timestamped receipt logs. Return immediately after verified training starts, leaving the coordinator running as requested.

FINAL_LOCKBOX_2025=CLOSED; strategy_metric_access_count=0. No Gen4 performance accessed. Gen4 gate implementation/training NOT_STARTED. No push. Original research SHA40da5866d145765e2d21c0c2dbfde036a1bc9fff remains immutable.
