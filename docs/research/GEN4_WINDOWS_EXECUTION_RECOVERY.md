# Gen4 technical execution recovery - 2026-09-24

## Failure evidence

Original execution SHA: 77e0f8782f96ef6781e2d4fe85332dc62f73ded6.
Training manifest remains immutable: 389c50e48a4ebd34dc0d219c0bb6c6cfffbf237604d49f065a1278d2a8473444.

First launch PID26952 created ten fold0 attempts, each failing in the operational optimizer post-hook after its first Adam step when writing FIRST_OPTIMIZER_STEP.json. Absolute path length was262-263 characters. The Windows filesystem rejected creation. No gate checkpoint, completed fit, stored objective history, evaluation or performance summary was produced. All ten FAILED receipts and files were preserved. Queue dispatch meant more work started before the coordinator received the failure; no experiment result motivated this behavior.

A filesystem-only probe confirmed that an R: SUBST alias could create the long file, without moving artifacts or changing source/manifest. Retry PID10056 then exposed a second Windows behavior: pathlib.resolve added the extended-path prefix only to the long destination, so the immutable registry's direct-child guard rejected it. All ten retry attempts failed with that guard; all are preserved. The short-path workaround is abandoned. Both coordinators exited; there is no concurrent research worker during repair.

## Minimal execution repair

Rename the operational receipt to STEP1.json. Do not modify the canonical registry, model, optimizer, loss, gate, folds/seeds, source data, final experts, preregistration, statistics or success rules. A regression constructs an actual239-character run directory, executes a synthetic Adam step and verifies the registry accepts the new short receipt, while the old filename would exceed260. Observer parity remains tested.

The original research-training manifest is never rewritten or relabeled. A separate immutable WINDOWS_RECEIPT_EXECUTION_PATCH.json records original/new execution SHAs, original manifest SHA, original/patched hashes of only gen4_execution.py and its execution tests, preserved failure receipts and unchanged method hashes. Runtime acceptance requires the new commit's parent to be exactly the original execution commit; all other manifest-pinned files remain byte-identical. The runtime metadata records the actual patched code SHA and the original code lineage. Semantic keys continue to use the original manifest hash and exact original research configuration. Retry identity checks accept only the explicit two-commit lineage; fold,seed,model,config and dataset equality remain mandatory. Tests reject arbitrary code lineage, changed seeds/configs, method-file overrides and a mutated manifest.

Run the complete regression suite on the patch commit before restart. Restart through the original D:/trading_rl_project working directory and exact approved interpreter, with one coordinator/four workers and new logs. Existing failed attempts remain immutable. Technical rerun count includes replacement attempts from both retry waves; performance retrains remain0. There is no performance-driven change.

## Scientific status

REAL_OPTIMIZER_STEPS_STARTED=YES_BEFORE_RECEIPT_FAILURE
COMPLETE_GATE_FITS_AT_REPAIR=0
FAILED_ATTEMPTS_PRESERVED=20
PERFORMANCE_SUMMARY_ACCESSED_DURING_FIT=NO
RETRAINS_DUE_TO_PERFORMANCE=0
FINAL_LOCKBOX_2025=CLOSED
strategy_metric_access_count=0
PUSH_STATUS=NOT_PUSHED

Original research identity remains40da5866d145765e2d21c0c2dbfde036a1bc9fff. Results remain POST_DEVELOPMENT_EXPLORATORY_EVIDENCE. Technical recovery is authorized by the task's filesystem/environment/deterministic execution bug policy; it grants no method amendment or lockbox access.
