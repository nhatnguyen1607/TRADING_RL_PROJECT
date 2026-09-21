# Gen3 execution infrastructure audit (2026-09-21)

Classification: EXISTS_BUT_PARTIAL -> execution support for the previously verified HOLD implementation. This phase adds orchestration, provenance, recovery, saved-ledger reporting and tests; it introduces no research method. User explicitly authorized the 100 research fits and subsequent development reporting on 2026-09-21.

Frozen implementation: 69c12f00fc53576872b77d70d081e22dee568f7b. Original paper code: 40da5866d145765e2d21c0c2dbfde036a1bc9fff. The design, preregistration and implementation audit remain unchanged. The execution commit containing this document becomes the experiment code identity after postcommit tests pass; the immutable manifest records its exact SHA.

## Execution

Use C:\Users\ADMIN\anaconda3\python.exe only. Stable namespace: artifacts/upgrade_v1/gen3_hold_dqn/generation3_hold_dqn_v1. Commands:

- python -m scripts.run_gen3_hold_dqn --dry-run
- python -u -m scripts.run_gen3_hold_dqn --stage freeze
- python -u -m scripts.run_gen3_hold_dqn --stage run --workers 4

One OS byte-range coordinator lock and one lock per semantic run prevent duplicate creators. PID plus creation time distinguish live owners from recycled PIDs. RunRegistry verifies completion hashes; counts of checkpoint files are not evidence. Dead incomplete attempts retain every file, receive a technical failure audit and FAILED receipt, then use a new run directory linked to the failure with identical config/seed/data/git. COMPLETE runs are reused. Performance retries are rejected. Source corruption, mismatches and unrecognized failures stop execution.

Order: folds 0..4, PRIMARY then HOLD_ONLY, fixed ten seeds. All 100 fit receipts must verify before TRAINING_COMPLETE.json is frozen. No validation selection or development metric computation occurs in fitting. Monitor/console expose stage, fold, method, seed, epoch, elapsed time and completion only. Training decision traces contain the preregistered Q/action/reward/accounting fields; these are never used to intervene in the fixed fit.

The fit function is the existing fit_expert code object bound to a private globals dictionary whose only dependency substitution is the approved HoldDQNAgent factory. No shared module globals, learner loop, optimizer, replay, reward or accounting math change. The observational Q forward uses no gradients/RNG; a private copy of Python RNG determines the exploration flag without consuming its global stream. Synthetic parity tests compare traced/untraced actions, replay rewards, full policy/target parameters, histories and RNG states after 100 tiny synthetic epochs. Training trace episode numbers are 1..100, because the inherited seed helper resets the environment before epoch 1; evaluation episode is 0.

## Source and manifest gates

Read-only reuse probe verified 275 comparator ledger references (225 original/Gen2 baseline records plus 50 AC streams) and 150 fit/checkpoint references (50 V1 DQN, 50 AC, 50 selected V2). No comparator metrics were summarized during that probe. All five inherited selection hashes must match the preregistration. Prefix scalers are compared with a read-only prefix refit for exact feature/mean/scale/index identity. Freeze verifies original code blobs, code/config/data/receipt/checkpoint identities and records library versions, preprocessing, all source receipts and exact method/seed/fold/statistical definitions. Manifest and hash sidecar are immutable before the first research epoch.

## Evaluation/report

After 100 fits, evaluate 50 primary and 50 HOLD_ONLY streams and construct 50 fixed G0-V3 streams with frozen AC. The 375-record report retains all 225 comparators read-only. Five paired comparisons call the existing moving-block statistic (20/1000/42, equal fold weights), with round-trip float CSV parsing. Expert paired-median gates and ensemble marginal-median cost/turnover/DD gates remain distinct. Frozen legacy guards are retained; classical risk-adjusted classification is separate. No HOLD_ONLY result can replace primary.

Mechanism tables exclude terminal-cancelled rows; canonical metrics include them. Streaks and transition matrices stay within each seed/fold. Q/advantage distributions and seed -> fold -> equal-fold summaries are separate from pooled transition counts. Economic diagnostics link each action to the following scored row, including that row's actual costs; they do not attribute causal effects. Empty conditional groups remain NA. Reports are independently regenerated into two new directories and compared by every artifact hash. Only after reproducibility PASS and all primary eligibility gates pass can a candidate method lock be written. No final fit or 2025 evaluation exists in this runner.

## Validation and limits

Precommit suite: 107 tests PASS (95 existing +12 execution tests). Execution tests (learner parity, synthetic checkpoint/evaluation/reuse, dead/live owner recovery, immutable identity, technical-only retry, key locking, all100 evaluation gate, paired/marginal estimands, ablation exclusion and two independently generated synthetic reports). Evidence lives under artifacts/upgrade_v1/gen3_hold_dqn/execution_preflight_20260921/. The full suite must also pass after the execution commit and before freezing/launching.

Synthetic report orchestration tests use two bootstrap draws for speed; research code is fixed at 1000 and the unchanged statistical suite tests that estimator independently. Software tests provide no evidence of research performance. Training is a long CPU task; interruption may require rerunning the same --stage run command to restart audited incomplete fits. Canonical partial/corrupt output never gets silently overwritten. COORDINATOR.json is a mutable monitor only; launch, failure, fit, completion, manifest and report evidence are immutable. Future report outcomes are authoritative only after REPORT_REPRODUCIBILITY.json says PASS.

2020-2024 remains post-Phase5/Gen2 development evidence, not independent confirmation. FINAL_LOCKBOX_2025=CLOSED; strategy_metric_access_count=0. No push.
