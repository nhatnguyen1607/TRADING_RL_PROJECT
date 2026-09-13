# Generation 2 execution infrastructure

This is an execution-only addition to frozen implementation2b33b3e783dda7e211fc991c3216aae7077960f5. It does not amend GEN2_DQN_PREREGISTRATION.md or GEN2_DQN_DESIGN.md. Original paper identity remains40da5866d145765e2d21c0c2dbfde036a1bc9fff.

User clarification: lambda0 is comparator only. A=.0005/B=.001 are eligible. All infeasible folds select A/B only diagnostically and disqualify overall success. No control fallback. Manifest records the full interpretation before training.

## Execution

Use C:\Users\ADMIN\anaconda3\python.exe from the repository root, one coordinator only:

```powershell
& 'C:\Users\ADMIN\anaconda3\python.exe' -u -m scripts.run_gen2_dqn --stage freeze --workers 4
& 'C:\Users\ADMIN\anaconda3\python.exe' -u -m scripts.run_gen2_dqn --stage run --workers 4
```

The frozen manifest owns code/data/preregistration hashes, five folds, ten seeds, A/B,50 reused DQN controls,50 frozen AC checkpoints and deterministic baseline source identities. One OS file lock excludes a second coordinator. No lockbox option exists. Each fit receives fixed100 epochs; every seed has one unique key per candidate/fold. Validation chooses a single lambda across ten seeds before selected outer test. G0 consumes only pre-materialized streams. Source scalers are reused only after train-prefix identity verification.

Generation2-owned EXPERIMENT_MANIFEST.json, COORDINATOR_STATUS.json, GEN2_FOLD_*_SELECTION.json, fold*_test_index.json and report_v1_deterministic/ are the live evidence. The report index references unchanged Phase5 control/classical ledgers without copying or relabeling their provenance. No existing research artifact is written.

## Verification and recovery

Run tests with the exact interpreter and `-m unittest discover -s tests/v1 -t . -v`. Synthetic tests exercise A/B ties, infeasible diagnostic disqualification, no control fallback, incomplete/nonfinite seeds, outer selection guard, unfinished-run refusal, checkpoint serialization/reuse, fixed G0 and action diagnostics. Existing lambda0 equivalence/accounting/lockbox tests remain required.

On technical failure the coordinator records TECHNICAL_FAILURE and stops; pending jobs are cancelled and already running workers finish. Completed artifacts are immutable. Unfinished or failed keys are never silently retrained. An explicit failure audit and documented repair is required before recovery. Do not rerun for weak performance. Do not edit tracked files while a coordinator runs: manifest validation requires its exact clean commit.

Reports recompute existing paired moving-block bootstrap20/1000/42, equal-fold weighting, and verify byte identity on a second generation. Full matrix225 and100 completed new fits required. All feasibility flags enter the expert and ensemble gates. Only both passing creates a future-method candidate lock; it does not execute a final fit or open2025.

Action-switch distance>.70 is a prespecified descriptive diagnostic. P on inference logs has no applied reward/cash penalty; the report labels -100*lambda*P as potential training contribution. Daily diagnostic CSVs retain every observation. All results are POST-PHASE5 DEVELOPMENT EVIDENCE.2025 remains CLOSED, strategy_metric_access_count=0. No push.

Verification before research launch:57 tests PASS, including7 execution-specific synthetic tests and existing lockbox/lambda0 regression coverage.
