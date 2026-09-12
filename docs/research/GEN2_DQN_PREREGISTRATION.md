# Generation 2 DQN preregistration ? generation2_dqn_gap_v1

STATUS=DESIGN_PREREGISTRATION. GEN2_EXPERIMENTS=NOT_STARTED. Freeze this document in the documentation commit before any Gen2 training, performance computation or candidate selection. Changes after outcomes require a new version and a disclosed reason, never silent edits. Starting code identity5b034c2ddb995560e555ad3e62515b3104dd29a1; branch research/adaptive-meta-upgrade-v1. The commit containing this document is the design/preregistration identity; future implementation SHA is recorded separately.

## Question, hypothesis and interpretation

Can a train-time penalty on unexecuted desired DQN reallocation improve net expert performance and fixed50/50 ensemble performance without material drawdown deterioration? Phase5 exposed weak RL performance and DQN cost/turnover. The refined observable intervention tests excess target distance beyond one-step execution, not action-index distance or hidden previous-target differences. See GEN2_DQN_DESIGN.md for exact audited semantics, counterexample and limitations.

Generation2 is motivated by inspected Phase5 outcomes. All2020-2024 outer results are POST_PHASE5 DEVELOPMENT DATA / POST-PHASE5 METHOD DEVELOPMENT, not untouched evidence or independent confirmation. This preregistration prevents within-generation outcome-driven changes; it cannot undo earlier inspection.2025 remains the only untouched final lockbox, unavailable throughout design/implementation/development. No lock may be created in this task.

## Intervention and candidates (frozen)

For current holdings w, raw existing template q and exact existing smoothed target u, define P=max(0,L1(q-w)-L1(u-w)), zero on terminal cancelled orders. Train replay reward r_train=r_base-100*lambda_change*P, after existing base clipping; no second clipping. Environment ledger/fees/metrics unchanged; evaluation greedy policy only with no extra action penalty. P is not charged as transaction cost. No hidden target memory, new features, architecture or risk terms. V1 already contains realized fee and explicit .005 turnover penalty; those coefficients stay fixed.

| Candidate | lambda_change (inside the unscaled reward convention) | Actual multiplier on P in replay reward | Status |
|---|---:|---:|---|
| DQN-V1 | 0 | 0 | unchanged baseline; not a new candidate |
| DQN-V2-A | 0.0005 | 0.05 | small structural gap penalty |
| DQN-V2-B | 0.0010 | 0.10 | moderate structural gap penalty |

No candidate C. The values are fixed fractions0.5x and1x the existing fee coefficient0.001, purely an outcome-independent scale convention, not an estimate of cost or fitted optimal penalty. They are10% and20% of the existing .005 realized-turnover coefficient but act on a different quantity. With P<=1.4 they subtract at most0.07/0.14 reward units. No calibration search, new performance inspection or seed search informed these values. Larger penalties, modified formulas or added candidates are outside this registration.

All other DQN settings are those in GEN2_DQN_DESIGN.md: fixed100 epochs, final checkpoint; no early stopping, checkpoint cherry-picking, optional train+validation refit or hidden warm-start. AC is frozen. Primary ensemble is G0-V2=.5*frozenAC+.5*validation-selected DQN-V2 using unchanged canonical execution/smoothing. G0-V1 uses matched DQN-V1 and the same frozen AC. Adaptive gates G1-G5 and residual gates are not active candidates.

## Data, folds, seeds and schedule

Use authoritative Panel A SHA2566272bdfa13104f898262abdcbe6851adc5b1b58007071304f99452dc3c06fcea; active Phase4 manifest SHA256a45c9a6ebec55a0dc6e171c6b1fe9e9b7658fad7287c3bb20a9b367f7ffc7538. No new download, new feature, revised vintage or dataset selection. Development-only loader stops at2024. Preserve48 expert technical columns, train-only scaler,30-session windows and causal next-close accounting.

Fixed seeds in order: [42,7,13,21,37,61,73,89,101,137]. All10 required; fewer seeds are incomplete, not an acceptable primary result. Five original folds, exact dates:

```csv
fold_id,train_start,train_end,validation_start,validation_end,test_start,test_end,train_n,val_n,test_n
0,2015-03-31,2018-12-31,2019-01-02,2019-12-31,2020-01-02,2020-12-31,946,252,253
1,2015-03-31,2019-12-31,2020-01-02,2020-12-31,2021-01-04,2021-12-31,1198,253,252
2,2015-03-31,2020-12-31,2021-01-04,2021-12-31,2022-01-03,2022-12-30,1451,252,251
3,2015-03-31,2021-12-31,2022-01-03,2022-12-30,2023-01-03,2023-12-29,1703,251,250
4,2015-03-31,2022-12-30,2023-01-03,2023-12-29,2024-01-02,2024-12-31,1954,250,252

```

Train only each fold's training prefix (2018..2022 endpoints), same within-prefix episode start/context as Phase5. Validation is transformed with the train-only scaler. Use the final100th epoch without checkpoint selection; validation chooses lambda only. No MetaGate OOF fitting is needed because there is no learned ensemble controller. Preserve all original temporal boundaries and independent reset conventions.

Future run plan:50 newly registered Gen2 DQN-V1 baseline fits and100 regularized fits (2x5x10), all from the same seeded initialization rule. These are new isolated control runs, not overwrites or continuations of Phase5 runs. Baseline algorithm is unchanged; differences from preserved Phase5 corresponding V1 traces must be explained as environment/implementation issues before interpreting results. Fifty matching frozen AC checkpoint parameter snapshots may be imported byte-for-byte into Gen2-owned immutable import records (source hash, source prefix/seed, original training provenance); AC is never retrained. No Phase5 completion is relabeled as a Gen2 completion, and no Phase5 path is a Gen2 output destination. Reading frozen AC to create a verified import is the sole necessary frozen-expert input dependency.

After validation locks, primary test matrix225 runs:50 DQN-V1,50 selected DQN-V2,50 G0-V1,50 G0-V2 and25 classical (5 methods x5 folds). Unselected V2 candidates are not evaluated on outer test. If a fold has no feasible regularized candidate, its deterministic diagnostic choice below can be evaluated but is ineligible for overall success. No new expert fit begins merely because report/reuse failed; registry completion and technical rerun policy govern recovery.

## Validation-only lambda selection

For each fold, finish all10 seeds for V1,A,B. Require finite canonical metrics, verified hashes, same dates/accounting and complete runs; any missing/nonfinite/corrupt computation stops that fold for technical review, not seed exclusion.

For A and B, validation feasibility requires all:

1. median(turnover_V2) < median(turnover_V1).
2. median(cost_dollars_V2) < median(cost_dollars_V1).
3. median over matched seeds of Sharpe_V2-Sharpe_V1 >0.
4. median(abs(MaxDD_V2)) <= median(abs(MaxDD_V1))+0.01.

Choose feasible candidate with largest median paired Sharpe delta. Values within0.02 Sharpe of the best form a tie set; choose the smaller lambda, then lexical candidate ID. The same lambda is used across all10 seeds of a fold. No best-seed selection. If neither is feasible, mark NO_FEASIBLE_CANDIDATE; choose highest median paired Sharpe solely for a labeled diagnostic outer evaluation with the same0.02/smaller-lambda tie rule. Overall success requires feasibility in every fold, so this diagnostic choice cannot rescue a failed gate.

Write immutable fold selection receipt containing candidate metrics, chosen lambda, feasibility, all source run IDs/hashes and preregistration hash BEFORE any test evaluation for that fold. Do not rerun the choice after outer metrics. Aggregate test performance is never used to select lambda. A future final-fit lambda, if separately authorized and all gates pass, is the fold4 validation-selected lambda by this predeclared rule, not the best outer-test lambda. No final fit or2025 lock is performed now.

## Metrics and expert success gate

Primary expert comparison: selected DQN-V2 minus DQN-V1, matched(fold,seed), reporting net return, Sharpe, Sortino, signed MaxDD, absolute MaxDD, turnover and dollar transaction cost. Each run starts with10000. Primary cost fee=.001; no slippage/fee search in Gen2. Diagnostic target-gap, target distance, cash/exposure, action/target persistence and shaped/unshaped rewards are secondary explanations, never selection criteria except existing cost/turnover rules.

Let med denote median over50 matched fold/seed records and med_fold the median over10 pairs in a fold. DQN success requires:

A. med(turnover_V2) < med(turnover_V1).
B. med(cost_V2) < med(cost_V1).
C. med(Sharpe_V2-Sharpe_V1)>0.
D. At least3 of5 folds have med_fold(Sharpe_V2-Sharpe_V1)>0.
E. med(abs(MaxDD_V2)) <= med(abs(MaxDD_V1))+0.01 AND each fold's median absolute DD deterioration<=0.02.
F. All5 validation selections feasible, all10 seeds complete, integrity and no-lookahead checks PASS.

One percentage point aggregate and two points per-fold are absolute drawdown tolerances, not relative percentages. Equality passes risk guards; zero Sharpe improvement and equal turnover/cost fail strict improvement rules. No return/Sharpe compensation exceptions. Net return/Sortino, all folds/seeds and CIs must be reported even though not additional expert gate criteria.

## Ensemble success gate

G0-V2 vs G0-V1 requires ALL:

- med(paired Sharpe delta)>0.
- Positive med_fold paired Sharpe delta in>=3/5 folds.
- med(turnover_V2)<=1.05*med(turnover_V1) AND med(cost_V2)<=1.05*med(cost_V1).
- Same absolute-DD guard: aggregate median deterioration<=0.01 and every-fold median deterioration<=0.02.
- Complete matched artifacts, unchanged frozen AC and accounting, and expert success gate PASS.

No adaptive blending or new controller is added to improve this comparison. A passing expert with failing ensemble does not justify residual-gate complexity automatically.

## Classical reality check and fixed interpretation rules

Prominently report BuyHold, EqualWeight, RiskParity, MinVariance, VolTarget under identical original configuration/accounting/data/reset, once per fold. Recompute their Gen2 result records only under the new namespace; deterministic unchanged policy behavior should match preserved Phase5 baselines. Do not count replicated deterministic rows as independent seeds.

Define competitive conservatively BEFORE outcomes: G0-V2 must have nonnegative equal-fold mean net return and, against EACH of the five classical methods, equal-fold mean Sharpe gap>=-0.05, equal-fold mean net-return gap>=-0.01 and equal-fold mean absolute-MaxDD gap<=+0.01. Each stochastic fold mean averages its10 seeds; each classical fold has one observation. These tolerances are round prespecified practical margins, not thresholds fitted to make a selected method win. Report individual gaps, not only a composite flag.

- RL_EXPERT_IMPROVED_AND_COMPETITIVE: expert gate AND ensemble gate AND classical guard PASS.
- RL_EXPERT_IMPROVED_BUT_STILL_WEAK_VS_CLASSICAL: expert AND ensemble pass, classical guard fails. This is relative improvement, not overall competitive success.
- NEGATIVE_RESULT: complete/integrity-valid matrix, median paired DQN Sharpe delta<=0 and median paired G0 Sharpe delta<=0.
- NO_MEANINGFUL_EXPERT_IMPROVEMENT: other complete valid outcomes failing the joint expert/ensemble requirement; report an expert-only improvement explicitly if present.

Technical failures are INCOMPLETE/BLOCKED, not statistical negative results. No label automatically authorizes opening2025; a separate freeze/review is needed. Weak classical competitiveness must not be hidden behind a positive DQN-V1 comparison.

## Deterministic statistics

Reuse training/v1/statistics.py:paired_bootstrap: moving-block length20,1000 samples, fixed seed42, shared time indices across matched methods and seeds within each fold, equal fold weights. Sorted fold/seed keys, chronological unique dates; deterministic CSV round_trip reading and immutable versioned report output. Primary paired CIs: DQN-V2 vs V1 and G0-V2 vs V1 for all reported metrics. Report95% intervals, paired fold medians and dispersion. No statistical-seed search, optional stopping or extra repeats selected for favorable CIs. CIs are uncertainty summaries, not an added post-hoc selection test. No p-values or independence claims for50 correlated fold/seed replicates. Classical comparisons are deterministic fold-level contrasts with the stochastic seed mean, not ten independent classical runs.

## Registry and artifact policy

All future outputs under artifacts/upgrade_v1/gen2_dqn/generation2_dqn_gap_v1/. Model version, lambda, regularizer ID/formula, reward placement/scaling, accounting version v1_causal, fold, seed, train bounds, validation/test bounds, manifest/panel hashes, train scaler hash, Git SHA, preregistration/design hashes, environment versions and output path are mandatory. Imported frozen AC records preserve source checkpoint/config/code/data/seed provenance and distinguish imported from trained models. Gen2 reports never write to Phase5 namespaces. Completed runs are append-only and reused within Gen2; never infer completeness from checkpoint counts. New versioned reporting path; old immutable tables untouched. One coordinator, unique shared prediction pre-materialization before parallel consumers. No Phase5 result, selection or conclusion is changed.

## Rerun, failure and lockbox policy

Allowed technical reruns only: documented process crash, filesystem error, registry error, deterministic implementation bug or environment failure. Preserve failed/interrupted run, traceback and original files; replacement references original IDs and retains config/fold/seed/data. No reruns for weak Sharpe, high turnover, bad fold, unfavorable CI or failure to beat a baseline. Completed valid fits are never retrained to improve results. If a fix changes mathematical behavior, stop and issue a versioned design amendment before new training; do not disguise it as infrastructure.

Require known-good C:/Users/ADMIN/anaconda3/python.exe and captured versions before implementation validation. Do not install packages or change PATH as part of this design. Actual2025 strategy_metric_access_count must remain0. No Gen2 allow_lockbox=True path or CLI flag. A guarded loader alone is not enough: retain environment/metrics guards and date/provenance tests. stop if baseline equivalence, frozen AC integrity, registry isolation or no-lookahead fails. A lower training penalty value after poor outcomes is prohibited.

## Pretraining implementation gate and deferred scope

All eight test groups in GEN2_DQN_DESIGN.md are required before any real-data training: mathematical regularizer, zero-lambda equivalence, canonical accounting, deterministic RNG, causal timing, isolated immutable registry/shared predictions, lockbox rejection and exact sign/scale placement. Synthetic software tests may run in a future implementation task. No new research performance was calculated while preparing this registration.

AC remains FROZEN. Residual MetaGate is DEFERRED. If improved expert quality does not materially improve G0, do not automatically add gate complexity. If it does, a separately registered Generation2B may investigate residual gating; this document does not authorize it.

PHASE5_STATUS=COMPLETE_NO_CANDIDATE
GEN2_STATUS=DESIGN_PREREGISTRATION
GEN2_EXPERIMENTS=NOT_STARTED
FINAL_LOCKBOX_2025=CLOSED
strategy_metric_access_count=0
GO_NO_GO_FOR_GEN2_IMPLEMENTATION=GO_FOR_IMPLEMENTATION_AND_SYNTHETIC_TESTS_ONLY_ON_SEPARATE_AUTHORIZATION
TRAINING_AUTHORIZATION=NOT_GRANTED_BY_THIS_TASK

Frozen original fold-plan file SHA256: 93d4945e32f7ab2159d76ac347cbca2003c588731b99f25fa5ca3ef1d64f7691. Verify before registration.
