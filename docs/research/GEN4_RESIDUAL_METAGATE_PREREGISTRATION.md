# Generation 4 anchored residual MetaGate: amended preregistration

VERDICT=GEN4_OOF_CROSSFIT_PLAN_READY
PREREGISTRATION_READY=YES_FOR_OOF_IMPLEMENTATION_PLAN
GEN4_STATUS=PREREGISTRATION_AMENDED_OOF_PLAN_READY
GEN4_EXPERIMENTS=NOT_STARTED
GEN4_OOF_AUXILIARY_TRAINING=NOT_STARTED
GO_NO_GO_FOR_AUXILIARY_OOF_IMPLEMENTATION=GO
GEN4_GATE_TRAINING=NO_GO_UNTIL_COVERAGE_AND_SOFTWARE_GATES_PASS

The 2026-09-22 pre-outcome amendment below resolves the coverage protocol; it does not authorize training in this documentation task. Starting amendment HEAD35ee3b472f3a9c516ade31e31a9810a1103fdbcb. Original paper identity40da5866d145765e2d21c0c2dbfde036a1bc9fff remains unchanged. The historical blocked finding is preserved below with its superseded scope explicitly identified.

## Question and hypothesis

Can limited causal market/risk-conditioned deviations from fixed50/50 preserve diversification and improve risk-adjusted performance without recurrence-driven persistence,saturation,turnover or drawdown instability? Hypothesis:improved primary DQN-V3 may make conservative adaptive blending useful; this is not confirmed. All Phase5,Gen2,Gen3 development outcomes from2020-2024 have been inspected. Every future report must state POST_DEVELOPMENT_EXPLORATORY_EVIDENCE, not independent confirmation.

## Experts, portfolio and feature schema

For outer validation/test use only frozen Gen3 PRIMARY DQN-V3 and frozen AC from the exact identity map below. DQN action_count9,HOLD index8,current-holdings copy,zero-advantage HOLD ties and inherited lambda mapping[.001,.0005,.001,.001,.0005] remain unchanged. Never promote HOLD_ONLY. No final/evaluation expert retraining, reward/action change or new lambda selection is authorized. Auxiliary exact-method historical crossfit fits are permitted prospectively only under the amendment below; none are trained in this task. Existing source config,dataset,seed,fold,scaler,checkpoint and completion hashes must match before later reuse.

    score_t = b + theta^T z_t
    delta_t = 0.10*tanh(score_t)
    alpha_DQN_t = 0.50+delta_t
    raw_target_t = alpha_DQN_t*w_DQN_V3_t + (1-alpha_DQN_t)*w_AC_t

Fixed anchor.50, residual bound+/-.10, alpha[.40,.60], linear score only,7 features+intercept=8 parameters. Alpha above.50 means more DQN, below means more AC. No previous-alpha input or integration; no rho,decay,half-life,EMA,AR parameter. No M1/hidden layers/relations/graph/new features/expert-history/G1-score mechanism. No residual-bound or penalty search. Canonical holdings/execution still evolve through time; only the gate decision is stateless conditional on its current feature vector. A persistent input can still produce a persistent tilt.

Ordered raw feature schema:

1. SPY_Volatility_20
2. SPY_Momentum_20
3. CBOE_VIX
4. VIX_change20
5. DGS10_minus_DGS2
6. credit_return20
7. USD_change20

Reuse exactly the seven Phase5 MARKET_FEATURES and their transformations/availability documented in the design. They are separable from the8 expert-history features in oldG4. Selecting this full block is not proof of a previously tested market-only improvement. No feature removal from outer-test coefficient signs. Expert allocation disagreement L1(w_DQN-w_AC) is causal at the common decision cutoff but absent from this feature list:diagnostic-only, never fed to the primary score.

Gate decisions use close-t information for next-close execution at t+1. The return arriving at t+1 belongs to prior held allocations; the new blended target earns subsequent intervals. Preserve SPY/SH/TLT,cash remainder,cap.70,component smoothing.08,float32 executed-target rounding,proportional L1 cost.001 and terminal cancellation. No change to accounting,spread/slippage scenario,feature data or universe. G0-V3 is the zero-residual ablation, no separate trained anchor model.

## Objective and deterministic optimizer specification

For each permitted OOF annual block b with n_b rows, use canonical executed net return r_net,t, including actual smoothing and transaction costs:

    L(theta) = (1/B) * sum_b [ -(1/n_b)*sum_t log(1+r_net,t) ]

All included rows,including warmup anchor rows and terminal cancellation,retain canonical rewards/equity. Nonfinite or bankrupt net returns are technical failures. No secondary downside/turnover/switching/residual/entropy term; all such coefficients zero/not part of the design. Inspection of existing portfolio_loss shows secondary terms are optional; no mathematical requirement forces a nonzero penalty. Do not inherit Gen3's expert training reward as the gate objective.

Fixed procedure, contingent on resolving OOF coverage:Adam lr.01,betas(.9,.999),eps1e-8,weight_decay0,amsgradFalse;20 epochs,one full-batch step per epoch; chronological blocks with equal block weight; zero gradients once/epoch,gradient norm clipping1,deterministic CPU/one Torch thread. Float64 linear gate;zero b and theta initialize the exact anchor. Reset portfolio state per block; no alpha recurrence. No minibatch shuffling,dropout,early stopping,scheduler,validation checkpoint selection or hyperparameter search. Fixed final epoch20 is the sole checkpoint. These .01/20 defaults were universal in the old fit procedure; outcome-selected M0/M1 and switching settings are explicitly rejected. Runtime versions and numerical tolerances must be pinned and software parity verified before any authorized run.

StandardScaler fitted only to finite,complete7-column context rows of valid gate-training blocks,unique chronological dates; record means/scales/variance/fit rows/hash. No fitting on validation/test. Existing scaler uses population variance and scale1 for a constant feature. Missing/warmup context returns alpha.50; no future/back fill or silently dropping performance rows. No scaler or gate is fit in this task.

## OOF contract and historical blocking dependency (resolved by amendment below)

Use the established strict contract:

    expert_training_end < prediction_date = decision_cutoff
    decision_cutoff < execution_date <= outer_train_end

Each row carries expert checkpoint/scaler/data/config/code identity,seed,inner block and outer fold. Existing oof_blocks generates yearly held-out streams from prefix ending the previous year,2016 through outer train-end year. It drops the first stream row to preserve the strict cutoff inequality at year boundaries and requires at least3 annual blocks. Gate/scaler fit only those blocks; outer validation may be reported later but never select a candidate here. Outer test is locked until training integrity/configuration freeze. No in-sample teacher streams or test labels in context.

Required prediction years:

| Outer fold/test | Gate OOF prediction years | Required expert prefix years |
| --- | --- | --- |
| 0/2020 | 2016,2017,2018 | 2015,2016,2017 |
| 1/2021 | 2016..2019 | 2015..2018 |
| 2/2022 | 2016..2020 | 2015..2019 |
| 3/2023 | 2016..2021 | 2015..2020 |
| 4/2024 | 2016..2022 | 2015..2021 |

The verified Gen3 primary checkpoint set has only train ends2018-12-31,2019-12-31,2020-12-31,2021-12-31,2022-12-30 (10 seeds each), no2015-2017 fits and no registered OOF stream. Fold0 therefore has no causally valid gate-training samples from these frozen experts. Later-fold subset coverage cannot repair the mandatory first fold/three-block contract. Old Phase5 DQN OOF records are8-action V1 and cannot stand in for9-action primary V3. Using2019 validation or2020 test data for fold0 training would alter the frozen chronology. Creating new V3 prefix experts violated the prior task scope. The amendment below now permits auxiliary-only fits and explicitly records the inherited lambda selection timing limitation; weight-training dates alone do not establish historical configuration availability.

Prior OOF_PROTOCOL_STATUS=BLOCKED is superseded by OOF_PROTOCOL_STATUS=PLAN_READY_COVERAGE_NOT_YET_COMPLETE. The planned gate count remains50 fold/seed pairs. Auxiliary implementation can follow this plan in a separate task; gate training remains blocked until all required coverage and software checks pass.

## Development folds and seeds

Preserve the authoritative five outer folds below, without rolling their boundaries forward or sacrificing fold0. Ten paired expert seeds in fixed order:[42,7,13,21,37,61,73,89,101,137]. Linear zero-initialized full-batch training has no intended random initialization variability; ten runs are retained because their expert streams differ, not to pretend ten independent market histories. No extra seed,best seed or seed deletion. Frozen folds come from artifacts/upgrade_v1/folds/authoritative_20260910/development_fold_plan.csv.

## Comparators and success estimands

Primary:GEN4_RESIDUAL_GATE versus G0-V3. Secondary:unchanged G0-V2,G0-V1,primary DQN-V3,AC; historical G1 only if matched data,fold,seed,cost/provenance permits exact reuse. G1's older DQN generation must remain explicit; it is not a new adaptive blend ofV3. Classical:BuyHold,EqualWeight,RiskParity,MinVariance,VolTarget,one deterministic result/fold,report absolute returns,risk,costs and gaps prominently. No comparator is retrained for convenience or selected by outer performance.

Resolve otherwise ambiguous success aggregations prospectively as paired differences throughout this Gen4 gate. This is an explicit design convention,not an assertion that Gen3's marginal ensemble rule meant the same thing. Let d_{ks}=abs(MaxDD_{ks}),Delta M=M_Gen4-M_G0V3. med=median over50 matched pairs;med_k=median over10 seeds in fold k. All eight criteria are mandatory:

| Criterion | Exact rule |
| --- | --- |
| A | med(Delta Sharpe)>0 |
| B | At least4 of5 folds have med_k(Delta Sharpe)>0 |
| C | med(Delta turnover)<=0 |
| D | med(Delta dollar transaction cost)<=0 |
| E | med(Delta d)<=0 |
| F | Every fold med_k(Delta d)<=.015 (absolute1.5pp) |
| G | Complete50-pair registry,source,accounting,calendar,OOF,no-lookahead and lockbox integrity PASS |
| H | Performance-driven retrains=0 |

Positive absolute-DD delta is worse. Report all individual-seed extremes and both marginal and paired DD summaries, but do not substitute a different estimand. Zero Sharpe gain fails; equality passes noninferiority bounds. No fold average can compensate for a failed fold guard. The4/5 favorable requirement responds to repeated reuse of2020-2024; it does NOT restore independence or make this a confirmation study. No additional legacy/classical veto is silently inserted into this user's primary gate; secondary failures remain prominent for separate scientific review.

## Metrics and statistics

Canonical total/annualized net return,final wealth,Sharpe,Sortino,signed and absolute MaxDD,mean daily risky L1 turnover,total dollar costs. Per-run,per-fold,equal-fold mean,median and seed dispersion. Primary paired bootstrap isGen4 minusG0V3; secondary G0V2,G0V1 and compatibleG1,plus report base expert levels. Use existing statistics.py moving blocks20,1000 samples,seed42,sorted fold/seed keys,shared temporal indices within each fold across paired methods/seeds,equal fold weighting,round-trip CSV floats. Observed bootstrap point effect is equal-fold mean paired metric difference,not the gate median and not Sharpe of a pooled ledger. Report CI95 and both estimands even when signs differ. Signed-DD delta positive means shallower drawdown; absolute-DD delta positive means worse. No new p-value criterion,CI rescue or multiplicity-based tuning. All CI interpretation is exploratory development only.

Classical interpretation must distinguish raw return,risk-adjusted performance,drawdown,exposure and turnover/cost. Preserve the descriptive Gen3 comparison convention:Gen4 equal-fold mean return>=0,and versus EACH classical mean Sharpe gap>=-.05 and mean absoluteDD gap<=+.01 for the label competitive. Raw-return gaps always visible; raw-return superiority alone is not that label's veto. This label does not change A-H or trigger retuning. Identical EqualWeight/VolTarget outputs are not independent evidence.

## Preregistered diagnostics, not selection inputs

Save each decision's raw/standardized context,availability/provenance,score,alpha_DQN,delta,expert proposals,raw blended target,executed weights,turnover,costs,cutoff/execution,terminal cancellation and run identity. Save standardized coefficients,bias and scaler; log names and alpha orientation.

Alpha mean/median/population std;mean absolute deviation from.50;fractions below.45,inclusive[.45,.55],above.55;exact equality at.40 and.60 (no adjustable near-bound tolerance);mean absolute consecutive alpha change within each block,excluding first row;DQN tilt(alpha>.50),AC tilt(alpha<.50),anchor equality frequency. Longest same-side-of-anchor streak uses strict sign of(alpha-.50); exact anchor breaks the streak; reset at fold/seed/block boundaries. Primary mechanism summaries exclude terminal-cancelled decisions; publish all-decision counts too,retain terminal rows in canonical metrics. Warmup uses the anchor and is labelled separately. Report within seed,then fold,then equal-fold mean; pooled distributions explicitly labelled. No diagnostic threshold becomes an economic acceptance gate.

Boundary saturation remains diagnostic only. Tanh reaches bounds exactly only through finite precision/extreme scores; additionally report raw score distributions without inventing a near-bound cutoff. Frequent saturation or persistent tilts must be disclosed even if A-H pass; no bound adjustment. Standardized coefficient signs,magnitudes,fold/seed consistency andbias are descriptive associations,not causality. No feature deletion based on them. Contemporaneous expert-disagreement L1 is diagnostic-only.

## Candidate, failure, artifact and lockbox policies

If all A-H pass in a future authorized experiment,GEN4_CANDIDATE_FOR_LOCKBOX and create a method-only candidate lock containing all code/data/config/expert/scaler/fold/seed/statistical/objective hashes,alpha orientation,feature schema and report reproducibility evidence. ThenSTOP. Final fitting/configuration for2025 is not performed or implicitly authorized; separate scientific review must inspect consistency,risk,cost,alpha,classical gaps and integrity before any one-time lockbox decision. Candidate lock must not pretend a final-fit checkpoint exists.

Prospective failed complete results:GEN4_NEGATIVE_RESULT if median paired primary Sharpe<=0;otherwise NO_GEN4_CANDIDATE if any A-H fail. Incomplete/corrupt or invalid evidence isGEN4_TECHNICAL_FAILURE,not a negative scientific result. Report descriptive mean/median disagreements and all failed criteria. This prospective classification is fixed before anyGen4 outcome. Do not widen/narrow the bound,add relation context/change architecture/objective after failure.

Future outputs only artifacts/upgrade_v1/gen4_residual_metagate/ under a stable experiment namespace with immutable manifest,append-only unique semantic runs and hash-verified COMPLETE receipts. Do not create research outputs in this design task. Preserve Phase5/Gen2/Gen3/historical evidence. One coordinator,unique creator per key; reuse COMPLETE; audit dead/incomplete attempts and preserve directories before technical restart with identical code,config,fold,seed,data,expert references. Allowed technical causes:machine shutdown,process crash,filesystem/environment/registry failure,documented deterministic implementation bug. A code fix requires explicit audited compatibility/identity resolution,not silent mixing. Performance is never a retry reason. Do not delete unsuccessful seeds or overwrite reports. Independently regenerate canonical reports twice and require identical bytes/hashes before interpretation/candidate lock.

FINAL_LOCKBOX_2025=CLOSED;strategy_metric_access_count=0. No allow_lockbox=True path. No2025 features,returns,metrics or selection; no2026 data. These constraints remain even after a future candidate pass. Only fallback:HOLD_EXPOSURE_PERSISTENCE_RISK_STUDY,DEFERRED,not part of this experiment.

## Required pretraining software tests (planned, not executed)

1. Alpha always in[.40,.60] for finite scores,including extreme values.
2. Zero score yields exactly.50.
3. Positive score increases DQN allocation coefficient.
4. Negative score increases AC coefficient.
5. Repeated calls cannot accumulate alpha.
6. Altering previous alpha/state cannot affect current alpha for identical context.
7. Disabled residual reproduces existing G0-V3 raw targets,executed targets and ledger within declared numerical tolerances.
8. Risky/cash weights sum correctly;nonnegative,cap.70 preserved.
9. Canonical accounting,equity,reward timing and terminal cancellation unchanged.
10. Costs derive from executed blend turnover,not average expert dollar costs.
11. Every OOF row satisfies strict expert_training_end<prediction_date plus cutoff/execution/outer_train_end bounds; reject missing prefix coverage.
12. Feature availability and future-perturbation tests,including modeled H.10 release timing and exact cutoff joins.
13. Deterministic OOF-only preprocessing,constant columns,warmup and forbidden future fill.
14. Deterministic zero initialization,optimizer and fixed final step.
15. Exactly one7-input linear layer plus bias,8 trainable parameters.
16. No hidden layer/dropout/recurrent gate path.
17. Reject relation/expert-history/unknown input columns.
18. Reject HOLD_ONLY,old8-action DQN and mismatched expert identities.
19. Artifact namespace isolation,duplicate-key prevention,COMPLETE reuse and audited technical recovery.
20. Loader,context,fit,metric and report reject2025;access count remains0.
21. Round-trip float serialization and independent repeat report hashes;paired mean/median and1.5pp/4-of5 criterion edge cases.
22. All legacy expert configs,checkpoints,scalers,trades and receipts remain byte-identical.

Additional critical tests:alpha orientation opposite Phase5's AC convention;no previous-alpha integration despite portfolio state;exact market-only schema;no inherited validation-selected M1/switching parameters;zero secondary-loss weights;block averaging;no diagnostic-based tuning;paired absolute-DD versus marginal-DD divergence. Tests are future gates,not claims of software readiness. No synthetic training is run here.

## Evidence identities and unresolved status

Gen3 experiment code984e2196b7d35d85faccdd9bbbeecf80aed0ebfc;manifest355681f438bf346a3bbd112318e446e20a8f6f9d8b79dd9277e7182f2e4022ee;TRAINING_COMPLETE receiptcd86dce6e9c4e59f829cfd6a2c457ac30040e5814bdaeba0633feb3669a1fab8;report reproducibility receiptfbcec012ab9a195e53718aff10c2be14a54c40d1be23189e15eec2582060c998. Phase5 preregistration SHAa02f7254801d1e3344d5dc51d773029dfbd8ed9e9aaa537b673081ee095a6be3. Panel A data-manifest SHAa45c9a6ebec55a0dc6e171c6b1fe9e9b7658fad7287c3bb20a9b367f7ffc7538,panel SHA6272bdfa13104f898262abdcbe6851adc5b1b58007071304f99452dc3c06fcea. Source maps remain in immutable Gen3 EXPERIMENT_MANIFEST.json and TRAINING_COMPLETE.json,not relabelled by this documentation commit.

The appendix pins verified outer-fold experts only. It does not imply that historical inner-prefix V3 experts exist. Before implementation the OOF/frozen-expert contradiction must be explicitly resolved; until then this remains a blocked draft regardless of how complete the equation or test plan looks. No new method is silently substituted. No push.

## Appendix A: unchanged chronological fold boundaries

| fold | train_start | train_end | validation_start | validation_end | test_start | test_end |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 2015-03-31 | 2018-12-31 | 2019-01-02 | 2019-12-31 | 2020-01-02 | 2020-12-31 |
| 1 | 2015-03-31 | 2019-12-31 | 2020-01-02 | 2020-12-31 | 2021-01-04 | 2021-12-31 |
| 2 | 2015-03-31 | 2020-12-31 | 2021-01-04 | 2021-12-31 | 2022-01-03 | 2022-12-30 |
| 3 | 2015-03-31 | 2021-12-31 | 2022-01-03 | 2022-12-30 | 2023-01-03 | 2023-12-29 |
| 4 | 2015-03-31 | 2022-12-30 | 2023-01-03 | 2023-12-29 | 2024-01-02 | 2024-12-31 |

## Appendix B: exact eligible outer-fold expert checkpoints

Paths resolve through the frozen identity maps described above; each row was verified with RunRegistry. These are reused experts, not new fits.

| expert | fold | seed | checkpoint SHA256 | completion SHA256 |
| --- | --- | --- | --- | --- |
| DQN_V3_PRIMARY | 0 | 42 | bd95615ef48c40bc086bda20864d73da72193624ff130157b7c3af86e2051f28 | 6df43ed5ad10b091ae37b78e693376dfd698fcd34f512e4cc9ca2f33a05553ef |
| DQN_V3_PRIMARY | 0 | 7 | 5c3282ce262f196f6477f55056a2ea9ce997d4ad7c5ad18e9e9f1881036ce899 | 14554fa40bc3fa52e32138d2893a9461556bda4857bce5a9e82ffb0711e70bb4 |
| DQN_V3_PRIMARY | 0 | 13 | ef9b69e89749995f807c9c44bddf0367a0006d04c5b38de645625023c4431f5a | 9bdfe7c583c5bfb517b7e877c1d22b6b68d44e3deda8795d1a40b76773b3459e |
| DQN_V3_PRIMARY | 0 | 21 | 0dea5578a80da15d29f0c77050a55041475dc0e3b979cf3abb138e21ac7e9183 | f0c47e9741b237c2f23556e2dad56ff5dd551486ec35552680be9693cf7dd5cd |
| DQN_V3_PRIMARY | 0 | 37 | deca7369ffd56ebb23a6d26b2118543d54e1e69f62563fd3ac1aef94dcd0000d | 7a512ee254952853b486f466ac28f955a9f5ac34889b3c379b51162148677c66 |
| DQN_V3_PRIMARY | 0 | 61 | f683000829038bb0628ccba72e23dcadc48e5e0c4eb34a5f8183569361d21643 | 8d9ed956cc3a3f06d4bfca01b98e0bee905ae7b7dfa23c3e33c8413207038f45 |
| DQN_V3_PRIMARY | 0 | 73 | 091aeaf19868d80166770c9e0a1c3c0b681796ed22be15fee4b208f165a791f4 | cfa1492efb16aa9af6d8938f29608ad001ebcac640e0a59a63305ab34d18ca69 |
| DQN_V3_PRIMARY | 0 | 89 | 59902544633cde839d0826c234fb073f5419703ea5dbae7e3afb456dfc948e8d | a2d6ee95a3a35206942ce7ab456d9c5bf71c3d22835c051359f247e02f42b801 |
| DQN_V3_PRIMARY | 0 | 101 | b7d26deef709734ca6b87f55002afaaed34f54f261c7a91fe8735f6003c4cecd | f772873a6b59bf7f1ca9753213c3cd890755556aee960036be0338b9b08dab62 |
| DQN_V3_PRIMARY | 0 | 137 | b473d5dec8dadef3a36920b782a36e0202329180625b7ca55b40aa2de26db002 | 194b3a7a4fb78700ce7054a22948ea253370f738b5f203a5bad91cee0a637037 |
| DQN_V3_PRIMARY | 1 | 42 | 1994ac75fdab2031800657fdc632ca9fc6a070aa7c8e53bf3d2fe953d97ac74d | 75a89293abe26467c8d7941558ff8b30021ec34fd85be24dff0fec94ae519d0d |
| DQN_V3_PRIMARY | 1 | 7 | 515a877db09ce8fbf0c6d1c651aa0dccf48e8f4768be0d439579333e3fdf31f8 | c48e548f47af065f63ef60ac0e1dffe66b2011cbc8786ac90dd3775e08fc11f2 |
| DQN_V3_PRIMARY | 1 | 13 | bffabefc27e130d27d9abba0523a03a3605c9423cc98d5da9c7fb17ee2acda43 | dd6e8b4b789a47a77557de1beaf06182a092d91f5ea982417ce1498aca1c7d53 |
| DQN_V3_PRIMARY | 1 | 21 | ab80df556a8ac398402803835edbe43c63e970ffae2cd2020998ed4b50f14f52 | 1b44991a6416df0e2f8302c18b9a874c5b505e57d33944578ba3b11215cdb276 |
| DQN_V3_PRIMARY | 1 | 37 | c614b32b9d54b392262840dabfadab02df07573f88aeaf352cb24549b112bc3f | 5972a7c89a942511f1f2332ac1e28c76ab1a1e18ae2a9cf49ec45fba12926f0b |
| DQN_V3_PRIMARY | 1 | 61 | 24c9dfadd3a1ddc546f640ebd711b957c30660336b95a97b794333f696316e07 | 3babcbf7927b57f6278506063d3f796fefe37743acb7694b1a76b770f0947082 |
| DQN_V3_PRIMARY | 1 | 73 | 6bfe8280a9011511817a2d1ce8c3981538ec7cadbc4420c1acc6e714514e1029 | 5eb94ad731bed455c9db1361d47e6f2e574a826ce3a3fb2cc9cbf20ad23c322e |
| DQN_V3_PRIMARY | 1 | 89 | c07195d4f9d0816ef5ed7080022974608285ad352a3bb4b217b077bd2f8ab31a | a13cfd21fad7e5d0fb8356e3da8669891dd1cb418fe45c35cdddc649c0349375 |
| DQN_V3_PRIMARY | 1 | 101 | 95be7e8710e6aaae8471dce1a471e849201a89183e8f1e49270fe4334dcff0da | 2e7d7c32b21066d3b1649f43e28a543ad6e7051ffff48f732af7acb04e019588 |
| DQN_V3_PRIMARY | 1 | 137 | 7fb00dfdadd9e1dae1b0f6939e38b03d5c3125c16b26f9fa86eef6953d9e4414 | 2bcd7feef8bd42b906ac3e27e27bc62b23eff1657d407e8e2214876675eb1429 |
| DQN_V3_PRIMARY | 2 | 42 | ed41e86fd7ee736ddb719b1eb03248f797eb7bb4891b575933bb9f7d15acbb0b | 5b8a1bfefe8b333a58090c71709124a9254c474ceef09a1125ffd4cf1e5fc083 |
| DQN_V3_PRIMARY | 2 | 7 | f27fdff88fc817edcb21e8e16ccd84459f9d8e9be2fabc6209fc653cf14f8a7e | 29e55d9af421ccef40235da48a183ada02348a1962ac11d30603e258d7dd5a8a |
| DQN_V3_PRIMARY | 2 | 13 | cffb2158d1b92138b76a6d688ff89808bc3b9f54ee9e050549b8babb2e7bbbf8 | bdee8622e969a27a017091e54719122b6f9e8e4652f935d84178f9c5a77e93c4 |
| DQN_V3_PRIMARY | 2 | 21 | b2763152d0799afb3b8de0d30247c5e953bbf33dec0b4f6435eb01fb2df7f39b | 432d4a3c92c4535af88d43bce7fd88fc842bf8003c3856812718b8a293797fdc |
| DQN_V3_PRIMARY | 2 | 37 | fce8f8345c7a590c9ec906166f1fbad75d09e0b00da10c9c590795d3b2ae0087 | 867a5b88e771538d4cd8a6c39580c462359f4de85a98ab9d2fd692e6249a6f28 |
| DQN_V3_PRIMARY | 2 | 61 | c8c4a439d8ab8f6bc3e55840e8be3eaee074ecd90ff1f9789807b5bed46fad10 | f37c2819519adb4a4b1a773418dab12e45535af10a6ac478fa2d6d163d1cd450 |
| DQN_V3_PRIMARY | 2 | 73 | bba4be6e65a01d14c3c2772ff03a57094aab49c8861bb4c4f461ecc4e40f2ec4 | 3a8e3e2b06331ae32e92dfb567e14fdadea8eac5b01d34677041255fdac36525 |
| DQN_V3_PRIMARY | 2 | 89 | a6aeb4111754865b5a2480e5ca24aaafda8275b17572c7e1bb22e4b6a3cdbe8c | 02126fb727634e6bbcee843c36a20a581773698ed6bf49abf3a191596c614c77 |
| DQN_V3_PRIMARY | 2 | 101 | 1a121964085faebaf88c7d94be2f862d1e127e11a60672fbd677aa846f707626 | e27173da3079b69104d9269305712e02ae1b87c329c39a7036a2f17473dc385e |
| DQN_V3_PRIMARY | 2 | 137 | 63993a7abd44b331752d9763f036cc240e8cb03531d618c1cca457019e511a59 | 6775a68a89aecae8ae2ffd5a804ffe8f4856e0240134f88f0dc2d5b418fab3da |
| DQN_V3_PRIMARY | 3 | 42 | b90511f5b555d0c70e5e76c487af2f2126f23e6923dbeadfeeb42d2985144f6a | b35a590aa2e086331fcf2daee0b566cf1ea4465d357acf02e1522e2ce448f492 |
| DQN_V3_PRIMARY | 3 | 7 | 906b24c47b5bf2b176d8326919b9652d6b8c1ed8ba35cfb3cd25112699dc261f | e755b537ad1f9d2fd0beac65f836ae4ee0993600edb634fd0436226ecb5b1735 |
| DQN_V3_PRIMARY | 3 | 13 | 7e9f9108e0d015bd14fe0598360a3d622d3e90c743266c1051ced939137fd569 | 94f664a839002776a079bdfd745624316cdbd76e7f673b2bf27537bfd58c51b1 |
| DQN_V3_PRIMARY | 3 | 21 | 74f23394a364bfb2e9d861c33d42d4f5058a8b51b0843b821cbe859a347737b7 | 11ba4043d45ea73fc376729049efe089ba92b0468a4d299b128db897ab54ac6d |
| DQN_V3_PRIMARY | 3 | 37 | b5e77ea4dff960fef886b3e8ab7d47e32f4af997ac0afe272603b24b88ca30c3 | f347c7b6f27ccc276c995c448fa767d95cc1595f29c606fa21e07e21c32be2da |
| DQN_V3_PRIMARY | 3 | 61 | b82af4d21059cdd0b18455a305efe2524f305be1fe1df2da10e63677f265df6f | 262ea4dd6f010cc32e05e59115e1b52096a664d3044c5462469cb8ad186eb47b |
| DQN_V3_PRIMARY | 3 | 73 | ada470f7ac21bb0b41bd5053a3162d2f5ef013e06c97235b899711b5d117518c | 4001392714eaaac74b9b0c9b0e08636125af88a9981c1a1dfd569abf4af4cd42 |
| DQN_V3_PRIMARY | 3 | 89 | 4f633419019110c6df2e43ed301e0f6afb7beff916dec7fcd4a0a749643c5a5a | 9bc1cdb4dbabb50ed479cb0d479c8a72d21d9a6b21719b6396530e025953ba8e |
| DQN_V3_PRIMARY | 3 | 101 | 165059857c091f161b511f8382c871c8fc6446a80faa935bbb1e7e1f4399f27d | dbe2e6be61d3266f4b09cfa62a504c5ca599e3cc3bd0d93cee30119ad2b8b903 |
| DQN_V3_PRIMARY | 3 | 137 | be50c5b89a08a90d61dce50ca0b55a071579a824cc57483190f5cbc37053f3eb | e03935ea1e2cd45a022f3b94c29f0594b10e19ed0fc6b623b10e52860c32f5cb |
| DQN_V3_PRIMARY | 4 | 42 | be3659649a51be8768f1278cd15922163fe40f61ceefd70c91c4d1fe59677682 | 791614f70cdb3c3143f1425c891ce7f643b66340a5880635c619b195659dfa9a |
| DQN_V3_PRIMARY | 4 | 7 | f9bd957eee37d1c4dd7ec493facedbe276f8b292d5408e4169a5d7fe5f430dde | e35417e761c0cd137be3f3d6abb752577abfbc163a44c51fd2069e19439c7165 |
| DQN_V3_PRIMARY | 4 | 13 | f6d6bf1f281a0d0cf942ad78c9c97fc02c4f414c9093f9b2e3a6604cd1f67265 | c2a145515ac21f61660a50cbd1e995c316af145206f39d37c1137c8616ac853b |
| DQN_V3_PRIMARY | 4 | 21 | 7b7e9ecf8b5b31be9d95c5d02ee3c22b3dfbe5ffc5676f86d858c8d1ff4e53f4 | f78914db5db30646b6f44e960652fdd28585e211d667be14eefe3791bd22f9dd |
| DQN_V3_PRIMARY | 4 | 37 | 99f63869c03569b093feaf0a58ba07e25be488ba0cea174194e07aa56c443dab | 6b3510188ba88b66b2ffa6dda89e1d637c74e3aae63009afc6f3cf241a7491c2 |
| DQN_V3_PRIMARY | 4 | 61 | b1635dd798071d30e8652607ec1997080f39146ec069b819db8bd69bdf424e0a | a7f3a1d084dde5f34583e8ba4d17604410532bd1c9ddedefd9deca7bac4fa50b |
| DQN_V3_PRIMARY | 4 | 73 | 0890a1af191a1feae74fc1a95b01e4866741afa4ed6aad0565cce122f048ff41 | e7f027e97e6d26f0571284d1b4fd76a0f9e2bd72eadc2deca996bacb7650db60 |
| DQN_V3_PRIMARY | 4 | 89 | 110fb208ada67bef50fc1e1debac42173ad10fbe67629030b5ce48c61926e8ef | 29c1ef13fbc77b99df13557334490e6ddb74d5f57a03a63e0ace97e050e2dbc2 |
| DQN_V3_PRIMARY | 4 | 101 | be7f1046bde8c4d46403b0c9baf81d53aa0d1e640ab1540df952886ea04f6be1 | d8dc79caf760843e816f46db4c735e936a64d81c05505fa2985fce31a4b20996 |
| DQN_V3_PRIMARY | 4 | 137 | d67a537190969a4348e374d931781cda653cfdf1d5a47856ca1c666a3e5c3bf1 | 9a80f1f0f6a6f975feb6335bd9612248a50a2977c629bce71ea6ab044fc6f674 |
| AC | 0 | 42 | 710e2972b79a8ce13b34156bed9e5ce323b1d23794f5fac726bf15f755d1fdaf | 3ddc33bbae274b031109cce2c8754c4086a32b2b07ddd404c7f3f0e7f3ecf8b3 |
| AC | 0 | 7 | 9b8468028d3393df85f1237cae7d2813897b31a5f843a1b403e13d672e94e08b | dd1ec0fdef371f75dd63a40f2f5ab30912a8b183234d8f9ae041b8a50977dafb |
| AC | 0 | 13 | 29501cc4a3c914482c72e5e5c4cef2b0cc8867fd3512ffa7e1284123f21c013e | d79c54a018a9baa352f18c00867251ff610f611f998590c580f2836101f7e015 |
| AC | 0 | 21 | 2171d422958db530936a2b0aca8bb19296d5166bedec2717a512c9902cedc2f7 | 64e741c7fa59c2c2f86db04b4aa8673cd1a2cc0ce90902340e543d9b974f1a9c |
| AC | 0 | 37 | 2da2dbb2da70a32200a81ed2d2b8d579512513e8014e47f5f4439abdb8a0279c | af18c33ea133f8d8e2508e425824248649c6c2d47b770e2bc1e4bb22988322b8 |
| AC | 0 | 61 | 02fe6c0d2248b502539ef1ca6ae5e2766f49004de8002d4487b2c5def0cdafb3 | 85c5c26e0a74c26c5f42f1ecb0b62c5e1aedd6ffef3fabce36323af20ebb5b0d |
| AC | 0 | 73 | affb0e9a8ae1baef2bb64a4542f3c78e4fa06acf16ebc4c6210c08f4a3d3eacb | 9ba037e623dd36a0b2421c589132104b0c4baa85508411e6c2279804bcb34491 |
| AC | 0 | 89 | 8ace69ed777808f57f5bf8568deee5504da7fed4ee1927bcb55e057a62aeafaa | e4bbaba852b9a641cb7a05cb16a2f1ed1406214fee125e8924310804fce1fd24 |
| AC | 0 | 101 | dd56fb6ad6f859d4258c58df4fd5f93b956edaedd39b754ec2480faccf0231fa | db28d479b4a31246733a8f5a597584e8e16f13da19e22933eca3677717c9ec1e |
| AC | 0 | 137 | 542a04e91d8d99f1d2b6ba04d8242925c97160712d9a69c4065a1991c703e66b | 9bfd4290cbc190c047312f6f186c97b914b94a5c1cead872bbc2d423c58b2cad |
| AC | 1 | 42 | a0165cd30f6110fceb5299b1cdd17e3eccdec467792041e417fdb5548c66b8cf | f3a5caaad0ddab2a062215189d526ad5176664713aa7e06e9f435927d76faa63 |
| AC | 1 | 7 | b4ce8ee1b458147c59c76b414f8ab9bd350a100a81021daa650e422101f2cf98 | ecb9561cd1a89faf3491b3277d96b0b65cb6187ec802a778f7f7a276b87d1b82 |
| AC | 1 | 13 | a6f0b5692a4dd61d129b810f0ebc9ba5205a52893b6a844aa73e0651dca996c9 | c0b5e7baaeb6e89202f057d8ab361632bbf3e8dfa53e0bf59413834e40907f96 |
| AC | 1 | 21 | 5befbca5b3cca80f1458f69500b132fc0b645080e3816b5a3b7e0e42f28bf7c2 | 30f73a151292759543e2b81b7d5163b260d4500c3807ce02bc20c0d48bf2b90a |
| AC | 1 | 37 | b01711f5ee72b0bb5a19312339385b206813d8fe8ae05f3ac5c36932c4b06359 | 315ef2f6a686ea631fc25aa1ef014c71791e6069988406c23c853de9b5d9d5eb |
| AC | 1 | 61 | 2543069ee2ff6c02118092b5b3f6e0caa03033bf19c6c85fc06ec4415e83e4d7 | e93bdb61bf4fcb00def5efcbff162e3375b80e1324d34c31bbe5264e41cd1a4b |
| AC | 1 | 73 | 59e1d3cc2a2b4c33d2cd771285bf342fa0c063c704c62394c634841dc926baac | 05f8cb727fa5fca4ad8aec0b5fa4a429ae1a21e191276a6eba481e2567eeac30 |
| AC | 1 | 89 | 100b8e93ebe39f4ccd76f562ed984f1afcb1f8e32456efeeb2f3c2e2c54d39da | fb8c4b0c4aa243ee85c42158beb3c5b6ee3c5a1c90af882f02da34d3ffcbf5a3 |
| AC | 1 | 101 | 5c25031298093e748f9ef63c88a0797f63bb4f408d214fa7b6dcb2fe0cd04bbe | e2770848afcadd2c378ac5dbd0d0bdfd997f72b0a0dc51c95cc6b8903d29fe0b |
| AC | 1 | 137 | f49bf4483e56fd9e9002f455bfb28dccdf501d4b96ca400c3546930be1986714 | 99117fc8b7e51a448238b422d6ec7bbe6065679da89670134342c31ad162589c |
| AC | 2 | 42 | e8e947f23ffbfd56afe321d647887cc1642cde263893e350517fae1deb1397d8 | de877ee641a1d0312d284fd4bef31dde841ca7b9393d4ee75b485b22193d63f6 |
| AC | 2 | 7 | 227c18937c00f793dafe1ab58cbb6791c41025ef054b6e5bd1ca09453afbfc64 | edffb9aa3abd797d76b1cf601433464a8b2e1c57982e6da152c07335eb74eabf |
| AC | 2 | 13 | 5ff0c0614a08662ee98ed4310feb86cbb0741493dd4716cb6e360498082f6d13 | 73be020ebdad9c5463e6a1983775cd8a036f99ae154729760aa94a7959ebcfb3 |
| AC | 2 | 21 | f4d96d3a0dda7bc24fafb69c54e9d176c44983b93223e4b1696ceb54302a19dc | 52e912eba6ee939b24477fae83034ae7a542d0f93f00bd2528235c376b7d89c6 |
| AC | 2 | 37 | f9ae8d87abcb6a3939cf7be5b48f11001ab91809532cbe425a77cd80e035c4b6 | 1f92360a3242829d9c981f44e527cdfc68b1d512b434c2d31337d6c0d65a9cde |
| AC | 2 | 61 | 2343cd1a42631ca322528431e98d83248ac2bdcaf8f89629fb60d45ca2a84855 | 3da582c4f80d9d8825bfc770cc6887320220e7b61be83d0f0693f21a93491081 |
| AC | 2 | 73 | 4141752d97c9b74fa23804cbc629c8004d6e01c5e4412bb41e96876269d045fe | 64ee518f9be913f6897c77d78039a30374b38ba31e94a3d0155f8e7ac8429c94 |
| AC | 2 | 89 | 56e7129b00f56ca73049c6fa7bb8246e3b7978ea2a0e5cb7a2357f7762da428a | 74da7e255a70381a25cf24ac3b33196421c1bccd55195b2d5183d1a95cec6b1b |
| AC | 2 | 101 | c8851c28c1a5a7c43e12a84ef7531278298ebb6b7bda82548f9293ac3e00512a | b79c83c6033ba221b7d1b4d78d1b45e21053f902e18e3966799e7d877b3a6331 |
| AC | 2 | 137 | 6dce25b0e965e51a0914247ce2c6ae1a79ed07c0230d46aa1fe7b1fa4301ec4f | 0485055df974977164251261e7902cde85bf8e5d29f15615dbe08eeb514010d3 |
| AC | 3 | 42 | f8c42b9a79f139062f1d67c9f6dbf8a97cfe9916753826db78d0d040adc3e7b2 | 8a8e4e9b6fd4880a5b95655ae28b3362f3a73b5b608153892a638b98b05df010 |
| AC | 3 | 7 | 69f75b34c9458cfe68e924dce262c0ee82c1e572edbc4b0705426c9e0a4b7fd8 | 887097b6eed0724874d2d05ec6f59d9da45d36979309c715500de0227127f119 |
| AC | 3 | 13 | f7e7632889dff42131f391de3b314dc1483de38c2b553c69d28c8e4ed9084883 | 806f8004db3a539a40550e2f971b0bafa0f53801e1e94ef416af7f127f6c3ac1 |
| AC | 3 | 21 | 33fdf9a039a694a53eb339566bc05a5591776c13989c30b997c67c82e89bd243 | b354bbdb1ff2f30344c082f2cd126e002f5359d9efa295e9273bb85a24a2ef3c |
| AC | 3 | 37 | afcea16cdb5c6df411cfef5418996e6ff0e158e27133e6e819cc1b6e2496e9ec | 6546c0067418af7e2ecb7afcc0be3226d5617ee13aa9dad4ef9e9aeb99da4b7c |
| AC | 3 | 61 | e5003154a8ebd06d07a0ad3300dc1913a49c605929b8b32d375a071ead4e0f63 | 1cb3b94a78a527052a9a90328dbb564e4ef6428e1d0f36f3a45ade20412423b8 |
| AC | 3 | 73 | 047e924337ad141982c3b004940324617312f47a647a37b81db8e846d7fa7456 | 3b2b9891d12ea1c10f167a5151775d8e6b54420ed3de7d9d88185f5afd22e92d |
| AC | 3 | 89 | a58dfcb95a8667e19a8f8a475b8d74f91e404950f9ed0c27d9d62271d584319e | 139d806e7a0233c92c5cb82f6ac82f539b5657d5b2c8dbba2ba5a573d1e4ba4e |
| AC | 3 | 101 | 14d0f91648ead715024c1e47c210ad6342b0f1479082c85bcec6de78cf699889 | 37a3e734abba56fa3731620309cfc8146876431432546c04ecf62e72d958279f |
| AC | 3 | 137 | f7a3fb8a321226aafe0c4c36d5215afb8c761d18245b13c8a64e10804eb4c8e8 | f018aac4cc3bfc0ace86378cd5cc1406d6e45754567839a3e0844b9309a048a2 |
| AC | 4 | 42 | b7a385fdaf235e4890032196acbfe4a00b87192759482bdd3c274058ccc1e7ad | 2f5119fe417453dc6dd211468d7c79cd1ee4c80427f1431ef5f0eb783a6ce7ed |
| AC | 4 | 7 | fe3974c6580814745e9adeeb27fe2cc2223c0d76e74aeb88a9332afe17b78ab9 | 3849dcfbab48c6b2251d339d91ba6c8b39309619290ae2cfc72bbd357dcc8b9a |
| AC | 4 | 13 | 0bf360f0d5be617b7024b002176990a1e70ffe0fa1527119a04a20d92311d428 | 0177a24b91fdc6d1a7ece726c98d191e27f6009d922a308706978449576e6d62 |
| AC | 4 | 21 | fb89f97b86046c2ad26247064d26573b5ef869a6ed1d2ed3c1d960f46ba69fd8 | e13f8521b034fa73fe2fc06c9af8974b72a71addb606ba085cb1566b211d3ea7 |
| AC | 4 | 37 | 7fba6667efdf61ff0e7e5b9faa6c0f554ddaa8d981845dd4d4dff4b9da65d9bd | 08330b6792cd5689aefb3093c8fa4a9549e06a8726e5a279a1f937dd92c4ac63 |
| AC | 4 | 61 | f56c46ebdb93d796890e1992c9f8977aa413657071eb26087a015b2f96111b26 | 610052704f9742a7fd0680a5a53531f420876d14806777e4fe93f23ad0bbc402 |
| AC | 4 | 73 | 2fecdaff21f57133d51f1b7e5357e26e6254d6dc8b9be8846f5e90fd21a7e37a | b1be5f6096326350dace5e7477713d473a90bacd089ba1ca10b7e5d8eab73bfc |
| AC | 4 | 89 | 789d0f5439656cf793df4875b6d5d4414e8ea9123bb697f581754a4ee10cf3fc | fb565d3a8f6c13d0a9f8ece0cd747c527c46a5c34b9995cae0826baaaf34e65d |
| AC | 4 | 101 | eb6daf6d1243cc213bfef07621fd0f3a7065fdf35a5f2f421d866a5f87666b2c | 320fc94e7a526a2e713c6a624414c2e00131347f5e716435abffce70141f57eb |
| AC | 4 | 137 | 316e8b785eb614983f6250e428f49966189946400487d2d68ec775217f0f88e4 | 8ed878d7a1e3b9551c2bbca0ba2c9561132a81f5771a3c640e6da5486e5b06df |

## PRE_OUTCOME_PREREGISTRATION_AMENDMENT: AUXILIARY OOF EXPERT CROSSFITTING

Date: 2026-09-22. Classification: PRE_OUTCOME_PROTOCOL_COMPLETION, not PERFORMANCE_DRIVEN_METHOD_CHANGE. Prior state: BLOCKED_OOF_EXPERT_COVERAGE at35ee3b472f3a9c516ade31e31a9810a1103fdbcb. The incorrect assumption was that frozen final checkpoints alone could cover historical OOF gate training. Earliest final V3 train end2018-12-31 cannot supply fold0's2016-2018 predictions. No Gen4 outcome was generated, inspected or used to make this amendment.

### Final experts versus auxiliary artifacts

Final/evaluation experts remain the50 PRIMARY DQN-V3 and50 AC checkpoints in the identity appendix, unchanged and hash verified. No retraining, replacement, reselection or HOLD_ONLY promotion. Their validation/test roles stay frozen. Auxiliary historical prefix clones serve only OOF meta-training; they are not new candidates, final experts, a search or a test-time replacement. Exact compatible existing final fits may also be referenced read-only for a later OOF block; their identities and original eligibility are not rewritten. Auxiliary-role references are ineligible for final selection.

DQN auxiliary clones inherit the complete Gen3 PRIMARY method from frozen experiment manifest355681f438bf346a3bbd112318e446e20a8f6f9d8b79dd9277e7182f2e4022ee and code984e2196b7d35d85faccdd9bbbeecf80aed0ebfc:9 actions, explicit current-holdings HOLD8, HOLD-favoring zero-advantage ties, unchanged GRU/dueling DoubleDQN architecture, reward/base clipping and target-gap regularizer placement/scale, optimizer,100 fixed-final episodes, replay/batch/update schedule, exploration,48 expert features, train-prefix StandardScaler, seeds, accounting, .001 transaction cost and execution semantics. Only prefix dates and provenance role change. Do not reuse the8-action V1 or HOLD_ONLY as V3 PRIMARY.

Outer-fold lambda is mandatory:fold0=.001,fold1=.0005,fold2=.001,fold3=.001,fold4=.0005. Every DQN prefix clone serving fold f uses lambda_f, regardless of the prefix year. No lambda sweep, validation reselection or substitution across lambdas. AC lambda is not applicable (blank in CSV); it has no added regularizer. Its unchanged Phase5 GRU/online-TD method and100-episode fixed-final training are reused.

**Selection-timing limitation:** these are retrospective weight/scaler-OOF predictions conditional on a frozen outer-fold method. Inherited lambdas were selected on the subsequent Gen2 validation year, not known at the historical inner prediction dates. This amendment explicitly freezes those choices rather than pretending they were historically available or nested-inner-selected. Strict causality applies to learned weights, scaler fitting, input availability and predictions; full historical hyperparameter-selection independence is NOT claimed. Outer validation is not moved into gate training and no new selection is performed there. All later2020-2024 evidence remains POST_DEVELOPMENT_EXPLORATORY_EVIDENCE, not independent confirmation.

### Exact coverage, timing and deduplication

GEN4_OOF_EXPERT_COVERAGE_MATRIX.csv contains500 logical requirements:25 annual blocks x10 seeds x2 experts. All prefixes begin2015-03-31. Existing oof_blocks chronology is unchanged:fold0 years2016..2018;fold1 2016..2019;fold2 2016..2020;fold3 2016..2021;fold4 2016..2022. Keep all five test folds2020..2024 and >=4/5 favorable-fold criterion. Fold0 keeps all three blocks; no outer-validation-only shortcut or in-sample predictions.

CSV oof_prediction_start/end mean decision_cutoff, not execution. Drop the first yearly stream row exactly as the existing OOF protocol does: that row's cutoff equals the training endpoint. Additional execution columns disambiguate timing. Exact dates derived from authoritative development Panel A and cross-checked against existing Phase5 OOF provenance:

| Prediction year | Required train end | First/last prediction cutoff | First/last retained execution |
| --- | --- | --- | --- |
|2016|2015-12-31|2016-01-04 / 2016-12-29|2016-01-05 / 2016-12-30|
|2017|2016-12-30|2017-01-03 / 2017-12-28|2017-01-04 / 2017-12-29|
|2018|2017-12-29|2018-01-02 / 2018-12-28|2018-01-03 / 2018-12-31|
|2019|2018-12-31|2019-01-02 / 2019-12-30|2019-01-03 / 2019-12-31|
|2020|2019-12-31|2020-01-02 / 2020-12-30|2020-01-03 / 2020-12-31|
|2021|2020-12-31|2021-01-04 / 2021-12-30|2021-01-05 / 2021-12-31|
|2022|2021-12-31|2022-01-03 / 2022-12-29|2022-01-04 / 2022-12-30|

Logical key=(outer_fold,prefix_train_end,seed,lambda,expert_method). CSV physical_fit_key is SHA256 of canonical sorted JSON with indent=2, allow_nan=False and trailing newline (existing digest): method,lambda_change,prefix_start,prefix_end,seed,data manifest hash,panel hash,expert config,environment,ordered features,semantic preprocessing snapshot and frozen_method_manifest. Preprocessing snapshot excludes only run_id and fold bookkeeping. Full source config/scaler/completion hashes are separately preserved in CSV. Source-stage/outer-fold/path/eligibility metadata differ between roles but do not change learner math; only these provenance fields may differ. Preserve original source receipt and record the outer-fold aliases separately. Every different lambda,prefix,seed,data,preprocessing or learner setting requires a distinct physical key. All rows sharing a key are its explicit outer-fold/prediction-block aliases; no duplicate physical fit may be created.

| Expert | Unique required | Exact reusable | Missing new fits |
| --- | ---: | ---: | ---: |
|DQN-V3 PRIMARY|130|30|100|
|AC|70|70|0|
|Total|200|100|100|

DQN .001 requirements are6 prefixes2015..2020 x10=60; .0005 requirements7 prefixes2015..2021 x10=70. Reusable V3 identities:prefix2018/.001,2019/.0005,2020/.001,10 seeds each. Prefix2021/.001 has no matching .001 requirement; the required2021/.0005 cannot reuse it. Prefix2022/.0005 lies outside required OOF training prefixes. Missing .001 prefixes2015,2016,2017,2019=40 fits; missing .0005 prefixes2015,2016,2017,2018,2020,2021=60. AC2015..2021 x10 all reusable. Logical cells:290 REUSABLE,210 MISSING_AUXILIARY_FIT; do not confuse these with unique fit counts.

REUSABLE means exact compatible COMPLETE registry artifact verified; MISSING_AUXILIARY_FIT means no exact semantic fit, including when a different lambda or expert generation exists. INCOMPATIBLE would flag a purported matching artifact whose identity fails; AMBIGUOUS would flag unresolved multiple identities. Neither was found. No exact AC coverage is missing; otherwise explicitly report MISSING_AUXILIARY_AC_OOF_COVERAGE and prohibit gate training.

Audit checked registry completion and all receipt hashes for70 AC prefixes and50 final primary V3/50 final AC identities; expert config,48 features,environment,data manifest,seed,100 episodes,train bounds and scaler identity agree. AC preprocessing snapshots match across seeds for each prefix; reused V3 scaler values/schema/fit rows/index match the corresponding AC prefix after removing only run_id/fold labels. All Gen3 frozen file hashes still match; AC learner,training,accounting,environment,feature-scaler and seed code are unchanged from Phase5a556cb97b34f5145f3dd164dd45c943c13480b65. Registry verification, metadata/calendar/hash checks only: no training, metric calculation, gate fitting or new predictions.

### Future namespace and mandatory pretraining gate

New fits only under artifacts/upgrade_v1/gen4_residual_metagate/oof_experts/, immutable run directories and semantic-key locking. Each fit must record purpose=GEN4_OOF_CROSSFIT_ONLY,eligible_for_final_expert=NO,eligible_for_candidate_selection=NO,outer_fold/outer_folds aliases,prefix_train_start/end,prediction_block(s),lambda,seed,expert_method,Git SHA,data manifest/panel hashes,config hash,preprocessing/scaler hashes,checkpoint hash and COMPLETE registry receipt. Existing reusable fits stay in place, referenced read-only; never overwrite Gen3/Gen2/Phase5 checkpoints or edit their manifests. Newly trained clones use final epoch100 only; no best prefix/seed/lambda/checkpoint/history performance ranking. Preserve every completed artifact, including weak ones.

Every future emitted OOF row must pass expert_training_end < prediction_date = decision_cutoff < execution_date <= outer_train_end, strictly < not <=. No train-period predictions may enter gate fitting. Gate training consumes only the7 causal market/risk fields,OOF DQN-V3 and AC proposals,and subsequent realized training-period returns required for the frozen objective. Outcomes are targets for that objective, never decision-time features.

Before later gate training: (A) no missing required coverage cells in a versioned realized-coverage receipt linked to this immutable planning matrix; (B) every required source fit COMPLETE and registry verified; (C) strict inequality on every OOF row; (D) no duplicate semantic fit keys; (E) all final expert checkpoint hashes unchanged; (F) no Gen4 metric used for tuning; (G)2025 CLOSED/access0. All original software tests also remain mandatory. The planning CSV is evidence of today's missing coverage and must not be silently rewritten as completed.

No change to alpha=.50+.10*tanh(b+theta^T*z),range[.40,.60],linear7-feature architecture,no expert history/relation/stateful alpha,no extra penalties,canonical net log-growth,optimizer,success criteria,folds,seeds or2025 policy. Auxiliary implementation is scientifically unblocked; actual auxiliary and gate training are NOT started or authorized by this documentation-only task.
