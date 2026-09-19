# Generation 3 HOLD DQN preregistration ? generation3_hold_dqn_v1

GEN3_STATUS=DESIGN_PREREGISTRATION
GEN3_EXPERIMENTS=NOT_STARTED
GEN3_RESEARCH_TRAINING_STARTED=NO
FINAL_LOCKBOX_2025=CLOSED
strategy_metric_access_count=0

Starting code/research HEAD: b35ffb66fb2ddaf8fd4c28aecdced59916ff02c8. Branch: research/adaptive-meta-upgrade-v1. Original paper baseline remains40da5866d145765e2d21c0c2dbfde036a1bc9fff. The documentation commit containing this document is the Gen3 preregistration identity; a future implementation must record its own SHA separately. Gen2 manifest remainsfee09280adaf5f02fca5a5c55ca00a551c841746c88c3950987f7fda644457a1.
Generation 3 was designed after inspecting Phase-5 and Generation-2 results from2020-2024. These years are POST_PHASE5 METHOD DEVELOPMENT / exploratory post-development evidence, not independent confirmation. Only untouched2025 may later provide final confirmatory evidence, under separate authorization. This registration prevents within-generation outcome-driven changes; it does not remove prior adaptive reuse of development data.

## Question, hypothesis and immutable intervention

Can an explicit learned no-trade decision improve the transaction efficiency, drawdown robustness, and risk-adjusted performance of a discrete-target portfolio DQN beyond Generation-2 reward-based target-change regularization?

Hypothesis: permitting true HOLD will reduce unnecessary target changes and improve risk/cost performance. This is unconfirmed. Test action structure, not another reward sweep. Read GEN3_HOLD_DQN_DESIGN.md for source audit, temporal semantics, observability qualification and limitations.

Action IDs0..7 retain existing templates/smoothing byte/numerically unchanged; ID8 is HOLD. At s_t, q=u=exact internal w_t copy, no rebalance/cost/P; normal market PnL and original base reward remain. HOLD is neither cash nor repeated/nearest target. Resolve before advancing time or reading execution prices; no cached prior episode holdings. State remains30x52 including explicit cash/SPY/SH/TLT. Terminal cancellation semantics unchanged.

Define j*=first maximizing trade index0..7, A=max(Q_trade)-Q_hold. Greedy behavior: trade j* iff A>0; otherwise HOLD. Cross-set ties favor HOLD. Advantage threshold0, NEW_TUNABLE_THRESHOLD=NO. No positive margin/grid/economic hurdle/band/bonus. Existing dimension-generic Double-DQN target argmax and dueling mean remain unchanged; behavior tie handling is explicitly separate from target argmax tie handling. Exploration remains uniform epsilon-greedy over9.

| Model | Actions | Training gap lambda | Role |
|---|---|---|---|
|DQN-V1|8|0|historical comparator only|
|DQN-V2|8|frozen selected per fold|primary comparator|
|DQN-V3|9 including HOLD|inherited selected per fold|sole eligible primary|
|DQN-V3-HOLD-ONLY|9 including HOLD|0|mechanistic diagnostic, never replacement candidate|

V3 reward stays Gen2 r_base-100*lambda*P, P=max(0,L1(q-w)-L1(u-w)), terminal0, applied after original base clipping, no second clipping. HOLD givesP0 without bonus/penalty. V3-HOLD-ONLY follows exactlambda0/base arithmetic. Canonical fees/PnL unchanged and shaping never charged during evaluation.

## Fixed training and data

Only architectural change: final dueling advantage output dimension8->9. Same one-layerGRU64, feature/value/advantage hidden layers, deterministic initialization mechanism; fresh V3 weights, no V2 warm-start/checkpoint conversion. Preserve DoubleDQN, SmoothL1, replay20000, batch64, updateevery4, AdamW lr.0003/weight_decay.0001, gamma.995, tau.01, gradientclip1, epsilon1/floor.03/epochdecay.985, fixed100 chronological epochs, final checkpoint only. CPU/torchthreads1 and known-good C:/Users/ADMIN/anaconda3/python.exe. No early stopping, validation checkpoint choice, extra epochs, best-seed reporting or train+validation refit.

Same Panel A data hash6272bdfa13104f898262abdcbe6851adc5b1b58007071304f99452dc3c06fcea; manifest hash a45c9a6ebec55a0dc6e171c6b1fe9e9b7658fad7287c3bb20a9b367f7ffc7538; fold-file hash93d4945e32f7ab2159d76ac347cbca2003c588731b99f25fa5ca3ef1d64f7691. Same48 technical features, train-only scaling,30-session window, original episode context/reset, initial$10,000, .001 proportional fee, .70 allocation cap, .08 movement clip. No downloads/features/vintage changes. Market/observation/execution clock and guards remain causal and exclude2025.

Seeds in fixed order: [42,7,13,21,37,61,73,89,101,137]. All10 required in every fold. Exact chronology:

```csv
fold_id,train_start,train_end,validation_start,validation_end,test_start,test_end,train_n,val_n,test_n
0,2015-03-31,2018-12-31,2019-01-02,2019-12-31,2020-01-02,2020-12-31,946,252,253
1,2015-03-31,2019-12-31,2020-01-02,2020-12-31,2021-01-04,2021-12-31,1198,253,252
2,2015-03-31,2020-12-31,2021-01-04,2021-12-31,2022-01-03,2022-12-30,1451,252,251
3,2015-03-31,2021-12-31,2022-01-03,2022-12-30,2023-01-03,2023-12-29,1703,251,250
4,2015-03-31,2022-12-30,2023-01-03,2023-12-29,2024-01-02,2024-12-31,1954,250,252
```

Inherited lambda by fold0..4=[.001,.0005,.001,.001,.0005]. Import/hash the five Gen2 validation selection receipts BEFORE any V3 fit/test; no newlambda selection, search or ablation promotion. Validation may produce prespecified diagnostic metrics after fixed training, but may not change lambda/checkpoint/threshold/config. Do not open outer test before configuration/inherited-selection lock and full fold training integrity. Final future configuration, if eligible, inherits fold4 lambda=.0005, not best outer-test lambda; final fitting and2025 evaluation require separate authorization.

Future fit matrix:2 variants x5 folds x10 seeds=100 new fits (50 primary,50 ablation). AC frozen, no retraining. Exact V1/V2/AC/classical identity must be verified before reuse (data, fold/prefix, seed, preprocessing, accounting/cost, architecture/config, code and completion hashes). A mismatch stops reuse for review; do not silently retrain controls or change their definitions.

Future outer evaluation matrix:375 logical records:50 each DQN-V1,V2,V3,HOLD-ONLY and50 each G0-V1,V2,V3, plus25 deterministic classical records. No HOLD-ONLY ensemble is a candidate. Same matched calendars and seeds; no OOF learned gate. Reused records retain original provenance and are not rebranded as new fits. G0 construction reuses frozen AC and existing executed-stream blend/canonical smoothing; no learned weights.

## Metrics and statistical protocol

Report net total/annualized return, Sharpe, Sortino, absolute/signed MaxDD, mean daily L1 turnover, total dollar transaction cost and final wealth; per-run, per-fold, aggregate and seed dispersion. Define for matched fold k/seed s: deltaM=M_new-M_reference; d=abs(MaxDD). med is median over50 pairs; med_k over10 pairs. Positive delta d is worse. Never substitute difference of medians for median paired difference where the latter is specified.

Primary paired comparisons V3-V2 and G0-V3-G0-V2. Secondary V3-V1, G0-V3-G0-V1, HOLD-ONLY-V1. Reuse training/v1/statistics.py moving blocks20,1000 draws, seed42; shared temporal indices across paired strategies/all seeds per fold; deterministic sorted keys, equal-fold weighting and round_trip CSV reads. Report95% CIs for existing metric set, observed equal-fold mean effects separately from gate medians. Report signed MaxDD CI with sign convention and paired absolute-DD gate summaries. No p-values/multiplicity rescue, CI-based retuning or treating50 seeds/folds as independent market histories. No new bootstrap estimator. Repeat reports byte-identically in a new immutable namespace.

## Expert gate ? all required, V3 vs V2

A: med(delta Sharpe)>0.
B: at least3/5 folds have med_k(delta Sharpe)>0.
C: med(delta turnover)<0.
D: med(delta dollar cost)<0.
E: med(delta d)<=0.
F: every fold med_k(delta d)<=.02 (absolute2 percentage points).
G: complete matched50 records, all10 seeds, no-lookahead/registry/accounting/lockbox integrity PASS.

F is frozen as median paired deterioration within each fold, consistent with this gate's paired formulation; it is neither worst individual seed nor difference of marginal medians. Report all seed extremes as diagnostics. No aggregate benefit can compensate for any failed fold risk bound.

## Ensemble gate ? all required, G0-V3 vs G0-V2

A/B: positive median paired Sharpe and>=3 favorable fold medians.
C: median(turnover_G0V3)<=median(turnover_G0V2).
D: median(cost_G0V3)<=median(cost_G0V2).
E: median(d_G0V3)<=median(d_G0V2).
F: each fold median(d_G0V3)-median(d_G0V2)<=.02.
G: expert gate PASS.
H: complete matched artifacts, same frozen AC, integrity PASS.

C-F deliberately use marginal medians as requested for the ensemble; report paired differences too, but never swap estimands to pass. Equality passes noninferiority/risk bounds; zero Sharpe gain fails the strict gain criterion. No relaxation of these gates after outcomes.

## Legacy guard and classical reality check

Report V3-V1 and G0-V3-G0-V1 separately. To make 'not clearly worse than the original system' operational before outcomes, conservatively require both comparisons med(delta Sharpe)>=0, med(delta d)<=0 and every med_k(delta d)<=.02 for candidate eligibility. This is a Gen3 design decision, not a claim that the prompt specified those exact legacy aggregations. No tiny gain over V2 can waive this guard. Return/cost/turnover comparisons remain fully visible even when these guards pass.

Retain BuyHold, EqualWeight, RiskParity, MinVariance, VolTarget unchanged, one deterministic result/fold. Show all absolute results and gaps prominently, including BuyHold raw-return advantage and mismatched market exposure. Classical classification is separate from expert/ensemble/legacy candidate eligibility. Freeze a conservative risk-adjusted classification: G0-V3 equal-fold mean net return>=0 and, against EACH classical method, equal-fold mean Sharpe gap>=-.05 and mean absolute-DD gap<=+.01. These two tolerances are inherited Gen2 descriptive competitiveness margins, not an action threshold or newly tuned number. All raw-return gaps are reported, but raw-return dominance alone is not a veto, including for BuyHold. Stochastic fold means average10 seeds; classical methods are not replicated as10 independent observations.

If primary expert/ensemble/legacy guards all pass: classify RL_NOW_COMPETITIVE_WITH_CLASSICAL if classical guard passes, otherwise RL_IMPROVED_BUT_STILL_WEAK_VS_CLASSICAL. With complete integrity-valid results and both primary median Sharpe deltas<=0: GEN3_NEGATIVE_RESULT. Other complete gate failures: NO_MEANINGFUL_GEN3_IMPROVEMENT. Technical/incomplete evidence is GEN3_TECHNICAL_FAILURE, not a negative scientific result. Primary final verdict: GEN3_CANDIDATE_FOR_LOCKBOX only when expert+ensemble+legacy gates pass; otherwise GEN3_NEGATIVE_RESULT for the defined negative case or NO_GEN3_CANDIDATE. No ablation substitution.

## HOLD and economic diagnostics ? never selection inputs

Save per decision: fold/seed/run, cutoff/execution, action, all9 Q-values, best_trade, Q_hold, A, epsilon/exploration flag, held/raw/executed weights, cancellation, P, base/replay rewards, gross/net returns, dollar costs and turnover. Persisted logs resolve HOLD at the decision's own holdings, not future weights.

Report HOLD frequency by fold/seed/aggregate, full HOLD streak lengths, median/longest streak, A distribution/quantiles, fractions A<=0 and A>0, HOLD->trade and trade->HOLD frequencies,9x9 switching count and conditional-probability matrices, trade-only raw-target distance and executed movement, turnover/cost. Define action switching as changed categorical index; economic movement separately as turnover>0. Exclude terminal-cancelled rows from action-mechanism denominators and include them in canonical performance; publish both row counts. Streaks never cross seed/fold/episode boundaries. Report empty conditional sets as NA, not fabricated zeros. Primary descriptive aggregates first summarize within seed, then fold, then equal-fold mean; pooled distributions are labeled pooled.

Economic outcome alignment: at cutoff t, action executes next close t+1; same arriving (t,t+1] PnL belongs to prior holdings. Report canonical associated arriving net return and, separately as the primary post-execution association, the next scored row (t+1,t+2] net return linked to action_t. Omit boundary rows without a subsequent scored interval. Later transaction costs in that next row are explicitly attributed to its actual action, not a causal effect of HOLD_t. No counterfactual reconstruction or causal claims.

For a threshold-free descriptive contrast, high-frequency switching means two consecutive categorical switches using only current/prior actions; persistent HOLD means at least two consecutive HOLD decisions up to the current decision. First two rows lack sufficient history. Fixed definitions, no sweeping/tuning, no selecting regimes based on realized returns. Compare post-execution outcomes and sample counts; groups are endogenous and not exhaustive. Market regime/exposure differences limit interpretation.

## Mandatory pretraining software gates ? specified, not executed here

All22 tests below must PASS in a separately authorized implementation/synthetic phase before ANY research training:

1. HOLD copies internal holdings exactly, including finite-precision cap-edge cases.
2. HOLD turnover exactly0.
3. HOLD rebalance cost exactly0.
4. HOLD target-gapP exactly0.
5. Existing holdings still earn canonical market PnL under HOLD.
6. Cash differs from HOLD for nonzero holdings; coincides economically only at all-cash state.
7. All8 original action targets/smoothing/ledgers remain byte or numerical regression-identical as applicable.
8. Both online/target networks output9 Q-values; hidden architecture unchanged.
9. Replay accepts/samples/gathers action8.
10. Existing DoubleDQN online selection/target gather/terminal mask support9 actions unchanged.
11. Dueling aggregation averages all9 advantages correctly.
12. Existing epsilon exploration can sample index8 without altered epsilon schedule.
13. Greedy inference can HOLD without bonus or extra threshold.
14. A exactly equals max(Q[0:8])-Q[8].
15. Zero-margin gate is equivalent to nine-action maximizing behavior WITH HOLD-favoring ties; test all-equal, exact cross-set ties and positive/negative advantages. Do not confuse with bare first-index torch.argmax.
16. Gen2 P/formula/scale/reward placement unchanged for trade actions.
17. No HOLD bonus/penalty and no inference shaping/extra cash fee.
18. Seed determinism and fresh9-output initialization repeat across isolated runs.
19. Causal observations, train-only scaler and decision/execution alignment; future perturbations cannot change an earlier decision.
20. Separate immutable registry namespace, complete/hash checks, preserved baselines, unique worker keys and refusal of unauthorized retries.
21.2025 guards reject loader/environment/metric/training access; no allow_lockbox=True path.
22. Canonical transition, equity, costs, reward and terminal cancellation unchanged.

Additional critical state-dependent test: same market inputs/different current portfolios must produce appropriately distinct account observations and HOLD must resolve exactly the respective current internal holdings. Reset, consecutive decisions, cache on/off, episode boundaries, stale targets and injected future prices must never substitute t+1, cached or previous-episode holdings. Also test G0 blend uses V3's executed stream without forcing ensemble HOLD.

## Artifact, failure, candidate lock and reporting policy

Future outputs only artifacts/upgrade_v1/gen3_hold_dqn/. Freeze a run manifest before fits: code/preregistration/design hashes, environment versions, full data/features/scaler/config, folds/seeds, inherited Gen2 selection hashes, control/AC/classical source identities, action/tie semantics, statistical/gate definitions. Never mutate historical/Phase5/Gen2 datasets/checkpoints/reports/configs/selections. Only verified COMPLETE artifacts are reusable; no checkpoint-file-count completion inference. One coordinator, at most4 intended CPU workers, unique semantic keys, pre-materialized shared inputs and exact run/config provenance. Implementation compatibility failures STOP rather than silently widening scope.

Allowed technical reruns: process crash, machine shutdown, filesystem/environment/registry failure, deterministic implementation bug. Preserve interrupted artifacts and append explicitFAILED receipts, same fold/seed/config/data/method, new run ID linked to failure. A checkpoint continuation is allowed only with an already validated deterministic resume contract; otherwise restart incomplete attempt with original seed. Never repeat valid COMPLETE runs for performance, omit losing seeds or change thresholds after inspection. Keep separate technical-rerun and performance-retrain counters (latter0).

Future report must contain complete fit/reuse/retry matrix, inherited lambda sources, all metrics/folds/seeds, five paired comparisons and CIs, each expert/ensemble/legacy criterion, classical table/classification, HOLD/Q/action/economic diagnostics, report repeat hashes, limitations and final verdict. No new Gen3 outcomes are inspected during this design task.

Only after all candidate criteria pass may a future run create GEN3_FINAL_METHOD_CANDIDATE_LOCK.json, freezing exact HOLD/action/tie definitions, inherited lambda mechanism (finalfold4=.0005), fresh9-output DQN architecture/training, frozen AC identities, G0 construction, features/scalers, accounting/costs, statistical protocol, code/data/preregistration/artifact hashes and preprocessing. This is a method lock, not a claim that a final-fit checkpoint already exists. STOP there. Separate review authorizes any final fit and one-time2025 confirmation. Failure creates no candidate lock.

Design approval STOP conditions: missing/insufficient observable holdings, accounting change needed for HOLD, temporal ambiguity, unrelated architecture/loss changes required, inability to preserve Gen2 reward, or any2025 access. No automatic remediation or silent amendment. No push. Implementation and research training require subsequent user authorization.

## Existing evidence identity

Gen2 report hashes were checked against its saved REPORT_HASHES.json; no metrics/report was recomputed. Saved coordinator records COMPLETE,5 folds,100 fits, byte-identical repeat report and lockbox access0. Gen2 summary SHA256: eab7d2adc82a99572057ec91082663e272af875ca6a83d3a100a23e948d5653b. Existing selections and source identities remain immutable:

```json
{
  "0": {
    "lambda": 0.001,
    "selection_sha256": "a85ca4ebfb5745e7ca0b94361eb2aa623329e502af97b2dd32762ccb4e8df869"
  },
  "1": {
    "lambda": 0.0005,
    "selection_sha256": "cd52dca703c3c7241c258a7c26e4e140a75af4db46262998aa3924e7b760f352"
  },
  "2": {
    "lambda": 0.001,
    "selection_sha256": "381b3fba612985be2bb728ce5323da75fb76656198f1d3edb9ba54a277ede729"
  },
  "3": {
    "lambda": 0.001,
    "selection_sha256": "457e26b1ba38065140522b89f580cc4742917bc79e5d34b0749d23a2ce017a26"
  },
  "4": {
    "lambda": 0.0005,
    "selection_sha256": "2163b9a4adab1dd05da9c2be37d1b3cd9379f1d7c13bcd0fc93bb6a3445ef723"
  }
}
```
