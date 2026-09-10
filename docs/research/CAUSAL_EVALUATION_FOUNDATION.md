# Phase 3 - causal evaluation foundation

Date: 2026-09-10. Branch: `research/adaptive-meta-upgrade-v1`.

Engineering state: `EVALUATION_READY` (implemented and tested infrastructure).
Overall verdict: `EXTERNAL_DATA_REQUIRED`. Primary research execution: `NO_GO`.
The engineering state does not certify the proxy inputs as a primary research dataset.
No trainable MetaGate, full experiment matrix, paper edit, download or push occurred.

## Identity and evidence

```
ORIGINAL_RESEARCH_HEAD_SHA=40da5866d145765e2d21c0c2dbfde036a1bc9fff
UPGRADE_BRANCH_START_SHA=196f9a13ab261c741ce55a1047855554943184e7
IMPLEMENTATION_TESTED_SHA=18e2a52ee6f3d8eeb11d171129fb53f5ac6b3f18
```

Main remains at the branch-start SHA; the historical tag remains on the original research SHA.
The later documentation commit is not the historical paper baseline.

Local ignored evidence:

- `artifacts/upgrade_v1/data_manifest/V1_DATA_MANIFEST.csv` and `.md`.
- `artifacts/upgrade_v1/folds/fold_plan.csv`.
- `artifacts/upgrade_v1/validation/ordered_7830ed0ff828404288d147bb433b20b4/VALIDATION.json`: ordered validation, source hashes and per-stage logs.
- `artifacts/upgrade_v1/validation/phase3_historical_hashes.json`: 374 frozen-manifest hashes matched; excludes only the previously authorized original `DECISION_LOG.md` path. Archived copies are included in verification and unchanged.
- `artifacts/upgrade_v1/smoke/20260910T025644Z_ae218048/SMOKE_RECEIPT.json`: nine completed registered smoke runs, aggregate and paired diagnostic receipts.
- `artifacts/upgrade_v1/validation/PHASE3_FINAL_RECEIPT.json`: final branch/commit/status receipt written after the documentation commit.

## Existing implementations and exact deltas

| Capability | Prior classification | Reuse / implemented delta |
|---|---|---|
| DQN, online TD AC, GRU64 models | EXISTS_AND_VERIFIED | Existing agents and update methods; new fold-boundary training adapter, train-only scaler and canonical validation metrics. No new expert architecture. |
| Fixed AC/DQN and adaptive score | EXISTS_AND_VERIFIED | Fixed alpha remains .5; adaptive calls `training.ensemble._adaptive_ac_weight` unchanged on canonical V1 expert ledgers. |
| Environment templates, cash, smoothing, costs | EXISTS_AND_VERIFIED | Subclass reuses templates and `_smooth_target_weights`; explicit next-close clock and one canonical ledger replace only V1 timing/accounting. |
| Technical formulas | EXISTS_AND_VERIFIED | Reuses `utils.data_loader.calculate_technical_indicators` on complete bars; exposes selected technical columns, never its loader/download path. |
| Volatility targeting | EXISTS_AND_VERIFIED | Calls `MultiAssetTradingEnv._apply_portfolio_vol_target` directly with a past-only raw-price adapter. |
| Raw relation mechanics | EXISTS_BUT_PARTIAL | Shared trailing-return/sample-covariance helper exposes signed correlations and diagnostics. Legacy graph adjacency/stress transforms are unsuitable as raw causal features and are not used as a portfolio override. |
| EqualWeight, risk parity, minimum variance | NEW_AND_JUSTIFIED | Missing standalone matched comparators; all execute through the same V1 environment. |
| BuyHold | EXISTS_BUT_PARTIAL | New matched capped-SPY target convention with entry cost; archived BuyHold remains unchanged. |
| True walk-forward / immutable run registry | EXISTS_BUT_PARTIAL | Existing split/config/output primitives extended by chronological fold builder, provenance and exclusive run artifacts. |
| Bootstrap / aggregation | EXISTS_BUT_PARTIAL | Moving-block concept from `research_summary._moving_block_sample`; new shared block indices preserve paired time samples, fold clusters avoid treating seeds as independent markets. |

## Causal protocol and accounting

At after-close cutoff t the state includes only features available by t. A frozen target executes at close t+1; old holdings earn the t-to-t+1 price move. The new weights pay turnover cost at execution and earn exposure only on the following interval. State includes executed weights/cash, so sequential TD training retains the delayed-action state.

`V_next = V_previous * (1 + gross_return) * (1 - fee * L1_target_turnover)`.
`net_return = V_next / V_previous - 1` is the only metric-return source.
Dollar cost is post-gross/pre-cost wealth times the cost fraction. Initial capital is included in drawdown; entry orders pay cost. At the last scored close, new orders are cancelled and existing holdings are marked to close without compulsory liquidation. This prevents charging a final order that cannot earn a scored future interval.

This preserves the declared target-weight approximation: holdings do not drift as explicit shares, implicit cash earns zero, and L1 turnover measures changes between successive target weights. It is not a share-level self-financing execution simulator. The same approximation applies to all V1 comparison methods. Defaults: allocation cap .70, per-asset target change .08, proportional fee .001. No leverage, new cash action or friction model is introduced.

The V1 reward is clipped to [-5,5]: `100 * (log1p(net_return) - .10*abs(min(net_return,0)) - .005*turnover - .003*drawdown)`. It is recorded separately from canonical financial metrics. Other legacy reward modes remain available only through legacy dispatch; they are not silently enabled in V1.

Logs retain float precision, previous/gross/net/cost/next values, previous/proposed/executed weights, cutoff/execution/return endpoints, terminal cancellation, run/fold/seed/protocol identity. `ledger_metrics` validates multiplicative accounting, dollar costs and continuity before computing wealth, return, annualized return, Sharpe, Sortino, drawdown, turnover and cost. Sharpe/Sortino reuse existing repository conventions; annualization is 252 observations/year, conditional-negative-return deviation for Sortino, and default zero risk-free return.

`make_environment(..., protocol_version='v1_causal')` defaults to V1; explicit `legacy` returns the unchanged legacy environment. Legacy offline replay writes into new validation directories, never old result paths.

## Preprocessing and availability

`FoldScaler` fits only rows within the declared training bounds, records row count/hash, schema, fit bounds, fold, run and model-selection stage, and serializes means/scales/variances. Validation/test only transform. Final train+validation refit is rejected until a distinct stage is implemented.

`align_available` uses backward as-of on `available_at`, never nearest/future matching. Verified timestamps must be supplied explicitly. Date-only market observations use modeled next-session after-close availability, followed by next-close execution. Maximum carry age defaults to seven calendar days. Missing initial observations remain missing; missing releases do not resurrect an earlier value. Duplicate release timestamps require explicit upstream resolution. Publication-sensitive sources without verified availability are rejected. No price fill, backward fill or future interpolation is introduced.

The local options snapshot contains 73 non-session observations; these are explicitly excluded using the local SH trading calendar before next-session availability alignment. Only these columns are exposed:

- `Options_SPY_PutCallRatio_Z20`
- `Options_SPY_ATM_PutCallRatio_Z20`
- `Options_CreditStress_PutCall_Z20`
- `Options_TLT_PutCallRatio_Z20`

Short-interest descendants, RiskOff/BondStress composites and chunk-sensitive IV-skew features are excluded. A date-only lag is an assumption, not proof of vendor point-in-time history. VIX/yield/DXY snapshots are absent and not fabricated. The technical wrapper supplies a constant only to the unused legacy VIX input slot and does not expose it in any returned feature; realized `Volatility_20` keeps its separate name.

Feature configurations: F0 market returns; F1 market+technical; F2 market+macro; F3 market+safe options; F4 market+relations; F5 full; F6 full minus options; F7 full minus relations. Missing groups fail explicitly. Current loader exposes market/technical/options; callers may attach `relation_context(raw_prices)` on the same fixed eligible calendar. Relation warmup remains NaN and must be resolved before locking common folds. F2/F5/F6/F7 cannot run without a causal macro input. No full ablation was run.

## Dataset and proposed folds

`UPGRADE_V1_DATASET_SNAPSHOT` manifest SHA256:
`0ff6d493525344ef457a59cff04643ac6df3ef8b80b6fd85327082ef625306c1`.

The manifest hashes the actual local SPY proxy, SH, TLT and options files, with ranges, row counts, columns, missing/lag policies and quality. Source row counts include source metadata rows where present; first/last dates use valid parsed dates. The common complete market/technical calendar has 1,941 observations, 2015-03-31 through 2022-12-30 after technical warmup. Execution prices are intersected and incomplete rows excluded rather than filled. Gaps and the source-session assumptions must be reviewed against a verified exchange calendar before primary runs.

**EXTERNAL_DATA_REQUIRED**: verified SPY OHLCV at least 2015-01-02 through 2022-12-30. Local SPY O/H/L are synthetic and volume is options volume. SH/TLT adjustment, dividend and corporate-action provenance also needs reconciliation. VIX/yield/DXY/credit snapshots with a defensible availability convention are required for macro-containing groups. No download was attempted. Any replacement inputs must get a new versioned manifest path; existing manifests and outputs cannot be overwritten.

These are calendar-supported *proxy-data proposals*, not certified primary folds:

| Fold | Train | Validation | Test | Rows (train/val/test) |
|---|---|---|---|---|
| 0 | 2015-03-31 to 2018-04-03 | 2018-04-04 to 2019-04-04 | 2019-04-05 to 2020-04-08 | 756 / 252 / 252 |
| 1 | 2015-03-31 to 2019-04-04 | 2019-04-05 to 2020-04-08 | 2020-04-09 to 2021-04-14 | 1008 / 252 / 252 |
| 2 | 2015-03-31 to 2020-04-08 | 2020-04-09 to 2021-04-14 | 2021-04-15 to 2022-04-12 | 1260 / 252 / 252 |

Expanding train, initial 756 observations, validation/test 252 each, step 252. Three approximately annual non-overlapping test windows are preferred to many tiny Sharpe windows. The remaining 2022 tail cannot make a full fourth test fold. The builder also supports rolling train windows. First training observations provide warmup; validation/test may consume prior feature context but only their own reward endpoints are scored. Smoke keeps 61 prior raw-price rows for 60-return risk estimates and a 30-row model observation window.

## Baselines and relation interface

All five classical methods use the same cap, smoothing, fee, score dates and canonical ledger. EqualWeight targets cap/3. RiskParity minimizes squared deviations from equal variance contribution; MinVariance minimizes quadratic portfolio variance. Both use trailing 60-return sample covariance, minimum 20 observations, .10 diagonal shrinkage, ridge `1e-6 * mean_variance`, nonnegative simplex weights and SLSQP tolerance 1e-12/max300 iterations. Insufficient data or optimizer failure gives a logged deterministic EqualWeight fallback. VolTarget applies the existing downward-only volatility scaler to EqualWeight with target daily volatility .01, using past-only prices. BuyHold targets .70 SPY/zero SH/TLT each decision, ramped by shared smoothing: it is constant target weight, not a fixed-share purchase.

The fixed ensemble has alpha=.5. HistoricalAdaptive uses the original 20-prior-observation score `Sharpe - 1.50*abs(MDD) - .35*mean(turnover)`, temperature1 and alpha clipped [.25,.75]. Current/future realized return is excluded. Expert executed targets are known at the recorded decision cutoff; composite targets then pass through ensemble smoothing. Legacy rounded logs are rejected. Completed expert streams can be reloaded using `load_expert_run`, which verifies registry hashes and fold/selection provenance; matching costs/constraints/timestamps are checked before ensemble execution.

Existing GRU64 DQN and online TD AC use their existing optimization/update methods. The adapter selects checkpoints using canonical validation Sharpe, never test. Seeded fresh models/optimizers are created per fold. Smoke uses one episode, DQN batch64/update every4 and AC update every4; no teacher pretraining or online teacher is enabled. Teacher imitation is not claimed reproduced by this adapter. Architecture compatibility and basic training/evaluation are established; primary episode counts and any teacher variant require a locked config before test, not test-driven tuning.

Seven causal raw-price relation features are exposed: `corr_SPY_TLT`, `corr_SPY_SH`, `downside_corr_SPY_TLT`, `beta_TLT_SPY`, `hedge_effectiveness_TLT`, `vol_ratio_TLT_SPY`, `corr_SPY_TLT_change`. Defaults: trailing60 returns, minimum20, downside correlation requires at least5 negative-SPY observations, relation change subtracts the correlation20 sessions earlier. Beta is cov(SPY,TLT)/var(SPY); hedge effectiveness is squared correlation (unconstrained theoretical variance reduction, not a long-only allocation claim); volatility ratio is sd(TLT)/sd(SPY). Undefined/warmup values remain NaN. Shared helpers: `trailing_returns`, `regularized_covariance`; no new graph or hard hedge portfolio rule.

## Registry, seeds and statistics

`RunRegistry` requires clean source Git state and records SHA, canonical config/hash, dataset-manifest hash, fold bounds, seed, model/protocol, cost mode and UTC time. Creation and artifact writes are exclusive. Immutable `run.json` records RUNNING; a separate hashed `completion.json` records COMPLETE or FAILED and result paths. `verify` checks hashes and returns effective terminal status. Completed directories reject additional writes and reused run IDs. Checkpoints, scalers, full-precision trades, training history and metrics are traceable per run. This is application-level overwrite protection and hash detection, not OS write-once storage.

`seed_everything` extends `training.data.set_seed` with CUDA if available, deterministic Torch algorithms/CuDNN flags, DataLoader generator/worker seeds, environment reset and action-space seed. Explicit seed lists are validated; phase3 CLI caps smoke at two seeds. Tests verify Python/NumPy/Torch CPU, action and shuffled DataLoader repeatability. Cross-device/CUDA equivalence is not claimed.

Paired bootstrap requires identical fold/seed keys, dates, protocol, dataset, test bounds and cost mode. It samples contiguous temporal blocks with shared indices across both methods and all seeds within a fold; fold means receive equal weight. It reports paired metric deltas/95% intervals, not a significance claim. Fold-cluster aggregation reports mean, sample SD, median and intervals for return/wealth, annualized return, Sharpe, Sortino, drawdown, turnover and cost. With one fold the aggregate CI is explicitly non-informative. Later comparisons must lock comparator selection on validation and account for the modest number of independent folds.

## Validation and smoke outcome

All required gates PASS independently: CAUSAL_PREPROCESSING, ACCOUNTING, LEGACY_REGRESSION, WALK_FORWARD_INFRA, CLASSICAL_BASELINE, RUN_REGISTRY and SMOKE. Ordered runner performed syntax checks and 29 test executions (25 unique tests), stopping on any failed gate. A scaler PASS; B future technical/state/scaler and synthetic macro/VIX perturbation PASS; C options PASS; D no bfill PASS; E relations PASS; F timing PASS; G fold isolation PASS; H canonical accounting PASS; I historical score cutoff PASS; J inner-stacking isolation fixture PASS (no gate training); K availability PASS; L provenance/immutability PASS. Absent real macro/VIX data are covered by alignment fixtures only.

Fixed/options/Meta legacy replay maximum equity delta is 1.8189894035458565e-12; return/turnover deltas are below 1e-16, within tolerances 1e-8 equity/1e-12 return and turnover. Historical files and 374 checked manifest hashes remain unchanged.

One seed42 smoke used train120/validation30/test40 rows: train 2015-03-31 to2015-09-18, validation2015-09-21 to2015-10-30, test2015-11-02 to2015-12-29. Each DQN/AC trained one episode/90 transitions with finite nonzero training loss. DQN, AC, all five classical methods, Fixed50/50 and HistoricalAdaptive produced nine completed runs, 40 scored rows each, verified result hashes, canonical metrics and paired/aggregate diagnostic CSVs. Every run carries `SMOKE_ONLY_NOT_PAPER_RESULT`. These are integration checks, not comparative performance evidence or a negative/positive research finding.

The first smoke invocation stopped before training because Windows newline normalization caused a false immutable-manifest mismatch. Commit18e2a52 fixes byte-for-byte repeat verification and adds a regression test; no prior artifact was changed or removed. The subsequent smoke passed.

## Entry points and next boundary

```
python -m scripts.validate_v1_foundation
python -m scripts.run_v1_foundation --prepare-data
python -m scripts.run_v1_foundation --smoke --allow-proxy-data --seeds 42
```

These do not download data. A smoke invocation creates a fresh run tree; it never overwrites a completed run. Full experiment orchestration is deliberately not launched. Future primary data preparation must use a new manifest identity and lock common feature calendars before fair V1 experiments. Frozen legacy results remain `LEGACY_FROZEN_REFERENCE`; future reruns of comparison methods must use matched `V1_CAUSAL_COMPARISON_BASELINES`. Resolve primary input provenance before claiming `READY_FOR_METAGATE_IMPLEMENTATION`; the Phase3 overall verdict stays `EXTERNAL_DATA_REQUIRED` / `NO_GO`.
