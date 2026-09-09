# Phase 2: temporal and no-lookahead audit

Date: 2026-09-09. Starting HEAD: `a7b39e5bc1e72551bf047ebc2e85056e5e7a8f45`; branch main; starting worktree clean.
`ORIGINAL_RESEARCH_HEAD_SHA=40da5866d145765e2d21c0c2dbfde036a1bc9fff` is immutable.

Verdict: **HISTORICAL_LEAKAGE_CONFIRMED_BUT_CONTAINED**. Confirmed scope: validation statistics enter preprocessing in the inspected historical/current training protocols; current fallback code has a future-dependent backfill path. This does not prove test-return leakage in every historical run or quantify its effect. The archive remains unchanged. A clean upgraded protocol is specified separately, not implemented or certified by this audit.

Evidence: inspected AGENTS.md and all six research context/audit documents requested; frozen BASELINE_MANIFEST.md, META_METRIC_RECONCILIATION.md and DATA_MANIFEST.md; current source and archived_runs/positive_baseline_8a2018b source; selected expert/ensemble logs; raw options headers/samples. Read-only synthetic function probes supplement static tracing. No downloader, training entrypoint, data builder, historical replay or result writer was invoked.

## 1. Data partition audit

Current `training/pipeline.py:89 build_datasets` invokes `load_multi_asset_data(scale=False)`, then `training/data.py:34 train_test_scale`. Archived positive `main.py:648` uses the same split order with its own loader and scaler helper (`main.py:60`). Let D be the exact cleaned chronological panel with N rows; p=floor(.8*N), m=floor(.85*p).

| Required boundary | Exact source expression | Recoverable calendar value |
|---|---|---|
| TRAIN_START | D.index[0] | UNKNOWN_FROM_REPOSITORY |
| TRAIN_END | D.index[m-1] | UNKNOWN_FROM_REPOSITORY |
| VALIDATION_START | D.index[m] | UNKNOWN_FROM_REPOSITORY |
| VALIDATION_END | D.index[p-1] | UNKNOWN_FROM_REPOSITORY |
| TEST_START, partition | D.index[p] | UNKNOWN_FROM_REPOSITORY |
| TEST_END, partition | D.index[N-1] | UNKNOWN_FROM_REPOSITORY |
| TEST_START, saved evaluated rows | test.index[30] | 2021-07-28 |
| TEST_END, saved evaluated rows | test.index[len(test)-2] under normal termination | 2022-12-29 |

Saved selected logs contain 360 rows. The requested input interval 2015-01-01 inclusive to 2023-01-01 exclusive and local raw dates are not the missing historical cleaned panel. Do not manufacture exact train/validation dates by rebuilding from a different fallback. The logged start is after lookback warmup, not the partition boundary. Early bankruptcy could shorten another run, so derive its end from its own trace.

Train/validation/test positional slices are disjoint and ordered. Unique monotonically increasing dates are assumed, not explicitly asserted: duplicate source dates could undermine timestamp disjointness or multiply joined rows. Current AC validation subwindows are subdivisions of validation, not walk-forward. Their minimum-length/end construction can overlap when validation is short; no historical exact length is recoverable to certify all subwindows. Neither trainer updates parameters from the passed test environment; evaluation logs are produced after training. Validation selects checkpoints; teacher generation uses training environments. Planning sections around 907-937 explicitly compare test-period options/meta candidates and retain the best Sharpe candidate: final-period model-selection contamination is documented, although the complete search history is unavailable.

| Component | Train access | Validation access | Test access | Safe? | Evidence |
|---|---|---|---|---|---|
| Technical rolling construction | Uses preceding raw history | Computes trailing features | Computes trailing features | Conditional: no fitted future statistics in these formulas | utils/data_loader.py:35 |
| Scaler | Fits model-train rows | Also fits validation rows | Transform only in active pipeline | No for strict validation isolation | training/data.py:34; pipeline.py:100-103 |
| Expert optimization/replay | Training transitions | No gradient updates directly; checkpoint selection | Not passed to trainers | Conditional on corrected preprocessing and chronological source | training/trainers.py train_dqn/train_ac/train_sac |
| Teacher warm start | Training environment states; DQN teacher | Teacher checkpoint can be validation-selected | No direct test input | Validation/model selection is not a clean untouched dataset; no direct test gradient path found | trainers.py:15; pipeline.py:169 |
| Archived rule search | Whatever df caller supplies | Function label says validation | No intrinsic prohibition | Caller-dependent; not active default multi-asset warm-start | archived main.py:109 select_trend_rule |
| Historical adaptive score | No training fit | No fitted model | Prior completed test rows only | CAUSAL as a score; upstream provenance separate | ensemble.py:90 |
| Manual ensemble/config retention | Not a controlled search registry | No locked selection trace recovered | Saved holdout metrics informed selection | No for an untouched confirmatory final test | planning.md:907-937 |
| Metrics/bootstrap | No model fit | Can evaluate | Full period used for retrospective reporting | Safe only as reporting, not future decision context | training/metrics.py; research_summary.py |

## 2. Scaler audit

**HISTORICAL_SCALER_BEHAVIOR=TRAIN_PLUS_VALIDATION** for the active pipeline and archived positive main. `StandardScaler()` is instantiated per dataset load; fit_transform receives all feature columns over D[0:p], before model-train D[0:m] and validation D[m:p] are separated. Both partitions inherit the same fit; test uses transform. This is `HISTORICAL_SCALER_PROTOCOL_LIMITATION`, not authorized final retraining after parameter lock.

Scaling is one estimator with an independent mean/variance per column, not one pooled statistic across assets. Asset blocks are named separately. Macro/options numeric selected features share this estimator as additional columns; raw helper risk values, execution closes and appended cash/weights are not in feature_cols and are not standardized by it. Rolling options/macro Z20 transforms are separate trailing computations, not a second full-panel StandardScaler. Scaler returned by build_datasets' helper is discarded; no persistent fit timestamp or scaler artifact.

Dormant alternatives: current loader `load_and_preprocess_data` and `load_multi_asset_data` default scale=True and fit_transform the full supplied panel (lines 385-387 / 469-471); archived loader has equivalent defaults. Classification for that path is FULL_DATA and unsafe if called before splitting. Active main passes scale=False, so do not claim that it fits on final test merely because the default exists.

Read-only synthetic probe of exact extracted helper: N=100, p=80, m=68, x=0..99 gives scaler mean39.5; strict model-train mean33.5. Perturbing only test rows80..99 leaves fitted statistics unchanged. This verifies scope; it does not recreate missing historical fit statistics. Upgraded contract: fit on TRAIN_FOLD only; transform validation/test; persist fit-row hashes and endpoints. Optional train+validation final refit requires prior locked hyperparameters, a separately identified scaler/model and no reuse of that validation score as unbiased evidence.

## 3. Feature causality

For raw row date d, windows below include d unless stated otherwise. CAUSAL_IF_DECISION_AFTER_CLOSE describes the mathematical row once all daily inputs are available, not authorization to fill at that same close. All scaled inputs additionally inherit the scaler limitation. Complete availability must include the source publication timestamp.

| Feature group | Exact input support / function | Classification and qualification |
|---|---|---|
| Return | C[d]/C[d-1]-1; calculate_technical_indicators | CAUSAL_IF_DECISION_AFTER_CLOSE; implicit pct_change fill defaults must be removed in v1 |
| Momentum10/20/60 | C[d]/C[d-k]-1 | CAUSAL_IF_DECISION_AFTER_CLOSE |
| SMA5/20/50 and distances | Last k closes including d; C[d]/SMA_k[d]-1 | CAUSAL_IF_DECISION_AFTER_CLOSE |
| SMA slopes | SMA20[d]/SMA20[d-5]-1 (25 closes); SMA50[d]/SMA50[d-10]-1 (60 closes) | CAUSAL_IF_DECISION_AFTER_CLOSE |
| RSI | EWM gains/losses of backward differences, alpha1/14, adjust=False; prefix through d | CAUSAL_IF_DECISION_AFTER_CLOSE; fill100 is constant, not future-derived |
| MACD | EWM spans12/26, adjust=False, prefix through d | CAUSAL_IF_DECISION_AFTER_CLOSE; recursive state must carry only prior history |
| Volatility20 | Sample std of last20 returns (21 closes) | CAUSAL_IF_DECISION_AFTER_CLOSE |
| Trend / fast trend | C[d], SMA20/50 or SMA5/20 | CAUSAL_IF_DECISION_AFTER_CLOSE |
| Relative OHLC | O[d]/C[d], H[d]/C[d], L[d]/C[d] minus1 | CAUSAL_IF_DECISION_AFTER_CLOSE; synthetic fallback OHLC is not genuine intraday evidence |
| Volume ratio | Volume[d]/mean(Volume[d-19:d])-1 | CAUSAL_IF_DECISION_AFTER_CLOSE |
| VIX real close/change | Same-date VIX daily close and preceding value | UNRESOLVED_TIMESTAMP at equity close; different source closing/publication times not represented |
| VIX realized fallback | Trailing20 std then bfill().ffill() | LOOKAHEAD_CONFIRMED for backfilled earlier entries; downstream exposure discussed below |
| Yields/DXY | load_macro_features: daily change,20-period momentum,Z20, yield spread/inversion, threshold risk aggregate | UNRESOLVED_TIMESTAMP; trailing formulas but no availability/vintage contract |
| SPY options put-call/ATM | build_spy_features groups QUOTE_DATE daily sums; ATM abs(strike_distance_pct)<=.05; Z20 and ratio momentum20 | UNRESOLVED_TIMESTAMP; EOD aggregates, not a pre-close signal |
| SPY IV skew | Daily put/call IV means; difference; Z20 | UNRESOLVED_TIMESTAMP; aggregation defect below is separate from causality |
| HYG/LQD/EMB context | build_bond_etf_features daily put/call, short-interest ratio, optional spread, Z20 | UNRESOLVED_TIMESTAMP, especially short-interest publication/vintage. EMB not directly in compact inputs |
| Credit stress | Same-row mean of HYG/LQD put-call Z20 | UNRESOLVED_TIMESTAMP inherited from components |
| Bond stress | Same-row mean of TLT put-call Z20 and short-interest Z20 | UNRESOLVED_TIMESTAMP; one-day shift alone cannot certify delayed short-interest |
| Options composite | Mean of present stress groups, fixed clipping to[0,1], threshold.65 | UNRESOLVED_TIMESTAMP inherited; partial component availability/skipna changes composition |
| Correlation graph / hedge diagnostics | Entire supplied past state window; details section10 | CAUSAL window math, POTENTIAL_LOOKAHEAD via preprocessing and input alignment |

No centered rolling or explicit negative shifts were found in these feature constructors. EWM uses the chronological prefix, not future data. Feature construction before partitioning can legitimately use earlier train context for later validation rows; it must not use later rows to repair earlier missing values or fit preprocessing. A causal row formula does not remove model-selection bias.

## 4. Missing-value handling

Search covered current and ignored archived Python source: fillna/ffill/bfill/interpolate/nearest/merge_asof/reindex/fallback. No interpolation, nearest-fill or merge_asof implementation was found in inspected research source. pct_change's implicit missing-value behavior depends on pandas version; v1 must specify fill_method=None rather than rely on historical package defaults.

| Feature/data | Current fill | Can use future? | Historical risk | Upgrade rule |
|---|---|---|---|---|
| VIX proxy | _vix_or_realized_proxy: bfill then ffill | Yes, earlier proxy comes from first future valid20-return window | Confirmed code path; usage/impact on saved expert run unknown | No bfill; leave initial unavailable rows missing/drop after causal warmup |
| Technical RSI | fillna(100) | No | Arbitrary initial value, not leakage | Explicit documented initialization/mask |
| Macro panel | concat.sort_index().ffill() | No if sorted | Unlimited staleness and source-release ambiguity | Availability-based forward carry with configured staleness |
| External joins | df.join(...,left).ffill() across entire frame | Not on a verified sorted unique index | Can fill execution prices/OHLC-derived values too, not just external columns; no stale-age cap | Column-specific fill; never manufacture executable prices; assert ordering/uniqueness |
| Options builder | inf->NaN then ffill, sorted index | No chronological future fill | Stale options, possibly partial composite components | Mask missing components; justify source-specific carry and maximum age |
| Put/call volume | fillna(0) for total volume; sum skips NaNs | No | Missing feed can look like zero trading | Preserve missingness unless vendor semantics prove zero |
| SPY synthetic Open | prior Close.shift(1).fillna(current Close) | First Open depends on later same-day close | Invalid genuine open execution assumption | Never use synthetic Open as historical tradable fill |
| Price source fallback | Yahoo first, then local; no stitching provenance | Not inherently future-looking | Different versions/adjustments; SPY OHLC/volume synthetic | Pin source/hash; no silent fallback or regeneration |
| Archived source | RSI constant fill, dropna, optional full scaling; no VIX proxy fallback | No bfill in archived loader | Do not attribute current fallback usage to archived run without evidence | Preserve attribution distinction |
| Offline expert alignment | Missing/malformed weights -> zero; dictionaries can collapse duplicate dates; Meta inner join | No future fill by itself | Silent strategy/date changes; missing periods alter return intervals | Fail on duplicates/missing mandatory rows; log explicit exclusions |
| Initial technical/merged rows | dropna over whole selected frame | No future fill directly | Warmup/sample membership changes by optional data columns | Freeze availability-based eligible calendar; matched ablation dates |

Synthetic probe: changing only raw Close row20 changes proxy output row0 from2.62258 to360.92540 under extracted fallback function. This confirms future dependence in its output. Typical Momentum60 warmup can drop all of these initial contaminated proxy rows; absence of the exact historical panel prevents proving that these values reached a saved policy. No quantified PnL impact is asserted.

## 5. Options timestamps

`OPTIONS_FEATURE_T_AVAILABLE_AT_DECISION_T? AMBIGUOUS`.

Raw SPY header contains QUOTE_UNIXTIME, QUOTE_READTIME, QUOTE_DATE and QUOTE_TIME_HOURS. Inspected first row is 2015-01-02 16:00, hours16, Unix1420232400 (21:00 UTC), consistent with a -05 offset for this sample. This is not full-file timezone/DST validation or vendor delivery-time evidence. `scripts/build_options_features.py:46 build_spy_features` reads QUOTE_DATE and option values but discards all clock fields. Features are daily aggregate and have no available_at column. TLT/HYG/LQD/EMB CSVs have Date only; short-interest reference date does not establish publication time.

Builder filters requested dates, aggregates within date, creates trailing20 features; final loader parses Date, sorts, left joins with equity dates and forward-fills. No explicit lag or available_at test. Multi-asset observations at index i include features only through i-1; options hedge also reads i-1. Therefore there is an index lag relative to row-i close execution. It is not evidence that all input components were published by the earlier state cutoff. Final Meta script consumes saved options-expert portfolios, not raw same-day options directly; it inherits their provenance.

Separate quality defect: per-chunk daily IV means are combined by sum when concatenating chunks. A date crossing a chunk boundary can therefore have an incorrect mean/skew; SPY price-cache means of chunk means are also unweighted. Not a future-row leak, but must be corrected only in a versioned future builder and tested for chunk-size invariance. Historical CSV remains immutable.

Conservative v1 rule: daily/EOD options dated d cannot enter a decision before an explicit available_at. Where a daily-market publication lag is assumed, assign available_at no earlier than the close of the next trading session d+1, label this an assumption and execute no earlier than the subsequent close. If longer delay or revision risk cannot be bounded (notably short-interest and its BondStress descendants), exclude the feature from primary causal runs until point-in-time release evidence exists; do not claim a one-session lag proves it safe.

## 6. Macro/VIX timestamps

Real VIX and US10Y/US2Y/DXY come from daily Yahoo Close fields with date alignment, not publication metadata. No source timezone reconciliation, release-time guard or vintage tracking is implemented. Market daily close values are usable only after their own close/publication; never presume equity same-day pre-close availability. Forward-fill across a holiday can be causal but stale. Current source uses ^TNX/^UST2Y/DX-Y.NYB; selected options config include_macro=False, so macro helper leakage cannot be attributed to selected Meta from that config alone.

V1 uses a source availability registry. Date-only market series receive the conservative extra-session availability rule above, with explicit assumption and sensitivity. Revised/statistical/short-interest series without defensible release histories are excluded, not rescued by an arbitrary lag. Realized volatility from verified past tradable prices is an available transparent alternative, separately labeled from VIX. See timestamp policy.

## 7. Environment state/action indexing

Current MultiAssetTradingEnv (`envs/trading_env.py:373-590`) and archived multi-asset (`archived envs/trading_env.py:296-390`) share the basic order. Let i=current_step and W=window_size (selected30), C_i=current row close.

| Stage | Actual implementation |
|---|---|
| STATE_i | _get_obs uses feature rows[i-W:i], ending i-1; current stored cash/weights repeated W times |
| ACTION_i | agent.act(state) before env.step; no row-i price passed to neural policy by evaluation logger |
| Gross return | step first applies stored old weights to C_i/C_(i-1)-1 |
| REBALANCE_i | _target_weights then _smooth_target_weights; targets replace old weights at row-i close convention |
| Cost_i | fee times L1(target-old stored weights), charged after old-weight gross return |
| New target exposure | Begins earning price movement on the next step C_i -> C_(i+1), not the already completed movement |
| Reward_i | Exact equity-ratio/log return for old-position movement plus new action cost and risk penalties |
| NEXT STATE | i increments to i+1; window[i+1-W:i+1] ends i; stored weights now target_i |
| Termination | Stops when incremented index>=len(df)-1; normal last rewarded price row is len(df)-2 |

Thus immediate reward contains market exposure chosen previously, while current action first affects cost and next-period exposure. This is delayed action credit, not proof of future-return lookahead. Timing must be explicit in any upgraded differentiable gate rollout; do not train by multiplying action_i by the return just observed before it executes.

Concrete saved example: AC log row0 dated2021-07-28 has C=(438.8299865722656,60,149.64999389648438). Its state ends at the preceding cleaned row (calendar2021-07-27 if consecutive daily sessions; that preceding panel row is not saved). Initial weights zero => gross0; target approximately(0,.06,.06), turnover.1199999973, cost.0001199999973, equity9998.800000026822. Row1 dated2021-07-29 uses the July28 state data and old(.06,.06) exposures for SH59.720001220703125/TLT148.82000732421875 versus July28 prices; then doubles targets to approximately(0,.12,.12), charges the new turnover and logs equity9991.473915873397. July29 target cannot be credited with July28->29 movement. Exact July28 state contents cannot be recovered from trade logs alone.

Exceptions: current _apply_regime_hedge reads Macro_Risk_Off_Raw at i, beyond neural state cutoff i-1. Under a decision at i-1 this is confirmed cutoff violation when enabled; under a close-i controller it requires availability proof and cannot assume same-close execution. Price-regime and options helpers read i-1. Offline _select_regime_expert compares current close i to prior SMA: same-close rule has the same execution ambiguity. Neither path is the selected static base by default.

Legacy single-asset TradingEnv._get_obs reads Close[i] to mark account exposure despite technical window ending i-1; regime caps/volatility helpers also inspect i. Changing C_i can change state before action when holdings are nonzero. Relative to the advertised previous-row cutoff this is LOOKAHEAD_CONFIRMED in that dormant path. Its share accounting realizes old-position mark-to-market and new cost at i. Do not reuse this mixed-time state or infer it drove selected multi-asset logs.

## 8. Reward timing

Current heuristic reward multiplies by100 the log net return minus downside, turnover, drawdown and concentration penalties, then clips[-5,5]. Utility-CVaR and rolling Sharpe/Sortino branches append the just-realized return before evaluating trailing penalties. Using realized return in the outcome reward is legitimate; using it as pre-action context is not. Graph/AC/DQN next-state training targets may use subsequent training states as labels, but policy input and validation/test fit boundaries must remain isolated. Archived AC is online TD, not current PPO.

## 9. Transaction-cost accounting

`LEGACY_ACCOUNTING`: environment step logs `V_i/V_(i-1)-1`, with `V_i=V_(i-1)*(1+g_i)*(1-c_i)`. Offline ensemble run_offline_ensemble and run_meta_ensemble log `g_i-c_i` instead, while equity uses the multiplicative formula. Their expert-score panels also reconstruct additive returns. research_summary._metric_row compounds the logged return; report final wealth uses logged equity. Cross-term is -g_i*c_i.

Frozen Meta final logged10732.185384211663 versus reconstructed10732.238062387141 (difference .052678175478); fixed10735.689116689588 versus10735.759624158647 (difference .070507469059). Preserve both. Offline MDD commonly starts from first logged equity instead of initial10000, another metric-boundary distinction. Rounded three-decimal saved weights lose precision and must not become primary full-precision future accounting inputs.

`UPGRADE_V1_CANONICAL_ACCOUNTING`: define one chronological ledger, r_net=V_next/V_previous-1=(1+g)*(1-c)-1, with a documented execution timestamp for the charged transition. All new metric paths use that ledger including initial capital. Under next-close delayed execution, gross is earned by previously executed weights, and fee is charged for the arriving target; the target earns returns only afterward. Do not silently pair a new target with the waiting-period return. Full equations and boundary/cost conventions are in the policy.

Historical cost is an L1 change in stored target weights, not a complete drifting-share execution ledger; no spread/slippage model or costed BuyHold. Retain this approximation for backward-compatible comparisons and label it. An eventual drift/share-accounting redesign is not implied by correcting the net-return cross-term.

## 10. Relation-context causality

| Component | Window / current row / future route | Status | Required reuse condition |
|---|---|---|---|
| DynamicCorrelationGraphEncoder._dynamic_adjacency | All W supplied states, asset feature0; current i excluded when env supplies[i-W:i]; no future time access inside function | SAFE_AFTER_SCALER_FIX | Train-only upstream preprocessing; assert return-column schema; preferably reuse raw-return covariance/correlation mechanics, not softmax adjacency as a signed scalar correlation |
| DynamicHedgeGraphDQNAgent._regime_signals | Same W returns at indices0,18,36; latest VIX/momentum/trend at i-1; corr[0,2] assumes SPY/TLT | SAFE_AFTER_SCALER_FIX | Fix fit boundary, source availability and name-to-index/asset-order assertions; stress thresholds apply to standardized values, not raw interchangeable values |
| diagnostics_for_state | Wraps _regime_state -> _regime_signals; no new temporal access | SAFE_AFTER_SCALER_FIX | Same prerequisites; log human-readable diagnostic, not a hard portfolio override |
| MultiAssetTradingEnv._apply_portfolio_vol_target | Raw close rows[max(0,i-vol_window):i]; default20 closes=>at most19 return observations; i excluded | SAFE_TO_REUSE | Conditional on verified prices and explicit cutoff; retain sufficient-history checks and raw-price provenance; target daily vol units explicit |
| Learned graph/Transformer embedding as primary gate input | Window may be causal but learned upstream model/fit provenance required | NOT_RECOMMENDED | Not primary v1; transparent diagnostics first; future ablation/authorization required |

Pearson correlation is invariant to positive affine per-column scaling in exact arithmetic; this does not make the whole stress/graph path safe: epsilons/clamps and learned features can depend on fitted scale, and stress uses standardized levels. Reuse statuses include these prerequisites and do not certify missing historical input timestamps. No shift is needed inside trailing math if the caller supplies the correct cutoff; shift/alignment belongs at availability-aware input construction.

## 11. Lookback and fold boundaries

Current environments reset separately on model-train/validation/test partitions. The first W rows of each partition supply warmup, no earlier partition context is prepended; first action is at local W. Windows do not read future rows relative to their cutoff. This discards early evaluation opportunities rather than leaking them. Full-panel trailing raw features can still contain earlier-partition history, which is valid; full-panel/validation fitted statistics are not.

V1 may supply prior training/validation raw rows as observation-only context for the next partition. Fit/gradient/scoring masks remain separate. A transition whose reward endpoint exceeds train_end cannot be a training target, even if its state lies within train. Purge pending execution/reward transitions at selection boundaries or explicitly defer them outside the scored/training set; never retrieve future validation/test labels for a training action. Each advancing fold must log actual date boundaries, lookback context and eligibility; no invented2024-2026 sample.

## 12. Historical limitations and containment

L1 confirmed validation-fit contamination; L2 confirmed future-dependent VIX fallback output (saved-run usage/effect unproven); L3 enabled macro helper cutoff breach; L4 dormant single-asset mixed-time observation; L5 date-only availability/revisions unresolved; L6 manual test-period candidate selection; L7 accounting/precision/initial-equity inconsistencies. L3/L4 are not blanket claims about selected Meta. Full-data scaler defaults are unsafe alternatives, not active pipeline evidence of test fitting. No finding licenses rewriting historical numbers.

Historical source/downloads/processed panels/checkpoints not fully recovered. Complete audit here means traced available code paths, explicit unknowns and a conservative future contract, not exact reconstruction of missing calendar boundaries or numerical leakage impact. Historical papers' completed walk-forward/no-lookahead language cannot be certified. Future paper must separate historical evidence from new causal experiments.

## 13. Required upgrade fixes (not implemented)

1. Fold-local train-only preprocessing; persist fit rows/scaler/schema; guard unsafe full-data defaults.
2. Available_at-aware source alignment; no backward fill; missing/stale/revised-series policy; exclude unsupported short-interest descendants.
3. Uniform state cutoff for policy, account, regime/option helpers and relation diagnostics; explicit delayed next-close execution and outcome credit.
4. Canonical equity/net-return ledger and identical reporting/accounting across comparison methods; full-precision weights, timestamps and initial-capital row.
5. Unique ordered calendar and fold masks, past-only warmup, reward-endpoint isolation and pending-order handling.
6. Chronological inner expert predictions for trainable gate training; no in-sample full-future-trained experts masquerading as causal context.
7. Versioned options builder aggregation fixes/source provenance; never overwrite frozen features or assume synthetic OHLC are real fills.
8. Lock hyperparameter/feature/lambda selection before test; retain all seed/fold failures and negative runs.

## 14. Leakage test plan

These are implementation acceptance tests, not a claim that an upgraded implementation already passes. Synthetic probes executed this phase only checked the existing scaler, existing bfill and historical score exclusion without file writes.

| Test | Concrete fixture / assertion |
|---|---|
| A scaler fit boundary | Spy fit calls on timestamped train/val/test with validation/test extreme values; max fit timestamp<=train_end, fit row hash exactly training eligible rows; later perturbations do not change mean/variance |
| B future perturbation | Freeze trained parameters and fit state; alter all rows strictly after cutoff; earlier feature/state/action arrays identical, including account and helper paths. Rebuilding a scaler on the modified future is prohibited |
| C options future perturbation | Alter future event rows and rows with available_at>cutoff even if reference date is earlier; earlier composites/state/action unchanged; late release excluded |
| D no bfill | Initial missing values followed by a large finite value remain missing/masked until available; no earlier executable prices manufactured; include VIX and first synthetic Open negative fixtures |
| E relation causality | Perturb future returns, shuffle asset order with explicit name map, include constant/short windows; earlier relation values identical and finite or explicitly unavailable |
| F environment indexing | Prices100,110,99,108.9; schedule distinct target orders. New target filled at next close cannot earn prior100->110 move. Reward transition uses only subsequent prices relative to state cutoff; stale helpers and future-marked account must fail |
| G fold isolation | Assert disjoint ordered train/val/test fit/gradient/score masks; context-only rows permitted; no target reward endpoint crosses fit boundary; validate overlapping/duplicate dates fail |
| H canonical accounting | With g=.1,c=.01 require r=.089, not .09; product of(1+r) reproduces ledger including entry cost/initial capital within1e-10 relative tolerance; costs charged once |
| I score causality | Change current and future expert return/turnover at idx; historical alpha and current score unchanged; warmup<=4 gives0 |
| J gate training isolation | Every inner held-out expert prediction has expert_fit_end<decision cutoff and reward label after action, within gate-training region; outer validation/test never enter gradient stream |
| K availability / aggregation | Date-only late series, holiday calendar, duplicated dates and source-timezone cases; availability strict; chunk-size invariance for versioned IV/price aggregation |
| L switching and traceability | Bounds and max_alpha_delta hold from initial alpha=.5; reproduce costs from full-precision executed weights; run IDs reject overwrite; saved checkpoint/scaler hashes match |

## 15. Final leakage verdict

`HISTORICAL_LEAKAGE_CONFIRMED_BUT_CONTAINED`.
`GO_FOR_UPGRADE_BRANCH_CREATION` after the five-document audit/spec commit and clean verification. This permits the next controlled phase, not training now. The timestamp policy, required fixes and tests are mandatory before any causal-performance claim; state LEAKAGE_AUDITED means audit completed, not legacy code leakage-free.
