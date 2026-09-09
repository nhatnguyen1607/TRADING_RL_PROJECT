# Repository capability audit

Audit date: 2026-09-09. Starting commit: `42071cf1a37fcf10f3e40c9012946d3bacd7f885`, branch `main`, clean worktree.

`ORIGINAL_RESEARCH_HEAD_SHA=40da5866d145765e2d21c0c2dbfde036a1bc9fff` remains immutable. The audit commit is documentation only. Verdict: `CAPABILITY_AUDIT_PASS_WITH_LIMITATIONS`.

## Scope and evidence standard

Inspected current agents/models/environment, training modules, scripts, configs, all local result inventories, planning notes, report sources, archived_runs/positive_baseline_8a2018b, and the frozen Phase 0 manifests/reconciliation. Frozen original-source snapshots are historical copies, not additional implementations. Searches included ignored local reports/results and archived source; no second walk-forward runner, checkpoint-saving implementation or classical optimizer was found. Absence statements concern this inspected repository, not unavailable external experiments.

EXISTS_AND_VERIFIED means the stated code/artifact exists and was inspected, not that training was rerun or its scientific validity established. EXISTS_BUT_PARTIAL marks missing integration, provenance or part of the requested capability. EXISTS_AS_NEGATIVE_ABLATION preserves negative evidence; where only prose/report survives, it does not certify recovered implementation. NEW_AND_JUSTIFIED identifies a missing justified upgrade; DEFERRED_OR_REJECTED means outside v1 or unsupported scope.

Evidence anchors used below:

- Positive: `results/baseline_positive_reproduction/` DQN/AC logs and reports, backed by `archived_runs/positive_baseline_8a2018b/` source. Reproduction evidence, not original checkpoints.
- Fixed/adaptive: `results/ensemble_ablation/raw_runs/` and `results/ensemble_current/` logs/reports.
- Options: `results/options_current/run_config.txt`, expert logs; `results/options_ensemble_current/`.
- Meta: `results/meta_ensemble_current/` and `results/meta_ensemble_friction_sweep/`.
- Partial comparators: `results/research/`, `results/sac_v3/sac_report.txt`, macro/HedgeGraph ablation README files, `planning.md`.
- Historical accounting/data provenance: `artifacts/baseline_pre_upgrade/BASELINE_MANIFEST.md`, `reconciliation/META_METRIC_RECONCILIATION.md`, `data_manifest/DATA_MANIFEST.md` under that archive.

## 1. DRL experts

| Capability / status | Source and callable | Current integration | Result evidence / historical role |
|---|---|---|---|
| DQN, dueling, Double DQN — EXISTS_AND_VERIFIED | models/dqn_net.py: DQN.forward; agents/dqn_agent.py: DQNAgent.train_step | Pipeline DQN; GRU default. Value plus centered advantage; online next-action argmax, target-network gather; replay, Huber loss, soft target update | Positive reproduced DQN final 10526.35; current research report 10715.79 belongs to a different run |
| Actor-Critic — EXISTS_AND_VERIFIED | models/ac_net.py: ActorCritic; agents/ac_agent.py: ACAgent.train_step | Online TD path selectable; teacher pretraining present | Archived positive AC final 10780.55 is online TD AC; do not relabel as current PPO |
| PPO-style AC — EXISTS_AND_VERIFIED | agents/ac_agent.py: train_trajectory; training/trainers.py: train_ac; training/settings.py: RunConfig.ac_algorithm | Current default ppo; GAE, clipped ratio, minibatch epochs; discrete template policy | research/ac_report.txt final 9013.62; report-only provenance weaker than positive logs |
| Discrete SAC — EXISTS_AND_VERIFIED | agents/sac_agent.py: DiscreteSACAgent.train_step/update_targets | Pipeline optional/default enabled; categorical actor, twin Q and entropy expected-value target | sac_v3 report final 10363.83, Sharpe 0.2646; raw log/config missing |
| Continuous SAC — DEFERRED_OR_REJECTED | No separate continuous SAC implementation located | None | Generic SAC wording must identify discrete implementation |
| Distributional / quantile CVaR DQN — EXISTS_AS_NEGATIVE_ABLATION | planning.md historical Fixed CVaR QR-DQN and regime QR-DQN entries; no recovered active quantile implementation | Not current | Reported finals 9650.92 and 8789.10; documentation-only historical evidence, not executable verification |
| CVaR / utility risk treatment — EXISTS_BUT_PARTIAL | envs/trading_env.py: _tail_risk_penalty, _utility_reward; agents/ac_agent.py: _critic_target | Optional trailing empirical CVaR and exponential utility; optional epstein_zin-named target, default td | Code exists; no isolated verified result for every variant; not distributional RL or a CVaR guarantee |
| Offline CQL — EXISTS_BUT_PARTIAL | agents/cql_agent.py: CQLAgent.fit_offline/train_step | Not wired into current run_experiment | Conservative logsumexp penalty + TD; no saved result found; do not invent as a new implementation |

Archived positive main.py uses its own training loop (100 episodes, seed 42, teacher warm start) and archived agents/environment. Current PPO/graph/utility options must not be retroactively assigned to its positive AC result.

## 2. Ensemble and meta logic

| Capability | Status | Actual evidence / integration |
|---|---|---|
| Fixed AC/DQN, 50/50 and arbitrary static weights | EXISTS_AND_VERIFIED | training/ensemble.py: _strategy_weights/run_offline_ensemble; static sweep saved for AC weights .25/.40/.50/.60/.75; selected fixed .50 |
| Historical adaptive AC/DQN | EXISTS_AS_NEGATIVE_ABLATION | Same module: _rolling_expert_score/_adaptive_ac_weight; saved adaptive_blend log/report; bounded causal historical-performance rule already exists |
| Sharpe/drawdown/turnover scoring | EXISTS_AND_VERIFIED | _rolling_expert_score uses all three; expert returns already deduct proportional costs |
| Options-conditioned expert branch | EXISTS_AND_VERIFIED | utils/data_loader.py options features; training/settings.py options mode; options_current config and DQN/AC logs |
| Options-only ensemble | EXISTS_AS_NEGATIVE_ABLATION | options_ensemble_current combines options-conditioned experts; final 10201.52, weaker than fixed. “Options-only” does not mean OHLCV-free input |
| Bounded Meta+Options overlay | EXISTS_AND_VERIFIED | scripts/run_meta_ensemble.py: _adaptive_options_weight/run_meta_ensemble; selected options bounds [0,.15], trailing score; numeric Options_Weight logged; final 10732.19 |
| Rule-based controller | EXISTS_AND_VERIFIED | Existing adaptive alpha/beta rules; ensemble _select_regime_expert and environment regime hedge rules also exist |
| Direct alpha/beta smoothing | EXISTS_BUT_PARTIAL | Optional per-asset final-weight delta control exists, selected Meta .05; no separate scalar alpha/beta change bound or scalar switching penalty found |
| Trainable expert MetaGate | EXISTS_BUT_PARTIAL | Bounded causal rule and cost inputs already exist, but no trainable AC/DQN meta-network/objective found. Encoder graph_gate is feature fusion, not expert allocation |

# Historical Adaptive Ensemble vs Proposed MetaGate

Source: `training/ensemble.py`, `_rolling_expert_score`, `_adaptive_ac_weight`, `_strategy_weights`, `run_offline_ensemble`.

For expert e at index t, use preceding rows `[max(0,t-window):t]` (score zero for <=4 observations):

`s_e = sqrt(252)*mean(r_e)/(std(r_e)+1e-8) - 1.50*abs(MDD_e) - 0.35*mean(turnover_e)`.

`alpha_t = clip(softmax([s_AC,s_DQN]/temperature)[AC], .25, .75)`; selected window 20, temperature 1. Expert r already subtracts fee times turnover. Causality here is index-local; timestamps of upstream expert logs still need Phase 2 verification.

Implementation detail: the Sharpe component is zero if standard deviation is zero, and temperature is floored at 1e-6. These safeguards are existing behavior to preserve in a comparator.

| Dimension | Historical adaptive blend | Proposed v1 |
|---|---|---|
| Trainable? | No; deterministic score-softmax | Not required to be neural; a small train/validation-selected controller; trainability alone is not novelty |
| Causal? | Scores exclude row t | Explicit timestamp contract for all expert/market/relation inputs, audited before use |
| Inputs | Expert net returns, drawdown, turnover | Reuse these; optionally market stress and causal relation diagnostics |
| Alpha bounds | [.25,.75] selected | Reuse configurable bounds; no novelty claim for bounding |
| Switching control | No direct alpha-change state/control; optional per-asset delta, absent in selected adaptive report | Explicit previous-alpha state, scalar change control/penalty, ablation versus old method |
| Cost-aware objective | Net expert returns + expert turnover score; realized portfolio cost charged | Add realized blended-portfolio switching-cost-aware selection/objective, beyond expert standalone turnover |
| Relation context | None in adaptive blend | Reuse rolling relation building blocks as gate context; no hard template override |
| Interpretability | Simple formula; expert label rounds alpha to percent | Preserve simple formula and log full-precision alpha, score components, proposed/executed weights and switches |
| Historical result | Final 10466.744435576413; Sharpe .44978273198; MDD -6.51854%; avg turnover .10290177 | No result yet; aggregate folds/seeds required |
| New contribution delta | Already bounded, causal and partly cost-aware | Stateful switching control plus explicit blended-cost objective and optional relation conditioning; must be tested incrementally |

Fixed comparator final 10735.689116689588, Sharpe .695260996261, turnover .084475. Historical adaptive turnover is higher and final wealth lower. Rounded alpha hits low/high boundary labels on about 37.78%/35.28% of rows. Friction-sweep finals decline to 10307.61 at .0015 and 10149.81 at .002. Planning notes suggest instability/friction; these observations do not establish a causal decomposition or prove lag/overfitting. Preserve the negative result.

`ADAPTIVE_META_DUPLICATION_VERDICT=PARTIAL_REUSE_REQUIRED`. Merely renaming the old score-softmax as “bounded cost-aware MetaGate” would duplicate it. The proposed contract above is narrower and functionally different, but no benefit is claimed before experiments. GO here authorizes the next audit only.

## 3. Portfolio and cash semantics

| Capability | Status | Evidence / constraints |
|---|---|---|
| Discrete templates / continuous handling | EXISTS_AND_VERIFIED | MultiAssetTradingEnv._build_portfolios/_target_weights: discrete template index or Box logits over templates, softmax mixture. Current pipeline calls discrete environments |
| Allocation constraints / normalization | EXISTS_AND_VERIFIED | Nonnegative asset weights, total cap; default DQN .70, AC .60; clip/rescale. Continuous template probabilities normalize; no unconstrained asset simplex policy |
| Daily movement / smoothing / turnover | EXISTS_AND_VERIFIED | _smooth_target_weights clips each asset delta (DQN .08, AC .06 defaults); step computes L1 turnover. Not an independent total-turnover budget |
| Concentration / drawdown | EXISTS_AND_VERIFIED | step and reward branches penalize concentration and drawdown; configurable coefficients |
| Account cash | EXISTS_AND_VERIFIED | reset cash_weight=1; step residual 1-sum(asset weights); _get_obs appends cash and holdings |
| Explicit allocatable cash | EXISTS_BUT_PARTIAL | Action template 0 is all cash; custom templates must begin with zero assets; continuous template mixture has cash logit/bias. No independent n_assets+1 cash coordinate |
| Leverage / short exposure | DEFERRED_OR_REJECTED | Active multi-asset environment nonnegative capped weights; SH inverse ETF supplies inverse exposure, not direct shorting/borrowing. Legacy TradingEnv has signed scalar exposures/borrowing penalty but is not active multi-asset semantics |

`DOES_EXPLICIT_ALLOCATABLE_CASH_ALREADY_EXIST? PARTIAL` as an action representation: **yes**, explicit all-cash action and cash-mixture selection; **no**, standalone continuous cash-weight coordinate. Evidence: envs/trading_env.py, MultiAssetTradingEnv._build_portfolios (346), _target_weights (392), reset (373), step (533). Selecting cash is subject to weight smoothing, so liquidation is not necessarily immediate. Do not add duplicate cash capability; defer a new coordinate unless a later explicit need justifies changed action semantics.

## 4. Reward and risk

All following code is in envs/trading_env.py; configuration alone does not prove a variant was used in the positive historical result.

| Capability | Status | Callable / role |
|---|---|---|
| Log return + downside, turnover, drawdown, concentration penalties | EXISTS_AND_VERIFIED | MultiAssetTradingEnv.step heuristic branch; clipped reward; portfolio_return is exact equity ratio in this environment |
| Nominal-return / exponential utility | EXISTS_AND_VERIFIED | _utility_reward uses exponential transform of clipped return; nominal return term also in _rolling_sharpe_sortino_reward |
| Empirical CVaR | EXISTS_BUT_PARTIAL | _tail_risk_penalty trailing realized loss quantile/tail mean, warmup; optional utility branch, no distributional critic |
| Sharpe/Sortino reward | EXISTS_BUT_PARTIAL | _rolling_sharpe_sortino_reward rolling 60 observations, warmup, clipping and risk penalties; config reward_mode branch, not a separately verified saved run |
| Volatility treatment | EXISTS_BUT_PARTIAL | _apply_portfolio_vol_target covariance-based scaling; default None. Control differs from explicit active volatility reward penalty; legacy TradingEnv includes risk logic |
| Negative risk variants | EXISTS_AS_NEGATIVE_ABLATION | planning.md CVaR QR-DQN / defensive volatility-target variants; report-level attribution only where raw logs missing |

## 5. Cost and execution friction

| Capability | Status | Evidence / distinction |
|---|---|---|
| Proportional cost / commission-like rate | EXISTS_AND_VERIFIED | MultiAssetTradingEnv.step, training/ensemble.py, scripts/run_meta_ensemble.py: cost=fee*L1 turnover, selected fee .001. No separate fixed/per-order commission schedule |
| Spread / slippage | NEW_AND_JUSTIFIED | No explicit bid-ask or adverse-fill execution model located; add configurable scenario layer later |
| Liquidity / volume cost / market impact | DEFERRED_OR_REJECTED | Volume features exist, but no volume-dependent execution charge or liquidity/impact model. No claim of calibrated market realism |
| Turnover cap | EXISTS_BUT_PARTIAL | Per-asset max delta exists, not independent aggregate turnover budget; reward penalties and trade-count threshold are not caps |
| Proportional friction sweeps | EXISTS_AND_VERIFIED | scripts and results/*friction_sweep: offline replay/recombination at .001/.0015/.002; no expert retraining, no spread simulation |

Offline ensembles compound equity as `(1+gross)*(1-cost)` but log return as `gross-cost`. MultiAssetTradingEnv.step logs the actual equity ratio instead. Friction changes can change adaptive scores/weights; do not describe every sweep as a fixed-position repricing. Cash earns no explicit interest in this accounting.

## 6. Features and actual use

| Group | Status | Source / consumption |
|---|---|---|
| Raw prices and stationary-derived features | EXISTS_AND_VERIFIED | utils/data_loader.py technical construction: prices retained for execution; per-asset return/momentum, moving-average distance/trend, rolling volatility, relative OHLC and volume ratios feed selected feature columns |
| RSI / MACD | EXISTS_AND_VERIFIED | Same loader; RSI and raw MACD included. “Every input is stationary” is too strong |
| VIX | EXISTS_AND_VERIFIED | Yahoo VIX or realized-volatility fallback; level/proxy features fed; exact historical download not recovered |
| Yield curve / dollar / macro regime | EXISTS_AS_NEGATIVE_ABLATION | load_macro_features: US10Y/US2Y, spread/inversion, DXY transformations and risk; include_macro optional, false selected baseline; macro_regime_ablation negative summary |
| Credit options HYG/LQD | EXISTS_AND_VERIFIED | Options builder aggregates credit stress from HYG/LQD put-call; compact CreditStress_PutCall_Z20 used when options mode enabled |
| EMB | EXISTS_BUT_PARTIAL | Broader options inputs/features present; not evidence of separate compact selected EMB agent input |
| Put-call, ATM put-call, IV skew | EXISTS_AND_VERIFIED | Options builder + loader: SPY_PutCallRatio_Z20, SPY_ATM_PutCallRatio_Z20, SPY_IVSkew_Z20 in compact mode |
| Bond stress / options risk | EXISTS_AND_VERIFIED | Compact TLT_PutCallRatio_Z20, BondStress_Z20 (TLT short-interest/put-call construction), RiskOffScore, RiskOff_High; RiskOff_Raw helper used by overlay |
| Dynamic relations | EXISTS_BUT_PARTIAL | Optional graph encoder/hedge agent covariance/correlation; not an input of selected final offline AC/DQN alpha gate |

Options compact mode has eight selected features; wider datasets do not imply all columns feed agents. Selected options run explicitly uses SPY/SH/TLT; mode defaults alone are not its configuration. Raw dataset dates extending beyond 2023 do not extend the saved test period. Report phrases about credit “network” do not establish modeled edges among HYG/LQD/EMB.

## 7. Dynamic financial network and reuse

| Capability | Status | Evidence / historical integration |
|---|---|---|
| Dynamic correlation graph, adjacency and learned encoder | EXISTS_AND_VERIFIED | models/research_layers.py: DynamicCorrelationGraphEncoder; within-window covariance/correlation, softmax adjacency, learned projections, adjacency message aggregation, learned sigmoid feature gate, temporal Transformer |
| HedgeGraph portfolio control | EXISTS_AS_NEGATIVE_ABLATION | agents/hedge_graph_dqn_agent.py: DynamicHedgeGraphDQNAgent; template/Q-score risk preferences; optional finite soft shield. Best report 9614.15; hard/soft shield reports 9379.79/9163.25. Missing raw logs; historical hard-mask exact source not fully recovered |
| Rolling correlation/covariance | EXISTS_AND_VERIFIED | Functions below, reusable after timestamp/feature interpretation checks |
| Hedge reliability proxy | EXISTS_BUT_PARTIAL | Positive SPY/TLT correlation penalizes presumed bond hedge; stress/regime diagnostics. Not a calibrated reliability estimator |
| Rolling beta / downside correlation | NEW_AND_JUSTIFIED | No reusable explicit estimator found; add only if specified gate ablation needs it |
| Learned graph for selected final Meta | DEFERRED_OR_REJECTED | Current graph branch is optional/negative; selected Meta uses saved GRU-expert portfolios, not graph messages. No new full GNN policy in v1 |

`WHICH_DYNAMIC_RELATION_FUNCTIONS_CAN_BE_REUSED?`

| File / callable | Inputs | Outputs | Causality status | Historical use / reuse boundary |
|---|---|---|---|---|
| models/research_layers.py: DynamicCorrelationGraphEncoder._dynamic_adjacency | B,T,assets,features; feature 0 interpreted as return | Row-softmax correlation adjacency | Window-local; verify normalized return identity and upstream observation cutoff | Graph encoder; reuse calculation before proposing another correlation module |
| models/research_layers.py: DynamicCorrelationGraphEncoder.forward | Historical observation sequence + account/context features | Learned graph/temporal representation; last_graph diagnostic | No future data beyond supplied window; no independent timestamp guard | Optional DQN/AC graph encoders; not required for simple v1 features |
| agents/hedge_graph_dqn_agent.py: _regime_signals | Batched history, configured feature indices | Stress, SPY/TLT correlation, momentum, trend | Uses supplied window; verify indices, normalization, hardcoded asset ordering | HedgeGraph control; expose diagnostics rather than reproduce hard override |
| agents/hedge_graph_dqn_agent.py: _regime_state / diagnostics_for_state | State and thresholds | Regime code/label, correlation/stress | Inherits state timing assumptions | Existing rule diagnostics; do not call them learned reliability |
| envs/trading_env.py: MultiAssetTradingEnv._apply_portfolio_vol_target | Target asset weights and past price slice | Covariance-based volatility-scaled weights | Slice excludes current_step; minimum history checks; execution contract still unaudited | Disabled-by-default control; reuse covariance mechanics for VolTarget |

Graph adjacency is statistical, while representation/message transformations and feature gate are learned. This is explicit graph modeling in an optional branch, not proof that the winning portfolio uses a financial-network model. Planned delta: causal relation diagnostics -> bounded expert gate, replacing neither experts nor templates by a new hard graph override.

## 8. Evaluation

| Capability | Status | Evidence |
|---|---|---|
| Single chronological train/validation/test | EXISTS_AND_VERIFIED | training/pipeline.py: build_datasets: first80% pre-test, then85% of that model-train; remainder validation; final20% test |
| Validation and model selection | EXISTS_AND_VERIFIED | build_ac_validation_envs subdivides one validation interval; trainers select validation performance; not independent folds |
| Walk-forward / rolling or expanding test folds | NEW_AND_JUSTIFIED | No advancing train/validation/test runner found. IS_TRUE_WALK_FORWARD_IMPLEMENTED? NO |
| Randomized dataset split | DEFERRED_OR_REJECTED | No current randomized temporal split; PPO minibatch shuffling is not dataset splitting |
| Seed control | EXISTS_AND_VERIFIED | training/data.py: set_seed seeds Python/NumPy/PyTorch; RunConfig.seed defaults42 |
| Multi-seed runner / aggregate seed statistics | NEW_AND_JUSTIFIED | No seed-grid runner or aggregate result registry located |
| Bootstrap / confidence intervals | EXISTS_AND_VERIFIED | training/research_summary.py: moving-block bootstrap, 1000 replicates, block20, seed42, percentile95% intervals; summary CSV/MD |
| Paired bootstrap / permutation significance | NEW_AND_JUSTIFIED | Existing bootstrap is per-policy; no paired-difference or significance test located |
| Best-seed selection | DEFERRED_OR_REJECTED | No best-seed runner found; absence is not evidence that historical manual selection was unbiased |
| Hyperparameter search | EXISTS_BUT_PARTIAL | Archived main select_trend_rule searches teacher parameters; current validation epoch selection and manual ablations exist. No fold-aware search/selection registry; planning shows test-directed exploration risk |

Friction sweeps, three validation subwindows, and moving-block bootstrap are not walk-forward. No experiments or bootstrap were rerun for this audit.

## 9. Classical financial baselines

| Baseline | Status | Code / results / costs / covariance |
|---|---|---|
| SPY Buy-and-Hold | EXISTS_AND_VERIFIED | training/evaluation.py: buy_and_hold_curve; fixed shares from lookback start, no transaction-cost deduction; reports final8714.76; no covariance |
| Equal Weight / 1/N | NEW_AND_JUSTIFIED | No standalone rebalanced strategy/evaluation found; equal expert weighting is not equal asset weighting |
| Risk Parity | NEW_AND_JUSTIFIED | No standalone risk-budget solver or cost-consistent evaluation found |
| Minimum Variance | NEW_AND_JUSTIFIED | Covariance building blocks exist, no constrained optimizer/backtest found |
| Mean-Variance | DEFERRED_OR_REJECTED | No implementation found; not required v1 table baseline, defer expected-return estimation scope |
| Volatility Targeting | EXISTS_BUT_PARTIAL | Environment _apply_portfolio_vol_target uses past sample covariance; optional control, no independent comparable baseline log. Reuse; add cost-consistent standalone evaluation later |
| 60/40-like / fixed hedge | EXISTS_BUT_PARTIAL | _build_portfolios and settings hedge templates contain fixed asset mixtures, plus rule hedges; not standalone continuously held 60/40 benchmark. Costs charged only when routed through environment; templates are not covariance optimizers |

Future baselines need the same dates, decision/execution convention, cash and friction accounting; their existence cannot be inferred from action templates alone.

## 10. Reproducibility infrastructure

| Capability | Status | Evidence / gap |
|---|---|---|
| Config serialization / metadata | EXISTS_AND_VERIFIED | RunConfig, training/evaluation.py write_run_metadata; options_current/run_config.txt |
| CSV and report outputs | EXISTS_AND_VERIFIED | Trade logs, metric CSV/MD and reports throughout results |
| JSON evidence | EXISTS_BUT_PARTIAL | Phase0 manifest/replay JSON exist; not universal per-experiment result JSON |
| Git SHA and dataset hashes | EXISTS_BUT_PARTIAL | Frozen governance/manifests attach original identity and recoverable hashes; training runs lack uniform automatic SHA/data-hash binding |
| Run IDs / unique directories / overwrite protection | EXISTS_BUT_PARTIAL | Configurable results_dir, named sweep directories; exist_ok=True and latest_run.txt overwrite; no immutable unique run-id enforcement |
| Checkpoints | EXISTS_BUT_PARTIAL | Historical checkpoint NOT_AVAILABLE; no standard torch.save checkpoint lifecycle located; in-memory best model is not persisted checkpoint evidence |
| Registry | NEW_AND_JUSTIFIED | Summary RUN_SPECS is a hardcoded input list, not a fold/seed/config registry; omits saved Meta/options entries |
| Determinism | EXISTS_BUT_PARTIAL | Seeds exist; no full deterministic-algorithm/backend flags or historical environment lock. Current environment snapshot is not historical lock |

## 11. Existing no-lookahead mechanisms and next audit flags

| Mechanism | Status | Location / unresolved check |
|---|---|---|
| Scaler fitting | EXISTS_BUT_PARTIAL | training/data.py train_test_scale fits first80% before model-train/validation split; protects final test from scaler fit but includes validation. Scaler persistence absent |
| Past observations / rolling features | EXISTS_BUT_PARTIAL | Environment _get_obs excludes current_step; technical rolling transforms; graph uses supplied history. Price-account marking and legacy path need timestamp interpretation |
| Shifted trend helper | EXISTS_AND_VERIFIED | ensemble _prepare_panel shifts rolling SMA/momentum by1; this does not certify other current-close regime decisions |
| Expert score cutoff | EXISTS_AND_VERIFIED | Historical adaptive and options scores exclude t; raw expert target timing remains to audit |
| Options dates | EXISTS_BUT_PARTIAL | QUOTE_DATE aggregates, date join/ffill; no publication/availability-time lag contract or future-data assertion. Inspect chunk aggregation and end-of-day availability |
| Execution / accounting | EXISTS_BUT_PARTIAL | Multi-asset step applies old weights to previous-current price return, then rebalance cost; macro hedge reads current_step while options helper reads prior row; verify decision clock |
| Data fallback | EXISTS_BUT_PARTIAL | Yahoo/local/synthetic fallback; VIX proxy bfill can seed earlier observations from future valid values; no full source selection recovery |
| Fold boundaries / automated guards | NEW_AND_JUSTIFIED | No true folds, fit-state persistence or systematic no-future assertions; Phase2 must define them before implementation |

This section maps protections and suspected issues only. State is REPO_AUDITED, not LEAKAGE_AUDITED. No leakage fix, dataset regeneration or manuscript edit is authorized here.

# Upgrade V1 Delta

| Planned upgrade | Existing building blocks | Missing capability | Status | Reuse plan |
|---|---|---|---|---|
| Walk-forward evaluation | Single chronological split, validation | Advancing train/validation/test folds and fold-local preprocessing | NEW_AND_JUSTIFIED | Extend dataset/evaluation orchestration after timing audit |
| Multi-seed robustness | set_seed, config seed | Seed runner and aggregate fold/seed reporting | NEW_AND_JUSTIFIED | Reuse seed helper and metric functions |
| Equal Weight / 1/N | Portfolio accounting | Standalone cost-consistent asset baseline | NEW_AND_JUSTIFIED | Reuse execution conventions, not expert 50/50 |
| Risk Parity | Past covariance mechanics | Risk-budget allocation and causal evaluation | NEW_AND_JUSTIFIED | Reuse relation statistics after audit |
| Minimum Variance | Past covariance mechanics | Constrained optimizer and causal evaluation | NEW_AND_JUSTIFIED | Reuse accounting and covariance |
| Volatility Targeting | _apply_portfolio_vol_target | Standalone baseline under shared protocol | EXISTS_BUT_PARTIAL | Extend existing control, do not duplicate estimator |
| Statistical paired comparison | Moving-block bootstrap | Aligned paired differences across folds/seeds | NEW_AND_JUSTIFIED | Reuse blocks with shared resampling indices |
| Bounded Adaptive MetaGate | Bounded causal score-softmax, expert costs | Explicit stateful switching/blended-cost contract, tested incremental context | EXISTS_BUT_PARTIAL | Reuse historical score/gate as comparator; do not rename as novelty |
| Switching penalty/control | Expert turnover term, asset delta | Alpha-change state/control and realized blend switching objective | EXISTS_BUT_PARTIAL | Extend scalar gate; separately log alpha and portfolio turnover |
| Dynamic relation context | Graph covariance/correlation, stress diagnostics | Audited diagnostic input to expert gate | EXISTS_BUT_PARTIAL | Reuse named functions; avoid hard hedge override |
| Explicit cash allocation | Cash template, mixture and account residual | Independent cash coordinate absent but no functional need established | EXISTS_BUT_PARTIAL | Preserve cash action; no duplicate addition |
| Enhanced friction scenarios | Proportional fees and sweeps | Spread/slippage scenario layer | NEW_AND_JUSTIFIED | Extend costs without changing historical accounting |
| Feature-group ablation | Macro/options/encoder flags, historical ablations | Controlled fold/seed matched feature-group study | EXISTS_BUT_PARTIAL | Reuse flags and freeze selections before final test |
| Experiment registry / run metadata | Config, CSV, archive SHA/hashes | Automatic run identity, immutable outputs, fold/seed/data binding | EXISTS_BUT_PARTIAL | Extend metadata and summary inputs |
