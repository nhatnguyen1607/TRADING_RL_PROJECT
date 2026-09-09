# Paper and implementation alignment

Audit: 2026-09-09, starting HEAD `42071cf1a37fcf10f3e40c9012946d3bacd7f885`.
Immutable paper source identity: `ORIGINAL_RESEARCH_HEAD_SHA=40da5866d145765e2d21c0c2dbfde036a1bc9fff`.
Verdict: `CAPABILITY_AUDIT_PASS_WITH_LIMITATIONS`. This document records discrepancies; it does not change the manuscript, results, archive or implementation.

## Evidence and classification

Inspected manuscript/report sources include `reports/CITA2026_DeFi_RL_Paper_Draft.md`, the local CITA DOCX and report-generation sources. Frozen Phase0 reconciliation records the DOCX/Markdown numeric differences. Code inventory and exact reusable functions are in `docs/research/REPO_CAPABILITY_MAP.md`. Reports and planning statements establish what was claimed, not that missing code or experiments existed.

Claim statuses: SUPPORTED, PARTIALLY_SUPPORTED, NOT_SUPPORTED_BY_CURRENT_EVIDENCE, AMBIGUOUS. Network-specific classifications are given separately as requested. Scientific generalization is not inferred from one saved holdout result.

## Experimental protocol

| Claim / wording | Classification | Actual evidence and necessary qualification |
|---|---|---|
| Chronological split | SUPPORTED | training/pipeline.py build_datasets: first80% development, last20% test, then85/15 within development; archived positive main.py also uses a single chronological protocol |
| Train-only scaling | PARTIALLY_SUPPORTED | training/data.py train_test_scale fits pre-test80%, then pipeline separates model training/validation. Test excluded from fit, validation included; strict model-train-only fit claim is unsupported |
| Validation | SUPPORTED | Current trainers select using validation; AC validation uses subdivisions of one interval. Exact historic data-selection provenance remains incomplete |
| Final-test isolation | PARTIALLY_SUPPORTED | Code has a held-out segment; manual ablation/selection history and missing original panels prevent certification that final test never informed choices |
| No-lookahead walk-forward protocol (Markdown abstract) | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | No advancing chronological train/validation/test fold runner found. Validation slices and cost sweeps do not meet the definition |
| No-lookahead throughout pipeline | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | Some prior-window/shift protections exist; scaler validation inclusion, option availability timestamps, current-row regime values and fallback filling still require Phase2 audit |
| 2021-2022 test period | SUPPORTED | Selected Meta/fixed logs cover 2021-07-28 through 2022-12-29, not the whole two calendar years |
| Number of evaluated observations | SUPPORTED | Selected Meta has 360 saved rows with a nonzero first return; retain first row and 10000 starting capital in metric interpretation |
| Training date range / dataset recovery | PARTIALLY_SUPPORTED | Config requests 2015-01-01 to 2023-01-01; exact cleaned training panel, original Yahoo/VIX downloads and precise historic split dates are not fully recovered. Requested interval is not proof of every available observation |
| All agent inputs stationary | PARTIALLY_SUPPORTED | OHLCV transformations exist; raw MACD and VIX levels also present. No empirical stationarity validation found |
| DeFi empirical evaluation | AMBIGUOUS | Manuscript identifies DeFi as intended application; actual tested assets SPY/SH/TLT are market ETFs. No on-chain execution/gas validation is evidenced |

## Algorithms and result attribution

| Claim | Classification | Evidence / limitation |
|---|---|---|
| DQN expert | SUPPORTED | models/dqn_net.py and agents/dqn_agent.py implement dueling Double DQN; saved positive reproduction logs |
| Actor-Critic expert | SUPPORTED | Archived positive ACAgent online TD path and reproduced AC logs; current source also has PPO path |
| Positive AC result is PPO | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | Positive AC reproduction belongs to archived online TD implementation, not current default PPO; current research AC report is a different weaker run |
| Discrete SAC comparator | PARTIALLY_SUPPORTED | Current twin-Q categorical SAC code verified; saved report final10363.83/Sharpe .2646, raw comparator log unavailable |
| Fixed 50/50 ensemble | SUPPORTED | training/ensemble.py static blend, selected raw log and offline replay; weighted-static variants also saved |
| Adaptive AC/DQN | SUPPORTED | Bounded trailing Sharpe/drawdown/turnover softmax exists and is a negative ablation; not a new upgrade concept |
| Meta+Options adaptive overlay | SUPPORTED | scripts/run_meta_ensemble.py score-based baseline/options mixing with selected cap .15, per-asset smoothing .05, raw logs and Phase0 replay |
| Trainable neural meta-controller | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | Final Meta is deterministic trailing-score rule; no learned expert-allocation gate or gate-training objective found |
| Macro branch | PARTIALLY_SUPPORTED | Feature/environment hooks and negative summary exist; raw macro comparator log missing. README Sharpe -.1446 vs summary -.1448 unresolved |
| Dynamic HedgeGraph | PARTIALLY_SUPPORTED | Explicit graph encoder and hedge-agent source exist; negative reports preserved. Exact historical report-to-config/checkpoint linkage incomplete |
| CVaR / distributional negative variants | PARTIALLY_SUPPORTED | Current empirical tail-risk reward exists; QR-DQN negative trials described in planning, but their distributional implementation not recovered |
| Meta improves risk-adjusted performance over listed standalone baselines | PARTIALLY_SUPPORTED | Saved table supports descriptive single-period ordering; several comparator logs missing, no paired significance or fold/seed robustness proof |
| Meta is best by terminal wealth | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | Fixed final10735.69 and positive AC10780.55 exceed Meta10732.19. Claimed improvement must identify risk-adjusted metric, not all metrics |

“Options-only ensemble” means combining options-conditioned DQN/AC policies; they retain market features. It must not imply that the branch uses only options data. Current optional modules must not be assigned retrospectively to archived positive results.

## Frozen metric reconciliation

Classification: `DIFFERENT_RECOMPUTATION_PATH`.

| Strategy / artifact | Final wealth |
|---|---:|
| Meta logged equity | 10732.185384211663 |
| Meta return-reconstructed equity | 10732.238062387141 |
| Meta report | 10732.19 |
| Research summary | 10732.238062 |
| Manuscript artifacts | 10732.19 and/or 10732.24 |
| Fixed50/50 logged equity | 10735.689116689588 |
| Fixed50/50 return reconstruction | 10735.759624158647 |

Evidence: frozen `artifacts/baseline_pre_upgrade/reconciliation/META_METRIC_RECONCILIATION.md` and `FIXED_50_50_METRIC_RECONCILIATION.md`; selected raw logs and reports; research_summary._metric_row. Markdown uses10732.24; frozen DOCX cross-check records both10732.24 and10732.19.

Offline ensemble equity compounds `V_t = V_(t-1)*(1+g_t)*(1-c_t)`. Logged `Portfolio_Return=g_t-c_t`; the research summary compounds that return column and therefore omits `-g_t*c_t`. The difference is systematic accounting definition, not evidence of a new experiment. The training environment instead computes logged return from its equity ratio.

For a future standardized protocol, define the realized net return as `V_t/V_(t-1)-1`, including initial capital10000 before the first saved row, and derive final wealth/drawdown/return-based ratios consistently from that series. Any later corrected metric table must be a separately labeled derivative; preserve both historical paths and numbers. No metrics were recalculated or overwritten in this phase.

Historical Meta headline Sharpe .704473757554 and Sortino1.076675605435 refer to saved return-series calculations. Its logged-equity drawdown is -5.4503603643%. Fixed corresponding Sharpe .695260996261 and logged drawdown -5.4562800312%. Do not silently mix definitions when building new paired comparisons.

## Transaction-cost claims

| Claim | Classification | Evidence |
|---|---|---|
| Costs charged on turnover | SUPPORTED | Selected fee .001 times L1 portfolio-weight movement; both environment and offline scripts charge portfolio costs |
| Exact equity/return equivalence | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | Offline logged equity multiplicative and return additive; cross-term discrepancy above |
| Cost doubles robustness | SUPPORTED | Meta proportional-cost sweep .001 -> .002: logged final10445.635297430392 at .002, Sharpe .44857105578567813, positive versus initial10000; narrowly a saved single-period fee scenario |
| Spread/slippage/market-impact realism | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | No separate implemented execution-price spread, slippage, liquidity-volume or impact model located |
| Friction sweeps are independent retraining experiments | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | Offline recombination/repricing of saved experts; adaptive weights can change because scores depend on costs, but experts are not retrained |

Buy-and-Hold uses constant shares and no fee deduction (training/evaluation.py buy_and_hold_curve). The report benchmark and portfolio policies do not yet share fully uniform friction treatment.

## Network claims

| Subject | Network classification | Explanation |
|---|---|---|
| Optional dynamic correlation graph branch | SUPPORTED_BY_EXPLICIT_MODELING | DynamicCorrelationGraphEncoder builds adjacency from within-window returns, applies learned projections/message aggregation and feature gating; hedge agent uses relation diagnostics |
| Selected final Meta+Options as financial-network-aware interpretation | PARTIALLY_SUPPORTED_AS_CONTEXTUAL_INTERPRETATION | Options credit/bond stress suggests economic interactions, but final expert gate does not consume explicit graph representation or modeled credit-network edges |
| Selected final Meta is a trained dynamic GNN/network allocation model | NOT_SUPPORTED | Final pipeline is offline bounded rule-based portfolio blending; optional negative graph code is not part of its execution |

HedgeGraph best reported final9614.15 (Sharpe-.4699), hard shield9379.79 and soft shield9163.25 remain negative evidence. Current soft shields use finite score penalties, so an older reported “hard shield” cannot be reconstructed solely by renaming the current implementation. Macro/graph failure must not be omitted from later paper discussion.

## Reproducibility and statistical scope

| Claim | Classification | Evidence / limit |
|---|---|---|
| Saved-result metric reconciliation and offline ensemble replay | SUPPORTED | Phase0 frozen evidence verifies saved logs, source snapshots, recoverable data hashes, independent accounting and unchanged offline recombination |
| Historical checkpoint replay | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | HISTORICAL_CHECKPOINT_STATUS=NOT_AVAILABLE |
| Exact end-to-end training reproducibility | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | Original environment/downloads/processed panels not fully recovered; current config and seeds do not prove identical training |
| All comparator metrics independently recoverable | PARTIALLY_SUPPORTED | SAC/macro/HedgeGraph raw logs missing; reports/summary alone cannot support fresh paired tests |
| Uncertainty estimation | SUPPORTED | Existing per-policy moving-block bootstrap and CI calculation; not multi-seed robustness |
| Significant superiority / robust across folds and seeds | NOT_SUPPORTED_BY_CURRENT_EVIDENCE | No paired statistical tests, true fold runner or multi-seed aggregate framework located |
| Complete automatic experiment traceability | PARTIALLY_SUPPORTED | Config serialization and saved logs exist; Phase0 hashes preserve baseline. Per-run automatic SHA/data/fold/seed registry, immutable output enforcement and persistent checkpoints are missing |

## Required later corrections and gates

1. Complete Phase2 timestamp/no-lookahead audit before implementation: scaler boundaries, options availability, execution/decision timing, date alignment, fallback filling and graph feature indices.
2. Later distinguish single chronological holdout from genuine walk-forward and isolate model-train scaler fitting; do not change old results to imply a protocol not run.
3. Preserve offline accounting variants; use one explicit realized-return definition for new experiments.
4. Narrow adaptive-gate novelty to stateful switching/blended-cost controls and incremental relation conditioning; old bounded causal turnover-aware softmax is the mandatory comparator.
5. Label graph results as negative optional branches and final network wording as contextual where appropriate.
6. Retain reproducibility limits, comparator evidence levels and single-period statistical limits in future manuscript revisions.

No manuscript edit or upgrade implementation was made. `GO_FOR_NO_LOOKAHEAD_AUDIT` is conditional on retaining this narrowed nonduplicate plan, not approval to claim algorithmic improvement or skip remaining gates.
