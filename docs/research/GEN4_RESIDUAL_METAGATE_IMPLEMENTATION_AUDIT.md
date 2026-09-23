# Gen4 anchored residual MetaGate implementation audit

Date: 2026-09-23. Scope: software/integration gate only. Starting HEAD024e52c489112f995d772f0ec4ed7e0bbad36237 is the immutable OOF execution identity, not the new gate implementation SHA. The commit containing this audit records the implementation identity. No real Gen4 fit, financial performance, comparison or candidate selection has been run. No push.

## Existing behavior and exact delta

Classification EXISTS_BUT_PARTIAL. Reuse the Phase5 differentiable sequential_rollout and canonical CausalPortfolioEnv/transition, existing FoldScaler, seed setup, ledger metrics and paired statistics. Original modules and all frozen methods remain unchanged. New files: training/v1/gen4_metagate.py, training/v1/gen4_reporting.py, scripts/check_gen4_metagate.py and tests/v1/test_gen4_metagate.py.

The old gate exposes expert-history inputs and optionally stateful alpha increments. Gen4 has exactly one float64 CPU affine layer, seven inputs and one bias (eight parameters), initialized to zero. score=b+theta^T*z; alpha_DQN=.50+.10*tanh(score); alpha_AC=1-alpha_DQN. Bounds[.40,.60]; no threshold,deadband,hysteresis,hidden layer or previous-alpha/residual dependence. The old rollout's coefficient multiplies its first expert argument; the adapter explicitly passes DQN first and AC second. This changes coefficient orientation only, not accounting. Previous alpha is ignored by the model; the rollout's stored movement diagnostic is not an objective penalty.

## Features and standardization

Exact persisted order: SPY_Volatility_20, SPY_Momentum_20, CBOE_VIX, VIX_change20, DGS10_minus_DGS2, credit_return20, USD_change20. Same authoritative modeled-availability transformations as the preregistration. A restricted selector reads no relation or expert-history fields. Every underlying external availability timestamp must be nonmissing and <= its panel cutoff. VIX/USD changes use trailing20 with fill_method=None; credit uses the existing trailing20 mean. No backfill,interpolation,new features or outcome ranking. All feature timestamps/data paths exclude2025.

ContextScaler uses the existing population-variance StandardScaler and scale1 for constants. Fit only complete finite chronological unique OOF context rows within the outer training boundary; never validation/test. Persist feature order,means,scales,variance,fit timestamps,index hash and snapshot SHA256. Strict feature-order mismatch raises. Evaluation requires scaler_fit_end < first decision cutoff. Missing context is explicitly alpha=.50 with zero placeholder input and a warmup flag; canonical performance rows are retained, not filled from future observations or silently dropped.

## Objective, optimizer and seed audit

Objective is negative mean canonical net log-growth per annual block, with equal mean across blocks. The unchanged rollout blends expert executed-weight proposals, applies .08 smoothing/.70 cap and inherited float32 target rounding, cancels terminal orders, then computes turnover, .001 proportional cost and net=(1+gross)*(1-cost)-1. Holdings reset for each block. New targets earn the following interval; existing holdings earn the arriving return. Costs are from executed ensemble turnover, never blended expert dollar costs. No secondary downside,turnover,switching,residual,entropy,L1 or L2 term.

Optimizer audit of training/v1/metagate.py: its universal fixed defaults are Adam lr.01,20 full-batch epochs,zero linear output initialization,clip_grad_norm1,float64 gate,one chronological pass per block/epoch and one optimizer step after equal block-weight gradients. These defaults were not selected from Phase5 outer-test results. Gen4 freezes Adam betas(.9,.999),eps1e-8,weight_decay0,amsgradFalse,CPU/one Torch thread,deterministic algorithms,no schedule/early stopping/checkpoint selection/search; fixed final epoch20. Outcome-selected M0/M1 and switching configurations are not inherited. No identifiability regularizer is required.

GATE_STOCHASTICITY=DETERMINISTIC_SINGLE_FIT for a fixed input stream. The ten frozen expert seeds [42,7,13,21,37,61,73,89,101,137] still define50 distinct fold/seed stream pairings; this does not collapse the experiment into one overall fit. Zero initialization removes intended gate initialization variability. Synthetic fits with different allowed seeds produce identical weights/history for identical data. These are algorithm replicates, not independent market histories.

## OOF and final expert integration

Frozen OOF manifest SHA256 b17c2ebcb335d0ce7c609d2bdf33dd66ccd2373ee04f16eede747e6cd115e956; completion receipt SHA2565363d56d2bbf4f69640983dabc6a9039a8304c62f1b2ef2334b799940f3c0131. Read-only audit independently verifies500 logical requirements,200 unique COMPLETE fits/canonical prediction artifacts,50150 physical prediction rows,zero in-sample rows,zero duplicate completions and minimum strict gap2 calendar days. The existing completion reports125340 logical row references. Both50 final DQN and50 final AC checkpoint hashes remain unchanged.

Coverage verification uses registry receipts,all frozen source hashes,semantic fit configuration,source checkpoint/prediction hashes,consumer mappings and every row's strict train_end < prediction_date = decision_cutoff < execution_date <= outer_train_end. A real fit refuses missing/unverified coverage, reassembles its blocks from immutable evidence and checks the exact outer fold; caller arrays are not trusted as research training data. No actual real fit was called here. Synthetic fitting is restricted to fixtures before2015.

The data assembler joins only the seven causal fields at each expert decision cutoff,OOF allocations and arriving asset returns needed by the frozen objective. No teacher-history features. Future evaluation requires registry-backed final expert streams, exact final checkpoint path/hash,seed,data,fee,fold and score boundaries; auxiliary clones cannot replace final experts. All sources are read only. Final evaluation also verifies canonical context against the authoritative panel. No validation/test stream was replayed for new Gen4 performance in this task.

scripts/check_gen4_metagate.py exposes only --audit-oof. It offers no train/evaluate/2025 option. Future research runner/manifest/execution requires separate authorization. Parameter records expose coefficients,bias,feature order,scaler hash and frozen optimizer values for future persistence.

## Reporting and gates

Future reporting supports canonical Sharpe,Sortino,total/annualized return,final wealth,signed MaxDD,turnover and transaction cost. Alpha diagnostics include mean/median/population std,mean absolute anchor deviation,three bands,exact boundary hits,within-block changes,anchor-breaking same-side streaks,DQN/AC tilt frequencies and warmup counts. Terminal-cancelled decisions are excluded from primary mechanism summaries but retained in financial ledgers. Per-run,per-fold and equal-fold summaries avoid treating pooled seeds as independent histories. Raw/standardized context and its availability bound,expert proposals,score,alpha and scaler hash are logged by the future evaluation adapter.

All eight frozen success criteria implemented: median paired Sharpe>0;>=4/5 positive fold-median Sharpe;median paired turnover/cost<=0;median paired absolute-DD change<=0;each fold's median paired absolute-DD deterioration<=.015;integrity PASS;performance retrains0. Aggregate DD uses paired differences exactly as preregistered, not Gen3's marginal-median ensemble convention. Technical/negative/no-candidate/candidate verdicts do not modify criteria. Statistics reuse moving blocks20,samples1000,seed42,equal-fold weighting and round-trip floats. Classical BuyHold/EqualWeight/RiskParity/MinVariance/VolTarget definitions stay unchanged; their descriptive competitiveness label is not an additional primary veto.

## Software validation and limits

183 tests PASS in the final combined V1/Gen2/Gen3/Gen4-OOF/Gen4-gate suite:52 new gate/reporting tests plus131 existing regressions. New coverage includes bounds at scores +/-1e6,orientation,non-accumulation,affine capacity/schema exclusion,causal scaler/order/hash,strict OOF/manifest gates,missing-context anchoring,synthetic DQN-superior/AC-superior/identical experts,deterministic optimizer,zero-residual exact G0 equivalence,canonical rollout versus environment,executed costs and terminal handling,final-path substitution rejection,paired-vs-marginal drawdown,4/5 and1.5pp guards,integrity/retry vetoes,statistics constants,float reproducibility,alpha streaks,hierarchical/classical reporting,zero access counters and runner rejection of training/2025 options.

G0 equivalence uses manufactured2010 price/allocation fixtures: canonical net returns,wealth,turnover and costs match exactly at zero residual; differentiable rollout net/turnover matches canonical execution to1e-12 absolute tolerance. All optimization tests use toy data; no financial claims follow. Existing tests may construct synthetic historical-date arrays but do not access real2025 values.

Evidence: artifacts/upgrade_v1/gen4_residual_metagate/software_gate/OOF_INTEGRATION_AUDIT.json and software_tests_final.log. Actual OOF integration audit only hashes/parses provenance,timestamps and feature availability; no Gen4 model inference/optimization or financial metrics. No completed gate research artifact exists.

Known limitations remain unchanged: inherited lambdas were selected retrospectively on Gen2 validation; weight/scaler OOF does not imply historical hyperparameter-selection independence.2020-2024 remains post-development exploratory evidence. Modeled publication/revision assumptions remain; bounded stateless alpha can still sustain long tilts. Synthetic correctness is not demonstrated economic superiority. A separately authorized frozen research execution stage is needed before any real gate fitting or result.

VERDICT=GEN4_IMPLEMENTATION_READY_FOR_TRAINING
GEN4_RESEARCH_TRAINING_STARTED=NO
GEN4_REAL_PERFORMANCE_ACCESSED=NO
FINAL_LOCKBOX_2025=CLOSED
strategy_metric_access_count=0
PUSH_STATUS=NOT_PUSHED
