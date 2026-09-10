# Phase 5 development protocol — generation 1

Written before any MetaGate validation/test metric. Original research SHA remains
`40da5866d145765e2d21c0c2dbfde036a1bc9fff`; authoritative data HEAD is
`d064bd1d8bb417ae2de1dee77424666da07709fa`.

## Scope and immutable inputs

Only the hash-checked active Panel A development slice 2015-03-31..2024-12-31 is
allowed. No lockbox opt-in is exposed by this runner. The frozen five folds test
2020..2024. G6 has a bounded overlay interface but no official evidence because
Panel B provenance is incomplete. No raw data, historical result or manuscript edit.

Classification: existing DQN/online AC architectures, canonical environment,
G0/G1, scalers, immutable registry, classical policies and paired bootstrap are
EXISTS_AND_VERIFIED and reused. OOF orchestration is EXISTS_BUT_PARTIAL, extended
from fold isolation checks. Learned sequential alpha/portfolio objective is
NEW_AND_JUSTIFIED; historical adaptation alone is not new. SAC is deferred as an
optional comparator to prioritize the mandatory CPU matrix.

## Experts and chronological stacking

No existing ten-seed V1 list was found. Freeze seeds
**[42, 7, 13, 21, 37, 61, 73, 89, 101, 137]**, never replace poor seeds.

Use existing GRU64 dueling Double DQN and online TD AC, existing constructor
defaults (AdamW lr .0003, weight decay .0001, gamma .995; DQN batch64,
update every4, replay20000, epsilon1 -> floor.03 with decay.985 per episode,
target tau.01; AC update every4, critic weight.7, entropy.002). Keep the historical
100-episode budget for each prefix, fixed final epoch, no expert hyperparameter
search. No PPO, teacher warm start, online teacher or new encoder. These inherit
the Phase 3 causal adapter, not a claim to reproduce historical teacher-trained
weights. Fixed-prefix final-epoch selection is explicitly chosen before results:
it prevents OOF checkpoint selection from seeing its prediction block and permits
identical-prefix reuse. The old validation-selected adapter remains available.

Expert input is the same 48 SPY/SH/TLT technical columns for all variants, plus
the existing account state. Each prefix fits its own scaler. Prefixes end at
calendar years 2015..2022; same prefix/seed/model is trained exactly once and
shared across all outer folds that need it. Logs/checkpoints retain their true
prefix identity; outer-fold uses retain references rather than pretend retraining.
Hardware is CPU-only PyTorch 2.9.1; one Torch thread per worker, no CPU/GPU mixing.
Caching immutable environment arrays changes access cost only, with ledger parity
tested against the original environment.

OOF blocks predict each year 2016 through the outer train-end year. Thus fold0
has three blocks (2016/17/18), expanding to seven in fold4. Each block uses only
the prior-year prefix checkpoint/scaler. Exclude the first predicted execution row
whose decision cutoff equals expert_train_end: retained rows assert
expert_train_end < prediction_date = decision_cutoff < reward_end <= outer_train_end.
Block-local gate state/wealth reset; preceding expert outcomes are not invented.
Outer experts train through outer TRAIN only and supply validation/test streams.
**No optional train+validation refit** in generation1; MODEL_SELECTION and
OUTER_TEST_FIXED_TRAIN_CHECKPOINT are distinct stages. No test-time fitting.

## Gate context and architecture

G0 fixed .5; G1 calls the historical prior20 score unchanged: Sharpe -1.5|MDD|
-.35 mean turnover, temperature1, bounds [.25,.75]. All G variants reuse the
same full-precision expert streams and execution dates.

G2 uses eight features: per AC/DQN, prior20 mean canonical net return, Sharpe
(population standard deviation, epsilon1e-8), absolute drawdown including initial
wealth, and mean turnover. The current execution-row return is excluded. Until
20 prior observations exist, alpha=.5 and the row is marked warmup. Gate scaler
fits finite OOF training context only; validation/test transform only.

G3 adds explicit alpha state: initial .5, raw change=delta*tanh(z),
alpha=clip(previous_alpha+raw_change,.25,.75). G2 uses .25+.5*sigmoid(z).
G4 adds exactly seven market features: SPY_Volatility_20, SPY_Momentum_20,
CBOE_VIX, its trailing20 percentage change, DGS10_minus_DGS2, trailing20 mean of
the equally weighted already-lagged HYG/LQD/EMB credit returns, and trailing20
percentage change of already-H10-aligned DTWEXBGS. No DXY renaming or options proxy.
G5 adds the seven frozen Panel A relation columns (corr_SPY_TLT, corr_SPY_SH,
downside_corr_SPY_TLT, beta_TLT_SPY, hedge_effectiveness_TLT, vol_ratio_TLT_SPY,
corr_SPY_TLT_change); existing 60/min20/change20/downside-min5 settings unchanged.

M0 is linear (n+1 parameters). M1 is Linear(n,16), Tanh, Linear(16,1)
(16n+33 parameters). n=8/15/22 for G2-G3/G4/G5. Output layer starts at zero;
M1 hidden initialization is seeded. Adam lr.01, 20 epochs, grad norm1, float64
gate/wealth, full chronological differentiation within each block. Independent
blocks have equal loss weight; no random timestep shuffling, no detached alpha
path and no validation-driven epoch search. Executed weights are cast to float32
as in the existing smoothing helper; its cast has the ordinary identity gradient.

## Objective calibration and search freeze

L = -mean(log1p(canonical_net_return)) + lambda_down*mean(min(r,0)^2)
+ lambda_turn*mean(executed_L1_turnover) + lambda_switch*mean(abs(alpha_change)).
Use old holdings for waiting-period returns, then charge the arriving target;
terminal new order cancelled. Cap.70, per-asset max change.08, cash residual with
zero yield, initial wealth10000. Primary proportional cost=.001 for all methods.
No oracle labels, weighted-expert-return shortcut, spread/slippage selection or
new cash dimension.

Before any gate validation, use only seed42's first OOF training block to record
numerical growth/downside/turnover/alpha magnitudes with deterministic .5 blending
and a fixed sinusoidal bounded alpha probe. This is calibration evidence, not a
candidate performance comparison. Freeze lambda_down=1 and lambda_turn=.001:
these are fixed compact penalties on squared daily downside and turnover, not a
performance search. Switching candidates are (.01,0), (.02,.0001), (.05,.001).
Calibration must show finite nonnegative terms; record their weighted magnitudes
without adapting candidate values to validation/test results. The machine-readable
preregistration, calibration hashes and DEVELOPMENT_SEEDS.json must exist before
the first MetaGate validation result. No expansion after that point.

Hierarchical search per fold, aggregated over the same ten seeds:
G2 compares M0/M1 (two candidates); select architecture. G3 retains it and compares
the three switching pairs. G4/G5 inherit architecture/switching/objective unchanged
and add only their respective feature group (one candidate each). Total seven
candidate configurations per fold across the hierarchy. If no validation-feasible
candidate exists, retain the highest-ranked infeasible candidate only as a labeled
diagnostic so the matrix is complete; it cannot qualify for the final candidate.

Feasibility: finite canonical metrics, valid provenance/bounds, median turnover
<=1.25*G0 and absolute drawdown no more than .02 worse than G0. Select median
validation Sharpe over ten seeds. Within .02 Sharpe of the maximum, prefer M0,
then lower turnover, smaller absolute drawdown, fewer features, deterministic
candidate ID. Freeze each fold selection before its test run; no test-driven search.

## Evidence, decision and reporting

Run 5 folds x10 seeds for DQN/AC/G0-G5; classical BuyHold/EqualWeight/RiskParity/
MinVariance/VolTarget once per fold (no duplicate seed evidence). Save checkpoints,
scalers, context rows, alpha/raw/delta/state, proposed/executed weights and full
canonical ledgers through the immutable registry. All artifacts are development
OOS evidence, not the final confirmatory result; 2025 remains untouched.

Paired moving-block bootstrap reuses the existing implementation: block20,
1000 replications, seed42, same time indices across methods/seeds within each fold,
equal fold weights. Report mean paired effect/95% CI, fold medians and seed spread.
Primary G5-G0/G5-G1; secondary G1-G0,G2-G0,G3-G2,G4-G3,G5-G4. Descriptive secondary
comparisons are not multiplicity-adjusted confirmatory discoveries. Cost sensitivity
.001/.0015/.002 replays fixed primary selected target streams after selection,
never chooses a model or retrains it; not a policy-feedback counterfactual.

To pass: positive aggregate median Sharpe delta versus both G0/G1; positive median
paired Sharpe direction in >=3/5 folds versus each; median turnover<=1.15*G0;
median absolute drawdown<=G0+.01; all leakage/ledger/provenance/allocation gates pass;
validation-feasible in every fold. Use strict turnover/drawdown thresholds with
**no discretionary compensation exception**. No threshold relaxation.

STRONG additionally needs favorable paired mean and 95% Sharpe CI excluding zero;
SUPPORTIVE needs favorable mean/median, majority-fold direction and acceptable
risk/cost; NEGATIVE requires adverse mean/median with CI entirely below zero;
otherwise INSUFFICIENT. These describe development evidence only.

Rank passing variants by median Sharpe; within .03 prefer Sortino, then lower
turnover, smaller absolute drawdown, simpler G variant. The final lock stores the
selected G and its exact fold-specific selected settings plus the frozen validation
selection procedure. Final-fit settings are those selected for that G in fold4
(validation 2023), a rule fixed now; future fitting on all development data requires
the separately authorized next phase. Never open 2025 in this phase.

Failure reruns only for crash/hardware/corruption/deterministic bug, with original
and replacement IDs and reason. Resume completed hashed runs without retraining.
Do not replace seeds, hide negative results, or silently make a new generation.
