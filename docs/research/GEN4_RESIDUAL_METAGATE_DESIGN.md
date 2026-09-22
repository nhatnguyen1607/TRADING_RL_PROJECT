# Generation 4: anchored shrinkage residual MetaGate design

Status: PREREGISTRATION_AMENDED_OOF_PLAN_READY. Documentation only; auxiliary implementation plan ready, training NOT started. Historical blocked audit follows; its scope restriction is superseded by the dated amendment below. Starting HEAD31de1650b66c6d67c813b3537d23a67e57bbb1a8, branch research/adaptive-meta-upgrade-v1. This document preserves the original blocked finding and the subsequent pre-outcome protocol resolution. No Gen4 code, run, performance, experiment manifest or candidate lock has been created.

## Research question and evidence

Can a conservatively anchored residual ensemble gate preserve the diversification benefit of fixed50/50 AC/DQN-V3 while limited context-conditioned deviations improve risk-adjusted performance without the persistence, saturation, turnover and drawdown problems of prior adaptive designs? This is an unconfirmed hypothesis.

Phase5 ended without a candidate. Its G3-G5 controller updates alpha from its previous value, then clamps to[.25,.75]; it is bounded, not mathematically unconstrained, but can accumulate persistent tilts and remain near bounds. Phase5 selected architectures and switching settings on validation; those selected choices are not inherited as Gen4 defaults. Gen2 target-gap regularization reduced activity but failed its expert risk gate. Gen3 explicit HOLD improved the primary DQN median-based gate but the ensemble and legacy guards failed. The Gen3 diagnosis records median paired expert Sharpe+0.12296, mean expert Sharpe delta+0.02625 versus ensemble-0.03837, and about48% transmission of turnover/cost reductions. AC diversifies in some folds and dilutes or adds tail exposure in others; complementarity is MIXED. HOLD preserves risky exposure and is not cash. Classical competitiveness remains weak.

Fixed50/50 is a useful shrinkage reference, not demonstrated optimal across all fixed allocations. No fixed-weight search established a 'best' blend. The primary comparison is specifically G0-V3, not a retrospectively selected fixed weight. Narrow residual capacity is motivated by repeatedly inspected development history, not evidence that it will solve the failure. Full Gen3 diagnosis:GEN3_POST_DEVELOPMENT_DIAGNOSTIC.md.

## Requested method, unchanged by this audit

Expert A is frozen Gen3 PRIMARY DQN-V3, expert B is the existing frozen AC; HOLD_ONLY is excluded. Let a_t and d_t be their causally available executed-weight proposals under the inherited accounting semantics. For standardized context z_t:

    g_theta(z_t) = b + theta^T z_t
    delta_t = 0.10 * tanh(g_theta(z_t))
    alpha_DQN_t = 0.50 + delta_t
    proposed_t = alpha_DQN_t*d_t + (1-alpha_DQN_t)*a_t

Alpha is the DQN coefficient in Gen4. Existing Phase5 code uses alpha as the AC coefficient; future implementation must explicitly adapt that orientation and test it. At0.50 both definitions give the same G0-V3 anchor. Risky weights remain nonnegative and sum<=.70, cash is1-sum(risky weights). Apply the existing ensemble smoothing/execution and terminal cancellation after blending.

Residual magnitude is fixed at0.10, alpha range[.40,.60]. Linear7-input affine score,8 parameters total, zero hidden layers. No architecture/bound/grid search, relation features, expert-history score, previous-alpha input, residual integration, explicit rho/decay/half-life/EMA or additional penalty. Portfolio holdings retain canonical execution state; that is not recurrent alpha state. Rolling market features remain causal summaries of history.

A stateless anchored formula removes the previous-alpha accumulation mechanism. It does not guarantee empirical mean reversion: a constant nonzero score can sustain a tilt and tanh can saturate. No claim of automatic economic shrinkage benefit or elimination of long same-side streaks is justified. Those remain diagnostics. The only fallback is HOLD_EXPOSURE_PERSISTENCE_RISK_STUDY, deferred and not implemented in Gen4.

## Feature audit

Phase5 feature_names('G4') contains8 expert-history columns plus7 MARKET_FEATURES. The market/risk block is separable. Use all7 existing market columns, in this exact order, with no outcome-driven subset search:

| Column | Exact inherited construction | Availability at decision cutoff t |
| --- | --- | --- |
| SPY_Volatility_20 | Sample rolling20 std of adjusted-close daily SPY Return, pandas default ddof1 | Completed bars through t; trailing only |
| SPY_Momentum_20 | Adjusted SPY close pct_change(20) | Completed closes through t |
| CBOE_VIX | Aligned CBOE VIX level | Modeled next SPY session after reference date; backward-asof valid release, max7 calendar days |
| VIX_change20 | Aligned CBOE_VIX.pct_change(20,fill_method=None) | Both aligned values already available by t |
| DGS10_minus_DGS2 | Aligned DGS10 minus aligned DGS2, percentage points | Each component next-session modeled release; max7 calendar-day carry |
| credit_return20 | Mean of aligned HYG_credit_return,LQD_credit_return,EMB_credit_return, then rolling20 mean,min_periods20 | Adjusted-close ETF returns aligned with one-session lag; no future fill; active panel requires all components finite |
| USD_change20 | Aligned DTWEXBGS.pct_change(20,fill_method=None) | Broad U.S. Dollar Index, not DXY; modeled H.10 previous-week Monday16:15 ET release, federal-holiday adjustment, then one SPY session strictly after release |

All columns are read at expert decision_cutoff, not the arriving execution date. The underlying source has modeled publication schedules and retrieval-vintage/revision limitations; 'causal' means compliant with the frozen availability model, not a point-in-time historical-vintage guarantee. Reuse authoritative Panel A unchanged. Read-only check found2436 fully finite context rows among2456 development rows through2024-12-31; first20 derived change/rolling rows remain warmup. Availability timestamps for VIX,rates,USD and credit components do not exceed their panel cutoff.

The7-column block was previously used as G4's incremental context; a standalone market-only linear gate was NOT established as the cause of G4's observed improvement. This proposed restricted input is the user-specified feature family, not a new performance-selected subset. Exclude all8 AC/DQN return20/sharpe20/drawdown20/turnover20 features and all7 G5 relation columns. No portfolio drawdown score or historical G1 formula is added. Old market_context reads relation columns for its general helper; a future restricted selector must expose only the7 specified fields.

L1(d_t-a_t) is causally computable from the two already-issued proposals. It is absent from the frozen G4 feature list, so it is diagnostic-only. Offline logged executed weights are usable as proposals because their smoothing depends on known internal holdings and issued targets, not the next close; next-row returns/equity/reward are not inputs. Terminal cancellation follows the existing known scoring boundary. This causal interpretation needs a dedicated future test.

## Objective and optimization audit

Phase5 portfolio_loss equals:

    mean[-log(1+net_return)]
    + lambda_down * mean[min(net_return,0)^2]
    + lambda_turn * mean(executed_L1_turnover)
    + lambda_switch * mean(abs(alpha_t-alpha_previous))

Coefficients:net-growth1,lambda_down1,lambda_turn.001; G2 lambda_switch0. G3 searches (max_alpha_delta,lambda_switch)=(.01,0),(.02,.0001),(.05,.001), inherited byG4/G5. Selected G4 fold0=M1/.05/.001; fold1=M0/.01/0; fold2=M0/.05/.001; fold3=M0/.05/.001; fold4=M0/.01/0. These were outcome-selected validation settings and are not copied. The switch term penalizes alpha movement independently of executed portfolio turnover; reset alpha=.50 at each training block, and original rollout logs even terminal proposed changes.

Gen4's requested objective is only canonical net log-growth of the executed blend:negative mean log(1+net_return), with proportional costs already inside net_return. No downside, extra turnover, switching, residual L1/L2 or entropy penalty. Existing loss code permits zero secondary coefficients and the differentiable accounting rollout does not mathematically require a nonzero one. This objective is therefore feasible by inspection; no training or gradient experiment was executed here.

Compatible fixed optimizer design:Adam,learning_rate.01,betas(.9,.999),eps1e-8,weight_decay0,amsgradFalse;20 full-batch steps/epochs; zero coefficient/intercept initialization; float64 gate/accounting with inherited float32 executed-target rounding; CPU/one Torch thread, deterministic algorithms; gradient norm clip1. Per-epoch objective averages the per-block mean losses equally, matching existing infrastructure. Zero gradients once per epoch, accumulate loss/B across chronological blocks, one optimizer step; reset holdings/cash for each block. Fixed final epoch, no early stopping, validation checkpoint selection, scheduler or optimizer search. The .01/20 procedure is the universal Phase5 fixed procedure, not a picked winner from its architecture/switching search. Exact future runtime versions must be pinned before any run.

OOF-only StandardScaler:fixed7-column schema, train-block complete finite rows sorted chronologically, unique dates, population variance and zero-variance scale1 as in existing StandardScaler. Fit on permitted gate TRAIN only. Missing/warmup context gives alpha=.50, never backfill or fit on validation/test. No scaler can be fit now because the valid Gen3 OOF block set is missing.

## Verified identities and historical blocking OOF finding (prior scope)

Gen3 manifest SHA355681f438bf346a3bbd112318e446e20a8f6f9d8b79dd9277e7182f2e4022ee remains tied to runner984e2196b7d35d85faccdd9bbbeecf80aed0ebfc. TRAINING_COMPLETE.json SHAcd86dce6e9c4e59f829cfd6a2c457ac30040e5814bdaeba0633feb3669a1fab8 identifies100 completed fits; exactly50 V3_PRIMARY records are permitted. Primary fit keys fit_fold{k}_V3_PRIMARY_seed{s}; no HOLD_ONLY substitution. The same manifest's expert_sources['{k}_AC_{s}'] identifies50 frozen AC fits, and sources['{k}_AC_{s}'] their paired test streams. G0-V3 is the G0_V3 record in each immutable fold{k}_test_index.json. Registry completion and checkpoint hashes for all50 primary and50 AC fits, and all50 G0 records, were verified during this audit. Exact checkpoint hashes are recorded in the companion preregistration appendix.

G0 reproducibility check passed across12580 existing rows:raw target equals half each expert's executed-weight proposal; inherited .08 component smoothing/.70 cap/float32 rounding and terminal cancellation reproduce executed weights exactly; turnover,cost_fraction=.001*turnover and next_value=previous_value*(1+gross_return)*(1-cost_fraction) reconcile. This checks existing ledgers, not a new backtest or Gen4 performance.

Historical BLOCKER under the prior no-new-fit scope:the existing Phase5 OOF contract requires train_end_expert < prediction_date=decision_cutoff < execution_date <= outer_train_end and at least3 yearly blocks. Fold0 requires2016,2017,2018 predictions from2015,2016,2017 prefix fits. No such DQN-V3 primary fits exist. Earliest Gen3 primary train_end is2018-12-31; all50 fits use outer train ends2018,2019,2020,2021,2022,10 seeds each. Existing Gen3 has only these fits,100 test-stream records and50G0 records (252 registry attempts including2 failed HOLD_ONLY attempts); no Gen3 OOF streams.

For fold0's preserved gate TRAIN interval, every existing V3 checkpoint's training end is at or after the last permissible cutoff. Thus zero valid gate-training samples can be generated from the available frozen V3 fits. Replaying a2018-trained checkpoint on2016-2018 is in-sample. Using its2019 predictions changes the gate partition to the existing validation year. Borrowing later outer-test predictions changes the chronology. Using old8-action DQN OOF streams changes the expert. Creating missing9-action prefix experts requires additional expert training expressly forbidden here. No one of these is silently adopted.

There is also a configuration-provenance dependency for any future resolution:Gen3 inherited each outer fold's lambda from Gen2 validation in the following year. Labeling retrospective earlier-prefix predictions fully OOF requires addressing hyperparameter-selection availability as well as weight-training dates. This task does not retroactively reinterpret Gen3, select new lambdas, or authorize prefix training.

Prior task STOP condition activated:OOF_CONTRACT_CANNOT_BE_PRESERVED_WITH_CURRENT_FROZEN_EXPERTS. User section40 explicitly requires BLOCKED. The requested method skeleton can be documented; a runnable preregistration cannot honestly be marked READY. Separate user/scientific resolution of the conflicting OOF coverage/frozen-expert constraints is required. No scope expansion is presumed.

## Novelty, risks and disposition

Classification:EXISTS_BUT_PARTIAL, with NEW_AND_JUSTIFIED design delta limited to the explicitly requested non-accumulating linear7-feature DQN-oriented +/-0.10 residual and net-growth-only objective. Fixed blends, bounded gates, market/risk context, costs and residual shrinkage proposals already exist; no 'first' claim. An existing direct G2 gate is also stateless but uses different features/bounds; Gen4 is not the invention of stateless gating. Risks include saturating logits without regularization, low signal in seven macro/market features, repeated development reuse, finite expert quality, prolonged risky HOLD, unstable expert complementarity and revision/availability assumptions. Removing integrator state does not cure all these.

PHASE5/GEN2/GEN3 remain COMPLETE_NO_CANDIDATE. Current GEN4_STATUS=PREREGISTRATION_AMENDED_OOF_PLAN_READY; GEN4_PREREGISTRATION_READY=YES_FOR_OOF_IMPLEMENTATION_PLAN; GEN4_EXPERIMENTS=NOT_STARTED. The preceding blocked discussion records the prior task, not the active amended scope. All eventual2020-2024 findings must be POST_DEVELOPMENT_EXPLORATORY_EVIDENCE. >=4/5 favorable folds is stricter internal consistency, not restored independence.2025 remains the sole untouched final lockbox; CLOSED/access0. No implementation, training, new allocation evaluation or push. See companion preregistration for prospective gates/tests and current amended status.

## Pre-outcome OOF resolution - 2026-09-22

See the normative PRE_OUTCOME_PREREGISTRATION_AMENDMENT: AUXILIARY OOF EXPERT CROSSFITTING in GEN4_RESIDUAL_METAGATE_PREREGISTRATION.md and GEN4_OOF_EXPERT_COVERAGE_MATRIX.csv. Frozen experts means final/evaluation method and checkpoint identities remain frozen; auxiliary exact-method historical prefix clones are now permitted solely for OOF meta-training streams. No final expert is replaced or retrained. This is PRE_OUTCOME_PROTOCOL_COMPLETION: no Gen4 outcome exists, no gate equation/context/objective/optimizer/success gate/split changes.

500 logical requirements map to200 exact semantic fits:130 DQN-V3 (30 reusable,100 missing),70 AC (all reusable). Outer-fold lambda [.001,.0005,.001,.001,.0005] is retained on every prefix; cross-lambda substitution prohibited. Fold0 retains2016-2018 predictions from2015-2017 prefixes. Future new fits only in artifacts/upgrade_v1/gen4_residual_metagate/oof_experts/, purpose GEN4_OOF_CROSSFIT_ONLY and ineligible for candidate/final selection. Full identity matching is required for deduplication; CSV maps every logical requirement to its physical key.

OOF means strictly out-of-prefix learned weights/scalers, not historically available lambda selection: inherited lambda was chosen later on Gen2 validation. This conditional retrospective crossfit limitation remains explicit; no claim of fully nested or independent confirmation. No validation migration,fold dropping,in-sample streams or performance ranking. All required coverage/COMPLETE/strict-date/unique-key/final-hash/untuned-outcome/closed-lockbox checks and original software tests must pass before gate training. Today auxiliary implementation is GO; auxiliary training and gate training remain NOT_STARTED.2025 CLOSED/access0; no push.
