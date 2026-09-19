# Generation 3: advantage-gated explicit no-trade DQN ? design

STATUS=DESIGN_PREREGISTRATION. Documentation only: no implementation, synthetic model execution, training, new performance calculation or lockbox access in this task.

Starting code/research HEAD: b35ffb66fb2ddaf8fd4c28aecdced59916ff02c8. Branch: research/adaptive-meta-upgrade-v1. Original paper baseline remains40da5866d145765e2d21c0c2dbfde036a1bc9fff. The documentation commit containing this document is the Gen3 preregistration identity; a future implementation must record its own SHA separately. Gen2 manifest remainsfee09280adaf5f02fca5a5c55ca00a551c841746c88c3950987f7fda644457a1.
Generation 3 was designed after inspecting Phase-5 and Generation-2 results from2020-2024. These years are POST_PHASE5 METHOD DEVELOPMENT / exploratory post-development evidence, not independent confirmation. Only untouched2025 may later provide final confirmatory evidence, under separate authorization. This registration prevents within-generation outcome-driven changes; it does not remove prior adaptive reuse of development data.

## Question and motivation

Can an explicit learned no-trade decision improve the transaction efficiency, drawdown robustness, and risk-adjusted performance of a discrete-target portfolio DQN beyond Generation-2 reward-based target-change regularization?

Phase5 concluded NO_CANDIDATE_FOR_LOCKBOX. Saved Gen2 evidence concludes NO_GEN2_CANDIDATE / NO_MEANINGFUL_EXPERT_IMPROVEMENT, despite partial positive effects: DQN median paired Sharpe+0.1237066384, turnover-0.0146764534 (1.4676 percentage points of mean daily L1 turnover), cost-$35.4769 per initial$10,000; G0 median paired Sharpe+0.0757490433; both have3/5 favorable folds. In2022 (fold2), difference of fold median absolute drawdowns deteriorated by0.0398525450 for DQN and0.0203860448 for G0, exceeding the2pp guard. These are saved Gen2 statistics, not new calculations or a reason to revise Gen2 thresholds. Preserve its failed gates, candidate absence and all outputs. All100 fits/5 folds and deterministic report completion are recorded in the saved receipt; four shutdown replacements remain technical reruns, not performance retraining.

Hypothesis, NOT confirmed: obligatory static-target choice can induce unnecessary reallocation; an observable HOLD decision may reduce harmful switching, turnover and costs and improve drawdown consistency. More abstention could instead delay necessary exits, sustain losses, or collapse into cash after reset. Increasing lambda is rejected: that would retune the prior reward intervention rather than isolate action/decision structure. MetaGate and economic switching hurdles remain deferred.

## Existing implementation audit and novelty boundary

Repository search across agents, training, scripts and research docs finds the absence of HOLD documented in GEN2_DQN_DESIGN.md, but no explicit state-dependent HOLD in the causal DQN. Classification: NEW_AND_JUSTIFIED for this repository action semantic; existing accounting, replay, GRU and fixed ensemble are EXISTS_AND_VERIFIED and must be reused. This is not a claim of literature priority or general algorithmic novelty. No claim of first/SOTA. No new learned gate, loss family, indicator, graph, cost model or baseline.

## Holdings observability and qualified Markov validity

CURRENT_STATE_INCLUDES_HOLDINGS=YES. training/v1/environment.py:CausalPortfolioEnv._get_obs appends np.r_[cash_weight,weights], tiled over the30 observation rows, to48 technical features and casts tofloat32. Shape remains30x52; columns48:52 are [cash,SPY,SH,TLT]. Holdings are current decision-time account state, repeated across rows, NOT a historical holdings sequence. reset initializes weights0 and cash1; step assigns executed target to weights and cash=1-sum(weights). Thus cash is explicit and also inferable. Identical market context with different portfolios produces different last four columns at the existingfloat32 precision.

MARKOV_VALIDITY=PASS_FOR_HOLD_STATE_SUFFICIENCY. This is not a proof of a fully observed Markov market/reward process: running drawdown/equity peak and external market dynamics are not fully encoded. Those are inherited limitations, not silently repaired here. HOLD introduces no need for hidden previous-target memory or new state features. If a future audit finds decision holdings unavailable/misaligned, STOP with GEN3_DESIGN_BLOCKED_STATE_NOT_MARKOV_FOR_HOLD rather than add features.

## Current eight actions

Source envs/trading_env.py:_build_portfolios, _smooth_target_weights; causal mapping in training/v1/environment.py:_target_weights/step.

| Index | SPY | SH | TLT | Meaning |
|---|---:|---:|---:|---|
|0|0|0|0|request cash|
|1|.70|0|0|SPY target|
|2|0|.70|0|SH target|
|3|0|0|.70|TLT target|
|4|.45|0|.25|mixed target|
|5|.20|.25|.25|mixed target|
|6|0|.40|.30|mixed target|
|7|.30|.20|.20|mixed target|

Targets remain originalfloat32 templates. Trade mapping v=clip(w+clip(q-w,-.08,.08),0,1), then cap-rescale if sum(v)>.70, then originalfloat32 conversion. Repeating a template can continue rebalancing toward it. Cash index0 requests liquidation through that same smoothing, not necessarily immediate liquidation, and is not HOLD except coincidentally when already all cash.

## Proposed action8 and exact clock

HOLD index8 resolves q_hold=w_t.copy() and u_hold=w_t.copy() from the exact internal holdings used to construct s_t, before advancing current_step. Do not round-trip throughfloat32 observation or call smoothing/cap-rescale on HOLD: a precision change could generate artificial turnover. Original actions0..7 and their smoothing remain untouched. This is action resolution, not a change to the shared accounting transition.

At decision cutoff t, action is based only on s_t. Existing accounting earns interval(t,t+1] market return on old held weights, then assesses rebalance cost at the next-close execution. The resulting target governs subsequent exposure. HOLD calls the same canonical transition with held=target=w_t; gross=w_t dot asset_returns; turnover=0; fee=.001*0=0; normal PnL, equity, drawdown and base reward still evolve. No price from t+1 resolves HOLD. Terminal cancellation remains unchanged and is logged separately; all last-step trade orders are cancelled under the existing rule and must not inflate learned HOLD statistics.

The simulator carries target allocation weights, not explicit security quantities with passive mark-to-market weight drift. Therefore 'do not rebalance' means exact no-op in its existing allocation/accounting convention. Do not introduce a new buy-and-hold share accounting model to correct that inherited limitation. A need to change accounting is a design STOP condition.

## Zero-margin decision and network compatibility

j*=lowest-index argmax over Q(s,0..7); A_t=Q(s,j*)-Q(s,8). Greedy policy picks j* if A_t>0, otherwise8. Threshold exactly0; no tolerance band, fitted margin, HOLD bonus, risk hurdle or cost multiplier. This is a maximizing nine-action policy WITH HOLD-favoring cross-set ties. Bare torch.argmax with HOLD placed last does not implement that exact tie rule. Future Gen3-specific greedy action resolution must implement the declared tie convention; original V1/V2 agent behavior stays unchanged.

Epsilon exploration remains random.randrange(action_dim), now uniform over9, with the same schedule. Log the greedy advantage even when exploration picks another action and distinguish behavior action. Network architecture in models/dqn_net.py already parameterizes action_dim; only final advantage-stream output width changes8->9. Value stream, GRU64/one layer, hidden layers and dueling mean over all available actions stay structurally unchanged. Nine outputs change initialization draws/output centering; deterministic same-seed mechanism does not imply identical8/9 trajectories or reusable V2 weights.

Replay stores integer actions; gather supports index8. Existing Double-DQN online argmax/target gather is dimension-generic. Preserve its existing tie behavior in training targets (first-index maximizing action); all tied online choices are maximizers. HOLD-favoring ties are the specified behavior/inference decision convention, not an alteration to the Bellman objective. SmoothL1, AdamW, target updates and replay semantics need no unrelated change. Source inspection supports compatibility; all required tests remain pending, not passed by inspection.

## Relation to Gen2 and remaining scope

Primary V3: same Gen2 replay regularizer r_train=r_base-100*lambda*P after base clipping, no second clip; P=max(0,L1(q-w)-L1(u-w)), terminal0. HOLD givesP0. No inference penalty/cash charge. Inherited lambdas for folds0..4: [.001,.0005,.001,.001,.0005], from immutable prior validation selections, never reselected on Gen3 outcomes. Secondary V3-HOLD-ONLY useslambda0 and original V1 reward with the same nine actions; diagnostic only, never substitutes for primary after results.

AC frozen; G0-V3=.5 frozenAC+.5 V3 using existing blending of expert executed-weight streams followed by canonical ensemble execution. DQN HOLD need not imply G0 HOLD because AC can change; do not override the ensemble to force abstention. V1/V2 and classical baselines remain visible. No G2-G5, relation-feature, alpha or MetaGate changes.

Risks: stale risky exposure, cash collapse, lost profitable turnover, biased Q advantages, altered exploration mass across9 actions, correlated seeds, small asset universe, state aliasing, simulator constant-weight approximation and post-development overfitting. HOLD/TRADE outcome associations are endogenous and noncausal. Better costs alone cannot offset a failed preregistered risk gate.

Design decision: GO for separately authorized implementation/synthetic tests only. STOP for absent holdings, temporal ambiguity, accounting change, unrelated network/loss incompatibility, changed Gen2 reward, or2025 access. No implementation/training authorization is supplied by this document.
