# Generation 2 implementation and synthetic pretraining gate

VERDICT=GEN2_IMPLEMENTATION_READY_FOR_TRAINING (software/mathematical readiness only). No research training, fold evaluation or new performance inspection occurred. Preregistered design remains unchanged. Baseline implementation SHA e827c9851265eb9c54ce791f36d768c1ad8f5206. All outputs of this audit are synthetic and reside under artifacts/upgrade_v1/gen2_dqn/synthetic_gate_20260912/.

## Exact smoothing and analytical gate

Source: envs/trading_env.py:MultiAssetTradingEnv._build_portfolios, lines346-371; _smooth_target_weights, lines483-490. Call site: training/v1/environment.py:CausalPortfolioEnv.step, lines82-108; current reward starts line99. Observation is _get_obs, line61. No legacy source was modified.

For raw categorical target q and held risky weights w:

v = clip(w + clip(q-w, -.08, .08), 0,1)
u = float32(v * min(1,.70/sum(v)))

For sum(v)=0 the scaling factor is1. Terminal cancelled orders instead set u=w exactly. Cash=1-sum(u); there is no separate cash trade leg. Component step clipping is followed by proportional cap rescaling, not Euclidean simplex projection. No fixed beta exists. Without cap rescaling, component effective beta_j=min(1,.08/abs(q_j-w_j)) for nonzero differences, generally different across assets and states. Rescaling couples coordinates and can alter their post-clip movement. Classification: CLIPPED/PROJECTED NONLINEAR MAPPING.

If smoothing were u=w+beta(q-w),0<beta<=1, then D=||q-w||1, T=beta D, P=(1-beta)D=((1-beta)/beta)T. For beta=0,T=0 and division is undefined; beta=1 yields P=0. This derivation is correct but does not characterize the existing implementation with fixed scalar beta.

Actual counterexample: w=(.35,0,.35), action1 q=(.70,0,0), action4 q=(.45,0,.25). Both execute the same float32 u approximately(.43,0,.27), T=.16 and identical realized fee/base transition. P differs .54 vs .04. This disproves redundancy with any function solely of the current realized turnover, not only linear proportionality. Classification NON_REDUNDANT_REGULARIZER. Statistical correlation is not the test of mathematical identity.

## Broad deterministic synthetic test

1,202 holdings:680 nonnegative .05-grid triples summing<=.70,512 seeded Dirichlet holdings (four components, risky first3 scaled .70), and10 explicit edge/template/counterexample states. Eight existing actions each:9,616 cases. Synthetic seed42, no market input. Compute raw distanceD, exact executed turnoverT, P=max(0,D-T), existing scaled turnover penalty .5T and exact log-fee contribution -100log(1-.001T).

- corr(P,T)=0.3467909948563349.
- Through-origin fitted proportional multiplier k=2.1624296014670947; max |P-kT|=0.8940112983570098.
- P/T range0..7.750001676380984 where T>1e-7. This threshold excludes float32-only near-zero movement; full D,T,P values remain recorded.
- Component clipping active98.5856905%; proportional cap rescaling active6.6659734%.
- |P-kT|>1e-6 in99.8232113% of cases. This is deviation from the fitted proportional relation, distinct from the two nonlinear-operation frequencies above.

These are frequencies under the specified structural sample, not empirical trading frequencies. Full cases: structural_cases.csv; receipt: STRUCTURAL_AUDIT.json. There is no support for general/almost-always fixed proportionality on this broad sample, and the exact counterexample establishes meaningful distinction.

## Reward scale

Existing reward is clip[100*(log(1+net)-.10*abs(min(net,0))-.005T-.003DD),-5,5]. Net already incorporates actual fee .001T. Thus realized turnover multiplier AFTER100 is .5, not .005. Fee contribution before outer clipping is100log(1-.001T), not simply its coefficient. The existing reward also contains downside and drawdown terms.

New lambdaA=.0005/lambdaB=.001 give replay multipliers .05/.10. r_train=r_base-100lambdaP after base clipping, no second clip. No penalty at inference and no new cash fee. Full decomposition for small/medium/large/cash/rotation cases with uniform synthetic asset shocks -1%,0,+1% is in reward_scale.csv. Market contribution is100log(1+gross); log fee is additive to it exactly. Downside and DD evaluated from the synthetic net transition are also logged separately, so the effect of fees on those terms is not falsely attributed solely to the log-fee term.

Flat-price representative magnitudes:

| Case | T | P | existing turnover | log fee | A | B | B/turnover | B/log fee |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small reachable | .02 | 0 | .01 | .002000 | 0 | 0 | 0 | 0 |
| medium | .16 | .04 | .08 | .016001 | .002 | .004 | .05 | .25 |
| large | .16 | .54 | .08 | .016001 | .027 | .054 | .675 | 3.375 |
| cash entry | .08 | .62 | .04 | .008000 | .031 | .062 | 1.55 | 7.750 |
| rotation | .16 | 1.24 | .08 | .016001 | .062 | .124 | 1.55 | 7.749 |

Scale classification COMPARABLE relative to existing structural turnover penalty, sometimes dominant relative to the fee component alone. It is NOT uniformly small. Synthetic maxima A=.062,B=.124 reward units, below theoretical .07/.14 bounds in preregistration. The preregistration already explicitly used100lambda and post-base-clip placement; no objective unit/scale error is found. Preserve both lambda values. The intervention may discourage useful entry/rotation; that remains the declared hypothesis risk, not permission to rescale before a poor result.

## Terminal and zero-lambda checks

Cancelled terminal orders cannot affect exposure, turnover or fees in the scored episode; charging an intent penalty there would introduce an action preference without economic consequence. Synthetic test uses nonzero holdings(.3,.2,.1) and all8 terminal actions: same reward, same preserved holdings, zero turnover/fee/P. done removes the DQN bootstrap. This establishes no immediate terminal action loophole; it does not claim to remove all finite-horizon learning effects already present in V1.

Zero-lambda test runs identical seeded short synthetic fixtures with actual GRU DQN, replay sampling and several optimizer updates. Exact actions, states, replay tuples/rewards, loss sequence, policy network tensors and serialized canonical rows match the untouched V1 path; repeating the adapted trace matches again. This is a software test, not100-epoch research training. Nonzero-lambda fixed-action trajectories retain byte-identical base ledgers/fees, with only returned replay reward changed.

## Implementation

training/v1/gen2_dqn.py adds target_gap, replay_reward, DQNTrainingAdapter, fit_dqn and isolated create_run. Existing environment, DQN network/optimizer, accounting and Phase5 runner are unchanged. Adapter delegates base execution, retains base info/rows, writes separate shaping diagnostics and changes only the reward supplied to replay. inference_environment returns the original environment; explicit training=False also returns base reward unchanged. fit_dqn is DQN-only and requires100 epochs/batch64/update4; it delegates to existing fixed-prefix fit_expert. It was NOT invoked for real data. No research fold runner or search was launched.

The Gen2 registry constrains keys to one safe component under the fixed Gen2 namespace, rejects escapes/Phase5 destinations, validates chronological development bounds and requires dataset/scaler/design/preregistration hashes. It records version/lambda/definition/reward placement/accounting and inherits Git/config hashes and immutable completion handling. No allow_lockbox=True option is exposed. Imported frozen AC provenance and a future experiment coordinator must obey the original preregistration; this task creates neither AC imports nor research fits.

## Validation selection audit ? no amendment

Primary metric: median paired validation Sharpe delta over all10 seeds. Feasible candidates must reduce median turnover AND dollar cost, have positive paired Sharpe delta, and median absolute-DD deterioration<=.01. Best feasible delta defines a tie band of.02; prefer smaller lambda, then lexical ID. A and B have unique lambdas, so this completely determines ties. Turnover is a feasibility gate, NOT an extra tie-break overriding smaller lambda. There is no unspecified turnover tie: do not silently substitute lower turnover for the registered lambda priority. Duplicate same-lambda candidate IDs are outside the fixed two-candidate set.

If neither candidate is feasible, flag NO_FEASIBLE_CANDIDATE and retain only the registered deterministic diagnostic choice; it is ineligible for overall success. Do not choose on outer results. No ambiguity requiring a preregistration amendment was found. Both original design/preregistration files remain byte-unchanged.

## Required software gate mapping

All14 requirements PASS, covered by six new test methods plus existing regression tests:

| Requirement | Evidence |
|---|---|
| formula / nonnegativity / reward sign / eight actions | test_formula_nonnegative_sign_and_action_coverage; broad structural receipt |
| lambda0 / action selection / replay-loss inputs / deterministic seed | test_zero_lambda_optimizer_and_seed_equivalence |
| no inference penalty / accounting / transaction costs | test_accounting_cost_and_inference_unchanged |
| no-lookahead / 2025 protection | test_no_lookahead_and_lockbox; existing guards |
| registry / namespace isolation | test_registry_namespace_and_immutability |
| terminal behavior | test_terminal_all_actions_no_loophole |

50 total V1 tests pass, including6 new methods. No real dataset loader, performance metric or research checkpoint was used for the new tests. No new Sharpe/return outcome was inspected. Synthetic artifacts are under Gen2 only. Phase5 outputs/conclusions remain unchanged.

PREREGISTRATION_AMENDMENT=NONE. RECOMMENDED_ALTERNATIVE=NOT_APPLICABLE. GEN2_RESEARCH_TRAINING_STARTED=NO. FINAL_LOCKBOX_2025=CLOSED; strategy_metric_access_count=0. Software gate GO_FOR_GEN2_TRAINING, but this task explicitly stops before research training. No push.
