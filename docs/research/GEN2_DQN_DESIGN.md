# Generation 2 DQN design ? design only

Status: GEN2_PREREGISTRATION_READY; experiments NOT_STARTED. Starting HEAD 5b034c2ddb995560e555ad3e62515b3104dd29a1, branch research/adaptive-meta-upgrade-v1. ORIGINAL_RESEARCH_HEAD_SHA=40da5866d145765e2d21c0c2dbfde036a1bc9fff remains immutable. No implementation or training is authorized by this document. Companion: GEN2_DQN_PREREGISTRATION.md.

## CURRENT_DQN_EXECUTION_SEMANTICS

The active Phase-5 expert path is training/v1/metagate_pipeline.py:prefix_expert -> training/v1/experts.py:fit_expert -> agents/dqn_agent.py:DQNAgent and training/v1/environment.py:CausalPortfolioEnv. It is NOT the separate single-asset TradingEnv class or the legacy same-row MultiAssetTradingEnv.step reward.

CausalPortfolioEnv.__init__ sets is_discrete=True and inherits MultiAssetTradingEnv._build_portfolios from envs/trading_env.py. Eight absolute desired risky-weight templates, ordered [SPY,SH,TLT]:

| Index | SPY | SH | TLT | Residual cash |
|---|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 1 |
| 1 | .70 | 0 | 0 | .30 |
| 2 | 0 | .70 | 0 | .30 |
| 3 | 0 | 0 | .70 | .30 |
| 4 | .45 | 0 | .25 | .30 |
| 5 | .20 | .25 | .25 | .30 |
| 6 | 0 | .40 | .30 | .30 |
| 7 | .30 | .20 | .20 | .30 |

These are categorical indices, not ordered exposure magnitudes or transition commands. CausalPortfolioEnv._target_weights maps the scalar to its absolute template and deliberately bypasses legacy macro/vol-target helpers. There is no explicit hold-current-weights action. Cash index0 is a request to move to cash, not a universal no-op. Repeating an action holds weights only after its desired template has been reached; during smoothing it continues reallocation. Changing indices can be economically small or large irrespective of index distance.

For holdings w and proposal q, inherited _smooth_target_weights computes u=w+clip(q-w,-.08,.08), clips each component to[0,1], rescales if sum(u)>.70, then casts float32. Thus .08 is the pre-rescaling component step clip, not a universal post-rescale movement bound. Preserve exact arithmetic, casts and cap in future implementation. Risky holdings sum<=.70; cash is residual, no short/leverage change. Allocation may change once per observed daily session. Terminal order is cancelled and old holdings retained because no future scored interval remains.

CausalPortfolioEnv._get_obs exposes the last30 market rows plus current [cash_weight,SPY_weight,SH_weight,TLT_weight] tiled across those rows. Phase5 DQN uses48 technical columns, hence30x52 input. It does not expose the previous unsmoothed proposal or action. Repeating today's account state is not a historical action sequence. A GRU over this observation does not make an unobserved previous proposal identifiable. reset initializes all cash. The accounting stores target fractions as holdings without an additional market-drift reweighting step; preserve this convention.

CausalPortfolioEnv.step observes through cutoff t, chooses q_t, executes smoothed u_t at next session close t+1. Old holdings w_t earn the t-to-t+1 price return; the arriving order changes next exposure. training/v1/accounting.py:transition defines:

- gross = w_t dot asset_return[t,t+1]
- tau_t = L1(u_t-w_t), risky assets only (no extra cash leg, no one-half factor)
- cost_fraction = .001*tau_t
- next_value = value*(1+gross)*(1-cost_fraction)
- net_return = next_value/value-1
- cost_dollars = value*(1+gross)*cost_fraction.

Reward is explicitly defined in CausalPortfolioEnv.step:

r_base = clip(100*(log1p(net_return) - .10*abs(min(net_return,0)) - .005*tau_t - .003*drawdown), -5,5).

YES: costs are already inside net_return. In addition, realized turnover is already penalized explicitly with coefficient .005. Increasing this same term is not a distinct structural target-change intervention. DQNAgent.train_step uses Double-DQN bootstrap, target network, SmoothL1Loss, gradient clip1 and AdamW; fit_expert places the environment scalar reward in replay. Exploration is epsilon-greedy at each session; epsilon decays once per episode. Greedy evaluation sets epsilon0. No new policy architecture is proposed.

## Existing ideas and diagnosis

Transaction costs, realized-turnover penalties, execution smoothing and categorical allocation templates are EXISTS_AND_VERIFIED. Target-index distance is rejected. A previous-raw-target L1 penalty is not directly Markov in the unchanged observation because previous proposal is not visible and distinct proposals can produce the same smoothed holdings. Adding target memory as a new feature/state coordinate would exceed this minimal scope. Replay-only memory would not fix policy observability.

Phase5 DQN has mean return about-1.78%, daily turnover9.88%, cost$245.68/$10000, compared with AC-1.10%,0.90%,$22.57. These are already-inspected motivation, not proof of causality: weak signal, exploration/training dynamics and discretization can also contribute. A categorical policy can jump between distant targets and alternate before reaching them; smoothing limits realized movement but leaves oversized intended reallocations. We cannot infer that all target changes are unnecessary from these summaries.

## Minimal intervention and refined hypothesis

Classification NEW_AND_JUSTIFIED: regularize the excess intended reallocation that cannot be executed in one step, rather than add another realized-cost penalty. This is the closest observable state-action formulation within unchanged architecture/features/action dimensions. It refines the initial target-change hypothesis: reducing distant, unexecuted exposure intentions may improve DQN net quality. It is NOT a literal penalty on q_t-q_(t-1), and does not directly detect every oscillation or action switch.

Let q_t be the existing raw template, w_t existing pre-action holdings, u_t the exact existing smoothed target. For nonterminal decisions:

D_t = sum_j abs(q_t,j - w_t,j)
T_t = sum_j abs(u_t,j - w_t,j)
P_t = max(0,D_t-T_t).

P_t=0 for terminal cancelled orders. Inputs are known at decision time; u_t depends only on current holdings/proposal, not next price. Use float64 differences on the same values used by the existing environment; retain u_t's existing float32 cast. Clip only the gap's tiny negative numerical residual with max(0,...). Risky-asset L1 only, no cash coordinate. Log D,T,P separately. P is an unexecuted-target-gap regularizer, not dollars or extra turnover. Range0<=P<=1.4 up to template floating-point tolerance.

Training-only replay reward:

r_train,t = r_base,t - 100*lambda_change*P_t.

The base reward is already clipped; subtract afterwards with NO second clipping. At lambda0 take the exact original path. Store r_train in replay for existing Double-DQN target y=r_train+gamma*(1-done)*Q_target(s_next,argmax Q_policy(s_next)). The Huber regression, architecture, optimizers and target update are unchanged. Do not add a constant action penalty to Huber loss outside the TD target: it would have no useful gradient through a sampled discrete action. The future implementation belongs in a Gen2-only training adapter, not an altered shared environment reward.

Validation/test action selection remains existing greedy argmax Q with epsilon0; do not subtract the regularizer again at inference. All ledgers, equity, cost and reported returns retain original unshaped definitions. Log shaped rewards/penalties separately in the Gen2 namespace. Terminal structural penalty zero preserves cancelled-order semantics. Evaluation may log P descriptively but never reports it as a cash cost.

## Non-redundancy and limitations

Counterexample using valid holdings w=(.35,0,.35): q1=(.70,0,0) and q4=(.45,0,.25) both smooth to approximately(.43,0,.27), giving identical current transition, gross return, turnover .16 and transaction costs. Yet D1=.70,D4=.20, so P1=.54,P4=.04 (float32 tolerance). A function solely of realized turnover/cost cannot distinguish them. The regularizer therefore is not mathematically redundant with the existing reward terms. It changes preference among intentions with the same immediate execution, rather than taxing that execution twice.

This is reward shaping, not potential-based policy-invariant shaping; it intentionally changes the optimization problem. It can discourage useful large reallocations or entry from cash, and may merely delay risk-taking. Close/reachable targets receive zero extra penalty; valid large moves may be penalized repeatedly until reached. Do not call it a proven switching-noise cure. These limitations must be tested with net returns, exposure/activity diagnostics, drawdown and classical baselines. If tests show P equals a scalar turnover penalty for all supported state/actions or requires future data/new hidden state, STOP for design review before training; do not silently replace this formulation.

## Frozen implementation envelope

Preserve GRU64 dueling Double-DQN,48 technical features and4 existing account values; gamma.995, lr.0003, AdamW weight_decay.0001, replay20000, batch64, train_every4, epsilon1.0->floor.03 with per-epoch factor.985, target tau.01, gradient clip1. Fixed100 chronological epochs, final epoch checkpoint, no epoch selection or train+validation refit. Same state scaling fitted on each training prefix only, same data and evaluation clock. AC architecture, parameters and weights remain frozen. No MetaGate, new risk penalty, action dimension, indicator, network or dataset.

## Required tests before any training

1. Mathematical P tests: zero/reachable target, cash entry/exit, capped/rescaled paths, repeated target, same-execution/different-P counterexample, terminal cancellation, finite/nonnegative P and bounds.
2. Zero-lambda equivalence: exact seeded actions, replay rewards/TD targets, losses, network tensors and unshaped ledger versus untouched V1 on a deterministic synthetic trajectory; avoid a vacuous metric-only test. Use identical environment/interpreter/RNG streams and no extra RNG draws.
3. Accounting identity: fees, turnover, multiplicative equity and legacy clipping unchanged for identical action sequences, irrespective of lambda. No P enters cost_dollars/net_return.
4. Deterministic seeds: same state/action/config gives same P and shaped reward; same fixed seed gives repeatable short synthetic optimizer trace.
5. No-lookahead: perturb future prices/features; current P unchanged. Fit scaler only on train. Cancellation handled from known episode boundary.
6. Registry isolation: Gen2 cannot register/write into Phase5 roots; completed keys immutable; base expert imports verified and separately labeled; shared prediction materialization precedes parallel ensemble jobs.
7. Lockbox: reject2025 at data loader/environment/metrics boundaries; no Gen2 CLI/API opt-in or allow_lockbox=True. Synthetic rejection tests only, no actual2025 metrics.
8. Adapter sign/scale: larger P reduces replay reward by exactly100*lambda*deltaP; no double inference subtraction or second clipping. Ensure no additional observation/action dimension.

These tests are requirements for the future implementation. No model or unit-test scaffolding was added and no tests involving optimization were run in this design task. Existing lockbox/accounting tests remain intact.
