# Gen3 explicit HOLD implementation and synthetic gate

VERDICT=GEN3_IMPLEMENTATION_READY_FOR_TRAINING (software readiness; research training remains unauthorized).
Starting/preregistration HEAD39dc2c2728f9c84e42fdb2116d61fcca9b27fb2f; original paper identity40da5866d145765e2d21c0c2dbfde036a1bc9fff unchanged. Frozen design/preregistration documents were not amended. Only Gen3 implementation/tests and implementation documentation changed. No real panel loader, research fold experiment, new strategy result or2025 access was used.

## Files and existing behavior audit

- training/v1/gen3_hold_dqn.py: isolated HoldPortfolioEnv, HoldDQNAgent, greedy_decision, HoldConfig, existing Gen2 training adapter composition, pure future-plan enumeration and isolated registry.
- scripts/run_gen3_hold_dqn.py: synthetic-only --dry-run, intentionally no research training stage.
- tests/v1/test_gen3_hold_dqn.py: T01-T30 plus property, terminal, checkpoint, observation, G0, action-reset and dry-run tests.
- This implementation audit and appended TASK_STATUS/DECISION_LOG entries.

Existing implementation was inspected before extension. Causal execution/state/accounting, Gen2 shaping, dimension-generic DQN/replay and fixed G0 are reused (EXISTS_AND_VERIFIED). Preregistered HOLD changes from NEW_AND_JUSTIFIED to IMPLEMENTED_PRETRAINING_VERIFIED. No parallel accounting or optimizer implementation was created. Historical/Gen2 classes and model files remain byte unchanged.

Exact old path: models/dqn_net.py:DQN.forward -> agents/dqn_agent.py:DQNAgent.act -> training/v1/environment.py:CausalPortfolioEnv._target_weights -> envs/trading_env.py:MultiAssetTradingEnv._smooth_target_weights -> training/v1/accounting.py:transition -> CausalPortfolioEnv.step reward/account update -> agents/dqn_agent.py:store_transition/train_step. Gen2 DQNTrainingAdapter.step subtracts the frozen gap shaping from returned replay reward while preserving base ledger/info. Existing expert fitting calls act/store_transition/train_step; it is not invoked in this task.

Targets0..7 remain the originalfloat32 cash/SPY/SH/TLT/mixed absolute templates. Smoothing clips component movement to.08, clips nonnegative weights, rescales risky sum above.70 and converts tofloat32. Canonical transition first earns gross return with old holdings over cutoff->next-close, then charges .001*L1(target-held); executed target becomes next state's holdings. Reward retains existing log return, downside, turnover and drawdown terms/clipping.

## HOLD/state/clock implementation

HoldPortfolioEnv inherits the original environment. Its action space is Discrete(9), but portfolios remains the original8 static targets; HOLD is never inserted as a static template. _target_weights resolves scalar8 by copying current internal weights before time advancement and marks that action. _smooth_target_weights returns an exact internal copy only for the current HOLD request. Every subsequent trade clears the flag and delegates original mapping/smoothing. reset clears the flag and separate action log. No future price, old raw target or previous episode state is used.

The wrapper step delegates the entire canonical step unchanged and records action_index/action_count/hold flag/cutoff/execution/cancellation in separate action_rows. It does not add/change canonical ledger columns. This prevents static-target inference from confusing cash or coincident target holdings with actual chosen action8. State remains current cash/SPY/SH/TLT appended to original features, same observation precision. Exact HOLD uses internal holdings, not rounded observation reconstruction.

For HOLD, q=u=w, turnover/cost/P exactly0. Normal market PnL, net equity, peak/drawdown and base reward still update. Terminal cancellation remains the existing universal rule; all9 terminal choices have identical accounting/reward. HOLD does not force G0 to hold: existing fixed50/50 combination may move with the frozen AC stream. The simulator still carries target allocation weights rather than passive-drifting security quantities; this inherited limitation was not changed.

## Agent, reward, configuration and checkpoint identity

HoldDQNAgent fixes action_dim9 and the same GRU/default hyperparameters. Only final advantage weight/bias shapes differ from8-output DQN. Inherited train_step, optimizer, target update, discount, replay sampling/format, loss and epsilon decay are untouched. greedy_decision calculates best_trade by first-index argmax on0..7 and exact A=Q_best_trade-Q_8. A>0 chooses trade, A<=0 chooses8. Exact cross-set ties HOLD; trade ties preserve first index. No tolerance, hurdle, bonus or parameter search. DoubleDQN's existing target argmax tie behavior is unchanged as preregistered.

Exploration retains random.random/epsilon and uniform random.randrange(action_dim), now1/9 per action instead of1/8. Validated action8 is serialized as integer and survives replay/pickle/tensor gather/loss. Q diagnostic vectors have exactly9 entries, not8. Strict state_dict loading rejects8-output checkpoints; no partial-transfer API was added.

HoldConfig accepts only fold0..4 and V3_PRIMARY/V3_HOLD_ONLY. Mapping is immutable {0:.001,1:.0005,2:.001,3:.001,4:.0005}; HOLD_ONLY is exactly0 and candidate_eligible=False. No selector or performance argument exists. Both modes reuse the exact Gen2 DQNTrainingAdapter/P/replay_reward implementation; no new reward math or inference penalty. Future registry config records9 actions,index8,mode,lambda/inherited identity,100 epochs, design/preregistration/data/scaler/inherited-selection hashes and canonical accounting. Reserved identity overrides and unsafe paths fail. No writes to Phase5/Gen2/historical namespaces. Existing semantic keys require explicit verified reuse/failure review.

## Synthetic gate and regression evidence

Final full suite:95 PASS =37 Gen3 tests +58 existing V1/Gen2 tests. T01-T30 explicitly cover the requested matrix. Additional coverage:518 deterministic portfolios x2 cache modes (1,036 HOLD transitions), exact terminal behavior for9 actions, checkpoint incompatibility/9-output serialization, observational holdings distinction, G0 executed-stream integration, trade-after-HOLD flag reset, and dry-run optimizer/data-access prohibition. Property inputs include cash, cap/boundary allocations, uneven allocations, near-zero weights andfloat32 representations. Tests compare full original-action canonical ledgers exactly, not only selected output fields.

Manual accounting fixture covers positive, negative, mixed market movement and all-cash; verifies equity from old weights and canonical base reward. No-lookahead fixture changes t+1 onward prices while fixing history/current holdings; observation,Q inputs/advantage and HOLD raw/executed targets remain identical, while subsequent PnL differs as expected. Seed-repeat test includes one real optimizer update on manufactured arrays only; it is a software fixture, not a research epoch or research dataset fit. DoubleDQN fixture explicitly selects action8 online, gathers target action8 and checks Bellman values. Dueling hooks compare V+A-mean over9.

Relevant hard-coded8 search found only preserved Gen2 action diagnostics and old regression fixtures. Those correctly stay8. Gen3 uses ACTION_COUNT9; HOLD_ACTION_INDEX8 is a semantic index/trade partition, never a modulo/remap. No AC or MetaGate edits. Existing lockbox tests plus Gen3 reject2025 environments and even explicit lockbox opt-in; no accepted Gen3 allow_lockbox=True route.

Evidence under artifacts/upgrade_v1/gen3_hold_dqn/synthetic_gate_20260919/: software_tests_final.log, DRY_RUN.json and SOFTWARE_GATE_RECEIPT.json. Dry run uses generated2010 constants,48 synthetic features,30x52 state and1x9 output, then enumerates exactly50 primary+50 diagnostic=100 future fits. Optimizer steps0; no dataset loading, metrics, checkpoint selection or research epochs. Registry tests use temporary synthetic roots and mocked Git cleanliness only; they are not research registrations.

## Scope and remaining risks

Research orchestration/fit execution is intentionally not exposed: CLI supports --dry-run only. A separately authorized training task must connect HoldDQNAgent and training_adapter to fixed100-epoch orchestration, verify inherited source identities, freeze manifest and preserve control/retry/report governance. Do not call the old hard-coded DQNAgent construction in fit_expert as if it provided Gen3 behavior ties. This implementation provides the validated Gen3 components; it does not claim a research fit or final candidate exists.

No gains in Sharpe/return/cost/DD have been measured for Gen3. HOLD can delay exits or collapse into cash; partial observability and previously inspected2020-2024 remain limitations. All future development is POST_PHASE5/post-Gen2 exploratory evidence, not independent confirmation. Readiness is solely software/synthetic.2025 remains CLOSED/access0. No push.
