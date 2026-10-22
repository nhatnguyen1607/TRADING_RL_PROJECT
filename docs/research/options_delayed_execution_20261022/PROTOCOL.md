# DELAYED_EXECUTION: one fixed experiment

Parent4237cfb7f2b943e4ec8f9cf2d3a96beea1cd38c8. Existing verified next-close
SF transition is reused; this is not a new gate/configuration search.
DEVELOPMENT/EXPLORATORY; ASSUMED_AVAILABILITY; actual delivery/revision UNKNOWN.

Snapshot through close(t); decision t23:30 New York under the unchanged assumed
availability. Four experts requery checkpoints with their own private cash/units
marked at t. All actions, smoothing, branch proposals, lagged scores and beta are
fixed before reading close(t+1). Execute at actual next observed common-session
Close_SPY/SH/TLT from the frozen panel, not close(t) relabeled. Mark pretrade units
at those fill prices; solve self-financing post-fee target and charge0.10% actual
absolute trades. Carry the resulting units/cash into the next checkpoint query.
No return from t to t+1 is credited to newly purchased units.

Same five seeds11/22/33/44/55, two reset2020 folds125/128 sessions,10000capital,
templates/L30/train-only scaler/private-account feedback/riskycap.70/delta.05,
Meta cap.15/window20/min5/temperature1 and audited score formula. Same frozen
25-checkpoint registry; only20 constituent checkpoints are needed (DQN/AC/options
DQN/options PPO). No SAC comparator, retraining or changed checkpoint selection.
TRAIN2015-03-31..2019-12-31; validation2020-01-02..2021-07-27 inherited selection
dependence; no independent-test designation. Evaluate only2020H1/H2.

Original options features already use strictly earlier quote sessions. Retain
their timestamps, bounded known-age carry<=7days at fill, no new fill or quote
fabrication. Future/unknown/stale inputs block execution. Same calendar for both
comparators; no session removal. No2025 reads, new data, Word/Table2 edit or push.

Terminal rule fixed before outcomes: a signal from the penultimate session DOES
fill at the last session close, since its next price exists. A final-session
signal is queried using final holdings and recorded UNFILLED_NO_NEXT_SESSION_IN_FOLD
with null fill_date/fill_price_date and zero executed cost; no next-fold execution,
forced liquidation or fabricated fill. This differs from the older terminal
convention that cancelled the final executable rebalance. Report that difference
explicitly; do not describe any resulting terminal-cost difference as a new price
delay effect, because the older SF pipeline already used actual next-close fills.

Every filled row has signal_date, decision_date/time, fill_date, feature_asof,
options_feature_asof, fill_price_date, actual execution_prices, units, cash, trades,
cost and equity. Pending rows are separate; daily metrics exclude unfilled orders.

Before run: metamorphic tests change close(t+1) and feature(t+1) separately;
the former must change fill prices and P&L on an exposed book without changing
the t-signal, the latter cannot change that signal. Also test numeric drifted
holdings/fees, terminal handling, repeatability and absence of old-log reads.
Check all25 checkpoint hashes and train-only scaler; lock source/config before
one5seed x2fold rollout. No old action/target/beta is an input.

Output each seed/fold and equal-fold-within-seed mean +/- sample SD(ddof1), net
wealth, Sharpe, signed MDD, fees and other canonical metrics. Pair Meta minus
Fixed on identical days, shared-day moving-block bootstrap10/20/40,2000 draws,
RNG11,95%percentile CI per fold and equal-fold aggregate. Conditional fitted-path
inference only; no fresh policy on resampled markets or selection adjustment.
PASS requires all10rollouts, actual-price equality, accounting/date checks and
preserved hashes; otherwise FAIL/BLOCKED, no substitute data. Performance is
reported even if negative; no new parameters or subsequent candidate.
