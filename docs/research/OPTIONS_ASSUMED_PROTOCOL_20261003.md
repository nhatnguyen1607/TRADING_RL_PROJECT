# OPTIONS_ASSUMED_STRICT_20261003 - frozen exploratory protocol

User authorization on 2026-10-03 permits a new assumption-based options experiment.
This supersedes the requirement for authenticated vendor delivery ONLY for this
new labeled experiment. Historical PIT reproduction, short-interest availability,
and vendor explanation of calendar anomalies remain unresolved. No 2025 evaluation.

Classification: EXISTS_BUT_PARTIAL extended. Reuse repaired quote aggregation,
CORE48 authentic Yahoo parser/technical features, FoldScaler, existing GRU agents,
canonical environment/accounting, fixed ensemble, outer score and paired bootstrap.
New files: training/repair/options_assumed.py and scripts/run_options_assumed.py.
Do not change the historical or CORE48 entrypoints, data, checkpoints or results.

## Inputs and time

Use frozen raw Yahoo SPY/SH/TLT responses and receipt hashes under
`data/v1_external_raw/phase4_2015_2025_attempt2/yahoo`, restricted to 2015 through
2022-12-29. Prices use AdjClose/Close adjustment; volume as provided. Retrieval
vintage is NOT historical revision provenance. Inventory the original raw options
CSV `data/external/spy_eod_total.csv`, retain quote timestamps, aggregate weighted
sums/counts, then discard quote dates outside the actual SPY calendar BEFORE
recomputing 20-observation z-scores. No synthetic equity bars or quotes.

Only volume put/call, ATM volume put/call and mean put-IV minus mean call-IV are
used (each trailing z20). Exclude short interest, bond/credit/options stress
composites and VIX. IV means count nonmissing quotes; ATM threshold abs distance
percentage <= .05. SPY calendar is the observed Yahoo calendar, not authenticated
exchange-calendar proof. Export all 13 missing/10 extra dates if confirmed.

Assume each quote-session aggregate completes at 23:00 New York, then embargo
until 00:00 of the NEXT observed SPY session. Decisions at 23:30 use strictly
previous-session options (no same-session quote), with backward carry at most
7 calendar days since the latest quote. Rolling dependencies are earlier valid
quote sessions, so their assumed completions precede the current completion.
Keep available_at_assumed and raw quote min/max separate from unknown vendor
availability. Exclude outside-calendar observations rather than shifting them.
Fail on internal nonfinite/stale gaps after leading warmup; no price forward-fill.
State for next-close execution already ends on the prior session; no extra shift
of market features. DST wall-clock arithmetic occurs before timezone localization.

## Locked comparison

One common dated panel; baseline policies see 48 core features, options experts
see those 48 plus 3 options features. All retain 4 account fields, L=30. Feature
subsets differ by the declared options intervention; price calendar, split,
fees, accounting and execution are identical for all six table rows.
Train through 2019-12-31, validation 2020-01-02 to 2021-07-27, evaluation
2021-07-28 to 2022-12-29. Save actual split counts. Fit scaler only on train;
save scaler and split in every fit. Every run is new; old checkpoint absence
is not a training blocker. No CORE48 results or checkpoints reused.

Seeds 11,22,33,44,55; 25 fresh fits: DQN, online-TD AC, SAC, options DQN,
options categorical PPO AC. 20 complete episodes each; teacher budget ZERO;
no early stopping. Resource-bound design, not historical 120-episode reproduction
or a convergence/compute-equivalence claim. This budget is fixed before pilot
and evaluation. Choose maximal canonical validation Sharpe each episode,
earliest tie; freeze all 25 selected checkpoints before opening evaluation.

GRU 1x64 with LayerNorm/shared and heads 64; 8 original discrete templates in
SPY/SH/TLT order exported exactly in CONFIG.json. Actor probabilities choose one
template, not a convex template mixture. AdamW 3e-4, weight decay 1e-4, gamma .995.
DQN replay20000/batch64/update4/Polyak .01, epsilon1 -> .03 decay .985.
AC online TD update4 plus terminal, entropy .002, imitation0. Options PPO4epochs,
minibatch128, clip.2, GAE.95, entropy.001, value coefficient.5. SAC replay50000,
batch128, every-step update, alpha.05 and Polyak.01. Exact agent code pinned by SHA.
No historical internal .28/.24 heuristic hedge: its excluded stress composites
have no equivalent in this reduced-feature experiment. This changes the options
branch definition and must be stated in the new table caption.

Every portfolio uses risky cap .70, per-asset delta .05, initial USD10000,
fee .001 times L1 risky-weight turnover; old holdings earn incoming return,
then rebalance/cost. No final new order. Fixed50/50 and OptionsEnsemble each use
exactly half of the corresponding seed's two executed expert streams. Outer
MetaOptions combines fixed baseline and OptionsEnsemble, prior20-row Sharpe
minus1.5 abs MDD minus.35 mean turnover, softmax temperature1, beta clip[0,.15].
Under5 rows scores zero => beta .15. Window MDD excludes initial unit equity
as in audited helper. Score uses canonical net returns (not legacy gross-cost).
No test blend sweep. All final weights respect delta .05.

## Recovery and inference

One process lock per fit/coordinator; immutable identity, best checkpoints and
epoch receipts. Only RESUME.pt is an explicitly mutable operational snapshot,
atomically replaced with current network/optimizer, replay, epsilon/step counters,
Python/NumPy/Torch RNG and completed epoch history. A technical interruption
repeats at most the unfinished epoch from the last snapshot; completed fits are
verified/reused, not retrained after observing evaluation. No performance retries.

Table: DQN, AC, SAC, Fixed50_50, OptionsEnsemble, MetaOptions. Per seed and mean
+/- sample std ddof1 for wealth, Sharpe, Sortino, negative MDD, mean L1 turnover,
total dollar cost. Canonical Sharpe/Sortino252, rf0, dispersion ddof0; Sortino std
of negative returns; MDD includes initial capital. Bootstrap paired Meta minus
fixed using same date indices across all seeds, block20, 2000 draws, RNG11.
Conditional fixed-policy uncertainty on one inspected market path, no selection
correction; seeds are not independent market histories. Preserve negative results.

Software tests, train-only one-epoch pilot, global selection lock, deterministic
checkpoint/log replay and protected artifact hashes precede final reporting.
New outputs under artifacts/options_assumed_20261003 only. Historical Table2 stays;
new six-row table may be proposed only after all 30 model/seed results complete.


## Pre-evaluation correctness amendment: strict smoothing

Synthetic counterexample found after initial fits started but BEFORE evaluation:
legacy clip-then-total-renormalize maps [.7,0,0] toward [.2,.25,.25] to
[.6066667,.0466667,.0466667], violating the .05 per-asset bound. Stop and preserve
the initial final_run namespace (7 completed fits plus partials at stop), marked
SUPERSEDED_BEFORE_EVALUATION; none enters the new table. No evaluation inspected.

The strict new namespace uses StrictDeltaEnv only in this new runner. Clip each
delta, apply decreases, then proportionally scale positive increments to remaining
risky capacity. Never renormalize previous holdings downward beyond their bound.
A1000-case property test plus exact corner case proves the tested constraints;
a separate historical-defect test retains the old behavior as evidence. All25
experts must be freshly trained under this same strict rule; old/CORE48 code stays
unchanged. Training budget, features, splits, validation selection and seeds unchanged.
