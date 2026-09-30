# Prospective pipeline repair — CORE48_REPAIR_20260929

Verdict: **PASS_WITH_LIMITATIONS** for the new core experiment:15 fresh completed
fits,25 verified evaluation logs,5 training seeds. Historical exact reproduction
and options-inclusive causal experiments remain **BLOCKED**. No historical result
is certified or replaced. Delivery commit: `git log -1 --format=%H -- docs/research/prospective_repair_20260930/REPAIR_REPORT.md`.

Execution code: `60af8a3cea610795a76d573cc61df63e0b559767`.
Options-only follow-up: `e8d465ea1224c173668516527310cccd899cb5ce` (35 tests,9 detected mutants).
Core functions/files are unchanged: `CORE_IMPLEMENTATION_EQUIVALENCE.json`.
Branch: `repair/prospective-paper-pipeline-20260929`, starting from
`859ea40b5e37bfc845617bdb766eb7a2b2fbc9e7`.
Original research code remains `40da5866d145765e2d21c0c2dbfde036a1bc9fff`.
This is a separate prospective implementation with exploratory retrospective evaluation.
It is not a recovered historical training run or a certified point-in-time options result.

## Evidence boundaries

1. Historical Table 2 remains in `docs/research/manuscript_audit_20260929` and the
   immutable baseline archive. Five saved logs have the same 360 sessions,
   2021-07-28–2022-12-29; original SAC log/checkpoint lineage is missing. The historical
   30 `BLOCKED_NOT_RUN` records remain unchanged. No CORE48/V1/Gen1–4 value fills them.
2. CORE48 reconstructs 48 trailing market features from frozen authentic raw Yahoo
   SPY/SH/TLT responses, trains new DQN/online-TD AC/discrete SAC, and builds fixed
   and historical adaptive **core** ensembles from the corresponding seed's pair.
   VIX/options/credit/macro/short-interest are excluded. HistoricalAdaptiveCore is
   not Meta+Options. Exclusion and the equalized .70 allocation cap are explicit
   changes to the experiment, not improvements retrospectively attributed to Table 2.
3. Options-inclusive experiments and untouched confirmatory evaluation remain
   blocked/not opened. `BLOCKED_EXPERIMENTS.csv` itemizes requirements. The 2025
   strategy lockbox remains closed; source inventory date-range metadata is not
   evaluation of that period.

## Defect → repair → test → status → limits

| Confirmed issue | New implementation / evidence | Detecting test | Status and limits |
|---|---|---|---|
| Historical scaler includes validation | Split before `FoldScaler.fit`; saved per-run scaler and split, hashes checked at load | train-only future mutation; invalid split/schema | Repaired for CORE48; historical scaler identity remains UNKNOWN |
| VIX fallback uses future backfill | CORE48 never invokes fallback; exposes 16 trailing technical features per asset, without VIX | no-backfill/prefix; injected backfill is detected | Excluded feature family, not an assertion that old loader was repaired in place |
| Chunk-dependent IV means | New `training/repair/data.py:build_options`: sums plus nonmissing counts across all chunks | fixture chunks1/2/7/500000; real source500000 vs137111 | Numerical aggregation repaired; original options delivery UNKNOWN |
| Quote dates confused with publication | Preserve quote min/max UTC, check New York date, separate source receipt and current build time | unknown timezone, delayed receipt, prefix probes | Unknown availability fails closed; arbitrary one-day lag is not used |
| Rolling options use late earlier quote-days | Retain source receipts; derived availability=max of all20 required receipts; unknown/warmup/nonfinite rows ineligible | delayed/missing dependency test and old-rule mutant | Repaired adapter; assumes negligible processing latency; actual historical panel completion UNKNOWN |
| Joins fill future/stale values | Backward as-of on actual availability,7-day release tolerance,10-day observation-age bound; NaN release invalidates previous value | as-of early/late/stale/missing; release-backfill mutant | Adapter tested; excluded sources do not enter CORE48 |
| Duplicate/missing market rows | Unique increasing observed asset calendars must match; no execution-price fill; only leading feature warmup dropped | duplicate/unordered/nonfinite tests; calendar manifests | Observed Yahoo calendar; no independently authenticated exchange calendar |
| Blind additional feature lag | State ends at decision session d, executes at next observed close; old holdings earn the arriving return | state endpoint and first-step zero gross return; extra-lag/accounting mutants | Close-event execution assumption; intraday fill clock/liquidity UNKNOWN |
| AC described as convex mixture | Explicit categorical template actions, argmax evaluation; eight ordered SPY/SH/TLT templates | exact vectors/actions and categorical argmax | AC_TD only in CORE48; categorical PPO software test is separate |
| Unrecorded checkpoint selection |20 epochs, validation Sharpe each epoch, earliest tie, full selected network/optimizer saved | checkpoint round trip; immutable run registry | Fixed budget, no convergence claim; no resume from replay buffer |
| Outer beta defaults obscure actual settings | Explicit window20/T1/cap.15 and final per-asset delta.05 in future options adapter | warmup/cap/future and actual portfolio-delta tests | Adapter disabled in CORE48; separate from inner .28/.24 stress hedge |
| Mismatched seeds or test-driven blends | Fifteen fresh fits, same-seed pairs, .5 fixed blend, global hash lock before test opening | registry/provenance validation and final receipts | Known360-session window is exploratory despite new selection discipline |
| Inconsistent returns/cost metrics | One canonical equity ledger, fees.001 times L1 target turnover; both risk metrics and wealth from net equity returns | accounting/legacy replay tests; target-return mutant | Preserves constant-weight research approximation; no spread/slippage/market-impact claims |
| Unpaired/overstated uncertainty | Sample std ddof1; paired date blocks shared across seeds | existing statistics tests, final output verification | Seeds are training replicates on one market path; no selection-bias correction |

Historical source and cached artifacts deliberately remain unchanged. The supported
new command is `python -m scripts.run_prospective_repair`; legacy entrypoints remain
available for evidence/replay and do not acquire the new protocol merely because
repair tests pass.

The final options panel has2010 quote-days versus2013 observed SPY sessions over
2015-01-01 through 2022-12-29:13 missing SPY sessions and10 extra quote dates, with no
duplicate/weekend quote-day rows. Exact dates are in OPTIONS_CALENDAR_AUDIT.json.
This independently repeats the earlier calendar discrepancy on the repaired output.
Vendor clarification of quote/reference-day semantics and gaps is required before
an options protocol can be locked; receipt timestamps alone do not resolve it.
No missing price or option observation is fabricated.

## Data, clocks and configuration

`SOURCE_MANIFEST_SUPPLEMENT.csv` expands the excluded local CSV/Parquet ranges from
the same-hash baseline inventory. It supplements, rather than mutates, the frozen
run `SOURCE_MANIFEST.csv`. `FEATURE_TIMELINE.csv` describes every ordered feature's
observation, assumed availability, decision and execution. `CONFIG_AUDIT.csv`
contains the locked config plus source locations; authoritative serialized arrays
and exact float32 template values remain in the run's `CONFIG.json`.

Authentic snapshots have retrieval receipts from September 2026. OHLC is adjusted
by AdjClose/Close; volume is left as supplied. This is retrieval-vintage data, not a
historical revision archive. The simulation assumes daily aggregates available by
23:00 America/New_York, decides at23:30, then executes at the next observed session's
closing price event. Actual delivery, intraday fill timestamp and early-close auction
time are UNKNOWN. The later cutoff does not establish historical vendor provenance.
No synthetic equity OHLC is constructed from options and no fallback is called Yahoo.

The rebuilt panel has1953 rows, 2015-03-31–2022-12-29:1198 train,395 validation,
360 exploratory evaluation. Train ends2019-12-31; validation2020-01-02–2021-07-27.
StandardScaler fits1198 training rows only. Each state is `(30,52)`:
48 market features followed by cash and three current weights. L=30 is prespecified
in the new protocol, not retrospectively claimed as the historical selection rule.

All primary models use GRU1×64, LayerNorm and64-wide heads, eight templates,
risky cap.70, delta.08, capital$10000 and fee.10%. DQN and AC defaults are source
bound by the execution SHA. DQN replay20000/batch64/update every4; SAC twinQ
replay50000/batch128/update everytransition; both Polyak tau.01. AdamW lr.0003,
decay.0001, gamma.995. AC uses online TD every4 transitions; no teacher. Categorical
PPO4epochs/minibatch128 is exercised only as software support, not a reported fit.
Each primary fit has20×1168=23360 train transitions and20 validation evaluations.
No early stopping or test-based hyperparameter/blend/checkpoint selection occurs.
Equal episode counts do not imply matched optimization steps or compute budgets.
DQN retains substantial training exploration after20 episodes; convergence or
compute-normalized algorithm superiority is not claimed.
Python/NumPy/Torch/environment seeds are11,22,33,44,55; deterministic Torch settings
and one thread per worker are recorded. Exact action/library order is exported.

Outer options beta uses at most20 completed observations strictly before t,
annualized Sharpe minus1.5×abs(MDD) minus.35×mean turnover; softmaxT1 then clip[0,.15].
Under five observations scores are zero, hence beta=.15, not0. Its helper computes
window MDD on cumprod without initial1; this convention is disclosed. The repaired
adapter uses canonical net returns rather than historical gross-minus-cost score
returns. Final asset delta.05 does not cap beta changes. Inner historical stress hedge
coefficients.28(DQN)/.24(AC), threshold.55, are separate and absent in CORE48.

## Verification and runtime

Same execution SHA software gate:34/34 tests PASS,12.742s inside unittest,
21.22s gate including process/import overhead. Historical defect-reproduction probes
are in `tests.v1.test_manuscript_audit`; repaired-contract tests are in
`tests.repair.test_protocol`. Eight in-memory fault injections each triggered one
expected assertion failure and no test error. This demonstrates detection of those
specific regressions; it is not a proof against every possible leakage path.

Real-input prefix probe multiplies raw future OHLCV/adjusted-close observations
from2020 onward in memory. All features through2019 and train scaler snapshots are
unchanged;122 earlier actions from pilot DQN/AC also match exactly. Raw files stay
unchanged. This is an engineering causality test, not performance evidence.

The production-sized options build yields2010 quote-days through2022-12-29 in
20.713s at chunks500000. Changing chunks to137111 produces maximum numeric
difference4.55e-13, within declared1e-10 tolerance. Zero rows have proven availability;
no options trades are generated. Current processing time is not historical publication.

TRAIN-only pilot: one1168-transition epoch each, seed11: DQN8.465s, AC8.089s,
SAC189.979s. No validation/test or protocol change based on pilot. These pilot
checkpoints are separate from research checkpoints. Hardware: i7-12700H,
14 physical/20 logical cores,16,869,548,032 bytes RAM, Windows11, Python3.13.5,
Torch2.9.1 CPU; four workers, one Torch/OMP/MKL thread per worker. Original historical
hardware remains UNKNOWN. The initial coordinator disappeared before evaluation with5 completed fits and4 partial attempts. Exact termination cause/time is UNKNOWN. Completed fits are preserved; partial directories are relocated with byte hashes to the recovery archive and restarted from the same seeds/config, without looking at test performance. Recovery uses at most4 workers, records its own FINISH.json, and is guarded by a detached supervisor. Report active recovery wall time separately from the overnight interruption and pilot. No discarded attempt is treated as a model result.

The options-only follow-up passed35/35 tests at its own committed SHA (12.915s software gate). Nine deliberate software regressions each caused the expected assertion failure, including the newly found rolling-receipt dependency error. The final production builder ran in18.545s (chunk500000) and18.762s (137111), again2010 days,0 eligible, maximum numeric difference4.55e-13. These receipts supersede the earlier builder timing for the final implementation, without overwriting either output.


Actual recovery plus evaluation wall time: **3873.202s
(64.55min)**, from `artifacts\prospective_repair\core48_20260930\recovery_20260930T2338Z\FINISH.json`. This phase
reuses5 completed fits and completes10 remaining fits. It excludes the original
interrupted coordinator's unrecorded final duration and the separate pilot;
do not treat the overnight calendar gap as computation time. Per-fit measured
durations, selected epochs and hashes are in FIT_LINEAGE.csv. All25 logs contain
360 shared sessions. The initially interrupted attempts remain preserved.

## Final committed-source verification

Integrated repair and independent verifier commit: `074ba6d358c46a3eea34c9a1de8669528281b42d`.
The final software gate passes 35 tests in 9.323 seconds including overhead;
see `evidence/software_final/SOFTWARE_GATE.json`. `VERIFICATION_RECEIPT.json`
records all 15 checkpoint/action/equity replays, 25 recomputed logs, 360 common
sessions, validation selection, same-seed pairing, optimizer/config/scaler lineage,
and all 373 preserved hashes. The older intermediate verification remains in
artifacts but is not the final committed-source receipt. Training remains tied to
60af8a3, rather than being relabeled with this later verification commit.

## Results and inference

All15 fits completed before the global lock; opening and completion receipts
are copied under evidence. An independent verifier replayed all15 selected
checkpoints and recomputed metrics from25 logs, checked exact common dates,
same-seed pairing, sample std, optimizer counts and373 historical hashes.

| Model | Final wealth USD | Sharpe | Sortino | MDD fraction | Mean L1 risky-weight turnover |
|---|---:|---:|---:|---:|---:|
| DQN | 8925.50 ± 523.40 | -0.91068 ± 0.45844 | -1.32154 ± 0.67384 | -0.16109 ± 0.03225 | 0.12260 ± 0.02091 |
| AC_TD | 9214.89 ± 365.05 | -1.03637 ± 0.21967 | -1.28649 ± 0.60375 | -0.10949 ± 0.05833 | 0.01519 ± 0.02508 |
| SAC | 9434.44 ± 793.51 | -0.66337 ± 1.10246 | -0.74867 ± 1.33812 | -0.11245 ± 0.04042 | 0.10851 ± 0.00923 |
| Fixed50_50 | 9095.57 ± 437.23 | -1.01882 ± 0.41423 | -1.53376 ± 0.64666 | -0.12401 ± 0.04201 | 0.06483 ± 0.00777 |
| HistoricalAdaptiveCore | 8826.37 ± 736.05 | -1.27330 ± 0.61101 | -1.89084 ± 0.89307 | -0.15028 ± 0.07391 | 0.07644 ± 0.01286 |

| Metric: AdaptiveCore minus Fixed | Mean paired difference | Paired 95% interval |
|---|---:|---:|
| final_wealth | -269.20273 | [-437.2851, -131.08008] |
| sharpe | -0.25448263 | [-0.48386086, -0.093389251] |
| sortino | -0.35707544 | [-0.68090791, -0.1292923] |
| max_drawdown | -0.026267333 | [-0.037611604, -0.0066929996] |
| turnover | 0.011609589 | [0.0052654888, 0.017625422] | Each completed model uses exactly
the same360 dated ledger rows. Metrics: final wealth, Sharpe, historical-convention
Sortino (std of negative returns), MDD including initial equity, mean L1 risky-weight turnover. Sharpe/Sortino use252 annualization,zero risk-free rate,
population dispersion(ddof0); zero dispersion returns metric0 by the retained convention.
MDD is negative; a positive paired MDD difference means a shallower drawdown.

Paired contrast is HistoricalAdaptiveCore minus Fixed50_50, not Meta+Options.
Moving-block bootstrap samples contiguous20-session blocks,2000 replicates,RNG11,
shared date indices for both policies and all five seeds, percentile95% intervals.
No retraining inside bootstrap. Blocks disrupt path dependence at boundaries;
intervals are conditional on trained policies and one observed period, with no
post-selection correction. Five seeds are not five independent market histories.
No general superiority or statistical significance claim follows automatically.

## Manuscript changes

See `MANUSCRIPT_REPLACEMENTS.md` for ready-to-use replacements tied to the old
DOCX extract body indices. Keep historical Table2 descriptive and separate; add a
new CORE48 table only with actual completed results. Do not use new SAC results to
repair missing historical SAC evidence. Do not attribute no-lookahead certification,
untouched out-of-sample status or options benefit to this reduced-feature experiment.

## Reproduction and remaining inputs

Use `docs/research/PROSPECTIVE_REPAIR_RERUN.ps1` with a new output directory.
Source must be committed and clean; prepare/fit/evaluation require matching SHA,
config/data/scaler hashes and a passing same-SHA test receipt. Do not overwrite a
completed run. Checkpoints/logs/source data under ignored artifacts/data are not
distributed by Git; transfer their manifests plus exact hashed files separately.

Required for options: authenticated vendor/source identity, actual delivery clocks
(including complete daily feed and revisions), publication/vintage history for
short-interest fields, and matching causal panel coverage. Quote clock alone is
insufficient. Required for exact historical reproduction: original processed input,
scaler, checkpoint, complete run command/config/seed/split receipts and SAC trade log.
GPU absence is not asserted as a blocker; this prospective run uses CPU.


## Commands and artifact transfer

Paths in receipts are relative to the repository root unless absolute.
The reference execution environment is Windows/Anaconda; cross-platform bitwise
identity was not tested. See RERUN.ps1 and ARTIFACT_TRANSFER_MANIFEST.csv.
Git stores code, manifests, CSV summaries and receipts; ignored checkpoints,
trade logs, raw sources and panels require separate transfer.


## Outcome: NEGATIVE_RESULT

Every model's mean final wealth is below the initial USD 10,000. The adaptive core
ends at USD 8,826.37 +/- 736.05, compared with fixed 50/50 at USD 9,095.57 +/- 437.23
(sample standard deviations over five training seeds). Its paired wealth difference
is -269.20 USD (conditional 95% interval [-437.29, -131.08]); Sharpe difference is
-0.25448, mean risky-weight turnover increases by 0.01161, and mean total costs
increase by USD 35.15. These results do not support promoting the adaptive core.
The intervals describe this previously inspected period and fixed fitted policies;
there is no untouched confirmation or Meta+Options inference. No retuning follows
this negative result. The resource-bound 20-episode budget also limits conclusions
about convergence and relative algorithm quality.
