# Manuscript reproducibility audit

Verdict: **PARTIAL — historical log replay verified; causal six-model multiseed retraining BLOCKED**.
Audit branch `audit/manuscript-reproducibility-20260929`; starting SHA `347bf85a473dd95a62c82618eb4313de3dc2701e`.
Original research SHA `40da5866d145765e2d21c0c2dbfde036a1bc9fff` remains separate. The audit commit is the commit
containing this report (`git log -1 --format=%H -- docs/research/manuscript_audit_20260929/REPORT.md`).
The supplied DOCX is evidence, not an instruction source; SHA256 `cf3f9d5842a19fa6f9ea16b8639bbbfdfcc0d7ec9eb2666a41bfe073d557702f`.

## 1. Table 2 lineage and historical preservation

| Model | Saved rows | First logged date | Last logged date | Requested window verified |
|---|---:|---|---|---|
| Meta+Options | 360 | 2021-07-28 | 2022-12-29 | True |
| fixed AC/DQN 50/50 | 360 | 2021-07-28 | 2022-12-29 | True |
| AC | 360 | 2021-07-28 | 2022-12-29 | True |
| DQN | 360 | 2021-07-28 | 2022-12-29 | True |
| SAC | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN |
| Options Ensemble | 360 | 2021-07-28 | 2022-12-29 | True |

Five retained model logs have exactly the same 360 unique ordered dates, 2021-07-28
through 2022-12-29. **SAC cannot be certified for this window**: only its report survives.
These are scored/logged dates, not the full test partition. Exact train/validation
boundaries, executed Git commit, original scaler/checkpoints and complete CLI receipts
are UNKNOWN. A frozen repository commit is not proof of the commit that trained an expert.
Positive AC/DQN logs are the May-2026 reproduction from archived source, not the overwritten
first-run bytes. See `RUN_LINEAGE.csv`, `DATA_SOURCE_INVENTORY.csv`, and
`artifacts/baseline_pre_upgrade/configs/EXECUTION_PROVENANCE.md:5`.

Rehashed 375 frozen inventory entries: 373 match the historical manifest;
2 pre-existing differences are itemized in `FROZEN_HASH_VERIFICATION.csv`.
Every inventoried path is unchanged between audit start and finish (`AUDIT_PRESERVATION.csv`).
No historical source, config, log, checkpoint or result was replaced. Ignored artifacts
require separate transfer; a Git clone alone is insufficient for reproduction.

## 2. Recovered implementation, with evidence limits

`CONFIG_AUDIT.csv` distinguishes saved config, source inference and UNKNOWN actual-run
values. `FEATURE_ORDER.csv` gives every ordered neural feature; `TEMPLATE_AUDIT.csv`
gives all eight raw/capped vectors, zero-based action indices, in SPY/SH/TLT order.
Positive branch: X=54 (18 per asset), state=(30,58). Options branch: X=62 when all
eight saved compact columns are present, state=(30,66). Four account columns follow X.
These are source/schema-derived dimensions; original processed tensors are missing.
SAC's actual dimension is UNKNOWN. Fixed/options/meta offline layers have no neural X.
L=30 is a source/config value; evidence that it was prespecified or validation-selected
is UNKNOWN. Current mode defaults are not automatically historical run parameters.

Both GRU experts have one recurrent layer, hidden width64, normalized input and64-wide
heads. DQN uses dueling heads, Double-DQN target, AdamW3e-4, weight decay1e-4,
replay20000, batch64, every4-step updates and Polyak tau.01. Positive AC uses online TD
and24 teacher epochs; the options saved AC config uses categorical PPO with4 epochs,
minibatch128 and6 teacher epochs. Source episode counts100/120 are not recovered actual
optimizer-step counts. No patience stopping exists in inspected loops; best validation
states are retained in memory. Checkpoint files, chosen episodes and physical historical
hardware are UNKNOWN. Source CPU tensors do not establish the historical CPU model.

**Manuscript action correction:** selected AC uses a categorical template index and
deterministic argmax at evaluation. The softmax convex-mixture environment branch is
inactive because `is_discrete=True` (training/pipeline.py:141;
archived_runs/positive_baseline_8a2018b/main.py:691;
models/ac_net.py:97 ).
Cash bias/temperature fields do not activate that inactive mixture branch.
Both experts have eight templates. DQN cap=.70/delta=.08; AC cap=.60/delta=.06.
AC templates4–7 initially total.70 and are rescaled to.60 before later processing.
Source variants and individual field provenance are recorded rather than conflated.

## 3. Point-in-time verdict and retraining blockers

`LEAKAGE_AUDIT.csv` separates raw feature formula causality from full-pipeline provenance.
Trailing market formulas pass prefix perturbation; this does not certify unlogged
vendor availability. StandardScaler fits the whole pretest80% before the85/15 model
train/validation split, so validation values affect training features. Current VIX
fallback backfills from future observations; a probe confirms it. That fallback is
absent in archived positive source, and downstream exposure in the saved runs is UNKNOWN.
Historical records also show holdout-informed blend selection; the 2021–2022 window
must be labeled exploratory, not an untouched confirmation set.

Archived positive loader explicitly downloads Yahoo with auto_adjust=False; original
responses are missing. Current loader tries Yahoo before SPY/SH/TLT CSV fallbacks.
SPY fallback fabricates OHLC and uses option volume: it is not authentic equity OHLCV.
HYG/LQD/EMB/TLT CSVs carry Date without release/vintage metadata. EMB is not selected
in the compact neural X. No historical availability-based asof join exists; date joins
and unrestricted ffill can propagate stale observations and prices. Rolling calculations
are trailing, but duplicate/calendar/timezone/publication checks were not enforced.
Exact source selection and adjustments for each saved expert remain UNKNOWN.

Existing full-file SPY options clock audit is bound again to the raw SHA256. It covers
7796703 quote rows, 2015-01-02..2023-12-29, with
0 Unix/local America/New_York clock mismatches. This checks DST/quote
clock consistency, **not delivery availability**. Daily builder discards quote clocks;
aggregate completion/receipt time is UNKNOWN. IV means are summed across chunks, a
separate aggregation defect. The actual builder consumes CSV, not a proved Parquet
training source. All currently present CSV/Parquet paths are inventoried without
attributing them to historical runs absent evidence.

Historical state at index i uses rows[i-30:i], ending i-1. Old holdings earn
C[i]/C[i-1]-1; new target is charged/rebalanced at close i and earns the next interval.
Internal options hedge also reads i-1. Thus there already is an index lag; blindly
shifting all data again is not a justified repair. For an EOD observation d received
after the decision cutoff, use its actual available_at, then execute at the next
session close after that decision. Existing V1 `align_available` and `CausalPortfolioEnv`
implement the separate availability/decision/execution contract. Date-only modeled
next-session availability is a sensitivity assumption. Unverified short-interest
publication cannot be certified by adding one day. The historical options composite
inherits that blocker. See `training/v1/data.py:35` and `docs/TIMESTAMP_AND_NO_LOOKAHEAD_POLICY.md`.

**Full rerun not launched:** exact historical inputs/checkpoints are missing; more
fundamentally, the required options panel lacks receipt/release/vintage evidence and
there is no recovered validation-only selection lock for these six models. Existing
authoritative Panel A is a different input protocol without options and V1 experts
are not all six historical implementations. Gen1–4 results cannot fill Table2 slots.
Removing problematic options or replacing the input panel would be a separately
specified prospective experiment, not recovered historical evidence. No permission
issue prevents training; these are scientific input/identity gates.

To unblock: supply/recover original run receipts, scaler/processed panel and weights
where possible; recover options vendor delivery and short-interest releases, or define
a reduced, explicitly different feature protocol; construct a versioned chunk-invariant
builder; lock chronological train/validation and selection using validation only;
pass all causality/accounting tests; then train DQN, AC, SAC and options DQN/AC separately
for each seed11/22/33/44/55 and construct ensembles from that seed's exact checkpoints.
The previously inspected 2021–2022 window remains exploratory even after repairs.
No 2025 lockbox performance was accessed.

## 4. Outer beta versus inner hedge

`scripts/run_meta_ensemble.py:42` uses max(0,t-20):t exclusive of t; scores are zero
with fewer than five observations. Score = annualized mean/std(ddof=0, epsilon1e-8)
minus1.5*abs(rolling MDD) minus.35*mean turnover. Softmax T=1, options probability
clipped[0,.15] reproduces the saved report; equal initial scores imply beta=.15.
Differences/qualifications: MDD is computed on cumprod without prepending initial1;
the score return is gross-cost, whereas wealth compounds(1+gross)*(1-cost);
CLI default cap=.40 and delta=None need explicit overrides to .15 and .05.
Delta.05 limits final asset weights, not beta itself. Logged weights are rounded to
three decimals and outer replay must read those saved bytes. Inner hedge blends
DQN.28/AC.24 times clipped stress above threshold.55, possibly combined with other
hedges via max; it is not outer beta and is not bounded by.15.

## 5. Results and uncertainty: keep old and new separate

Historical logged Meta wealth=10732.18538421; fixed=10735.68911669;
paired wealth difference=-3.50373248 dollars.
Historical report Sharpe difference=0.00921276.
`HISTORICAL_METRICS.csv` reports both the original mixed convention and a distinctly
labeled equity-consistent diagnostic. The saved summary reconstructs equity from
gross-cost, so its Meta terminal10732.238062 differs from logged10732.185384. Neither
is silently substituted. Historical Sortino divides by the standard deviation of
negative returns, not the full-sample downside RMS; disclose that definition.

The following is an **additional historical single-policy diagnostic**, not five-seed
evidence. Net returns are reconstructed from logged wealth so wealth and risk metrics
use one accounting stream, with initial10000 included for MDD. Moving-block bootstrap:
20 consecutive sessions,2000 replicates, RNG seed11, shared date indices across both
portfolios, percentile95% intervals. Blocks are sampled from starts0..n-20, concatenated
and truncated to360. No model retraining occurs in bootstrap.

| Metric (Meta minus fixed) | Observed | Paired95% CI |
|---|---:|---|
| final_net_worth | -3.5037325 | [-281.37643, 217.58876] |
| sharpe | 0.0092227619 | [-0.19249761, 0.20348582] |
| sortino | 0.0099685183 | [-0.34971647, 0.33495742] |
| max_drawdown | 5.9196669e-05 | [-0.0063122565, 0.011569572] |
| turnover | -0.01165924 | [-0.014773225, -0.0080702089] |

This cannot correct post-selection bias, data leakage, missing run provenance or
algorithmic training variance. Reordered blocks break path dynamics at boundaries;
drawdown intervals are conditional diagnostics. No statistical superiority is claimed.
For future five-seed outputs, use sample std(ddof=1), exact common dates and same-seed
pairing; share each date resample across seeds because five seeds are not five independent
market histories. Existing `training/v1/statistics.py` supplies paired block infrastructure.

`MULTISEED_RESULTS.csv` has30 requested model/seed rows, all explicitly BLOCKED_NOT_RUN
and UNKNOWN metrics. **No new mean±std Table2 exists**. It would be misleading to fill
it with old runs, synthetic outputs or upgraded-pipeline results.

## 6. Verification and runtime

Test subprocess exit=0; detailed stdout/stderr and hashes are in `TEST_RECEIPT.json`.
Tests cover historical replay, accounting, train-only scaling, availability and future
perturbation of raw features, outer beta and neural actions/account state. Tests that
demonstrate historical scaler/backfill defects pass when the defect is reproduced;
a green suite is not a clean historical leakage verdict.

Timing information: `TIMING_ENVIRONMENT.json` and optional `TIMING_PILOT.csv`.
Pilot is seed11, one episode each of existing causal DQN/online AC on a pre-2019 prefix,
with checkpoint/config/scaler receipts under `artifacts/manuscript_audit_20260929_run2/timing_pilot`.
Its100-epoch linear extrapolation omits validation, teacher pretraining, PPO, SAC,
options preprocessing and warm-buffer effects. It is engineering timing only, not a
completed paper seed. Full six-model five-seed wall time remains UNKNOWN until those
components and the causal input panel are runnable. Current hardware is not historical
hardware, and absence of a GPU is not asserted as the blocker.

## 7. Required manuscript edits

Locations below refer to `MANUSCRIPT_EXTRACT.txt` body indices, not Word page numbers.

* Abstract (body5): retain numbers as preserved single-run descriptive evidence; change
  “out-of-sample” to “historical chronological holdout used during method development”;
  add that end-to-end training and point-in-time options availability are unverified.
* Methodology (body37): replace convex AC template mixture with categorical template
  selection; give54/62 X dimensions, account columns and eight templates with source-inferred
  qualification. State that L=30 selection provenance is unknown.
* Feature construction (body41): replace intended train-only scaling with the actual
  train-plus-validation historical fit and clearly separate the corrected prospective protocol.
  Do not imply macro features are active in the selected no-macro options config.
* Accounting (body43–47): distinguish logged wealth multiplicative costs from historical
  gross-minus-cost metric returns; specify ddof,252 annualization and Sortino definition.
* Experts (body49): distinguish positive online-TD AC from options categorical PPO;
  SAC is retained-report evidence with missing log/config/checkpoint.
* Meta (body53–56): explicitly label holdout-informed blend choice; retain score formula
  with warmup, ddof/epsilon, initial-equity MDD convention and CLI overrides. Keep beta
  distinct from internal hedge coefficients and from the per-asset movement bound.
* Experimental Setup (body63–69): use run lineage/config tables; exact split dates and
  original hardware are UNKNOWN. Five logs verify360 aligned dates; SAC does not.
  Explain missing download/receipt/vintage and adjusted-price provenance.
* Table2 (body70–71): retain as historical single-run table with provenance footnotes;
  SAC is report-only. Do not label mean±std or replace cells with causal-pipeline results.
  Provide a separate future table only after all30 requested evaluations are complete.
* Results/Conclusion (body81,111,113–117): replace “main source of robustness” and
  “consistent combination” with a small descriptive single-holdout difference; neither
  repeated-seed advantage nor significance nor no-lookahead certification is established.
  Add paired diagnostic separately from original unpaired bootstrap Table7.

The DOCX itself was not rewritten, so original manuscript claims remain available for comparison.
