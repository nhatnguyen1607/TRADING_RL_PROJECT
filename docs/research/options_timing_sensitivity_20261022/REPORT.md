# Single MetaCap0.15 timing sensitivity

**PASS_CLOCK_ONLY_EQUIVALENCE. DEVELOPMENT/EXPLORATORY; ASSUMED_AVAILABILITY.**
INDEPENDENT_TEST_BLOCKED; vendor delivery/revision UNKNOWN. Exactly one locked
timing intervention; no optimization, extra feature-lag variant, expert retraining,
new data,2025 opening, Word/Table2 edits or push.

## What changed and what this result means

The repaired incumbent already decides on snapshot close(t) and trades at the
following observed session's close. We deferred computation from t23:30 NY to
next-session09:35, with EOD availability assumed09:30, retaining that snapshot
and the same close fill. All48 equity features depend on current EOD OHLCV and
past rows. The3 options Z20 features already use a quote session strictly before
the equity cutoff. No fresher quote batch is introduced at09:35. Account inputs
remain marked at the last observed close, not intraday NAV. Scores use completed
private-book outcomes only. The effective information/fill mapping is unchanged.

Therefore this intervention is an **execution-decision clock sensitivity with
unchanged daily information**, not a full extra-session delay of feature values.
Zero economic differences were the structural expectation stated BEFORE execution
in PROTOCOL.md. Do not interpret them as robustness to later-than-assumed vendor
delivery, intraday prices, an extra session of signal staleness, historical PIT
certification or independent superiority. No second intervention was tried.

## Preflight and checkpoint compatibility

51 feature timings and1952 frozen-panel decisions checked; maximum quote age at
the delayed decision was6 calendar days,
limit7. Missing quotes retain an explicitly timestamped earlier batch; unknown
age, >7days, future inputs or nonfinite data block the entire run rather than
silently removing sessions. MISSINGNESS_CASES.csv covers all13 missing/10 extra
dates. Non-SPY quotes remain excluded before rolling; no prices/quotes fabricated.
Vendor reasons for those discrepancies remain UNKNOWN.

The train-only scaler was rechecked from1198 TRAIN rows through2019-12-31.
Validation/checkpoint selection was previously2020-01-02..2021-07-27; inherited
selection dependence remains. All25 expert checkpoint identities are preserved;
20 constituent checkpoints are queried (four experts per seed), while the five
SAC checkpoints are not constituents of these requested portfolios. Actual state
feature bytes/order/L30, private-account feedback, templates, reward/ledger/fill
contract are unchanged. Clock is not a network input: fresh training is not
required. No checkpoint trained under a different feature-value protocol is used.

## Results

Five seeds11/22/33/44/55; two reset2020 folds,125/128 sessions. Each mode is
queried afresh; no saved action/target/beta is an inference input. Seven books
(four experts plus Fixed/Options/Meta) per mode are logged. All70 paired books
match exactly in equity, cost, target and units; expert state hashes/actions and
ensemble beta also match. Original mode independently matches the old SF logs.
All140 saved logs pass accounting/clock/age checks.

Equal-fold averages within seed, then mean +/- sample SD(ddof1) across5seeds:

| model                       | final_wealth                | sharpe                | max_drawdown           | transaction_cost       |
|:----------------------------|:----------------------------|:----------------------|:-----------------------|:-----------------------|
| Fixed50_50                  | 10335.129564 +/- 176.921368 | 0.924031 +/- 0.522079 | -0.046224 +/- 0.013392 | 59.342458 +/- 9.497901 |
| MetaCap0.15                 | 10386.707855 +/- 163.115990 | 1.082278 +/- 0.447918 | -0.044029 +/- 0.013084 | 55.331689 +/- 8.774459 |
| MetaCap0.15_NextSession0935 | 10386.707855 +/- 163.115990 | 1.082278 +/- 0.447918 | -0.044029 +/- 0.013084 | 55.331689 +/- 8.774459 |

Separate-fold means (per-seed rows and SD also provided in CSVs):

|   fold | model                       |    final_wealth |      sharpe |   max_drawdown |   transaction_cost |
|-------:|:----------------------------|----------------:|------------:|---------------:|-------------------:|
|      0 | Fixed50_50                  | 10528.535688072 | 1.319703787 |   -0.054944534 |       61.544867762 |
|      0 | MetaCap0.15                 | 10606.238307271 | 1.472139899 |   -0.052651963 |       57.502093218 |
|      0 | MetaCap0.15_NextSession0935 | 10606.238307271 | 1.472139899 |   -0.052651963 |       57.502093218 |
|      1 | Fixed50_50                  | 10141.723439749 | 0.528357696 |   -0.037503505 |       57.140047868 |
|      1 | MetaCap0.15                 | 10167.177403106 | 0.692415563 |   -0.035405389 |       53.161285760 |
|      1 | MetaCap0.15_NextSession0935 | 10167.177403106 | 0.692415563 |   -0.035405389 |       53.161285760 |

Variant minus original MetaCap0.15 is exactly zero for every fold/seed/metric.
Paired bootstrap intervals for that contrast are [0,0] because the realized paths
are identical, not because the economic effect is known with zero uncertainty.
Variant-minus-Fixed retains the incumbent's observed development contrast.

No sessions were deleted or added: **calendar/sample-change component=0**;
**economic timing component=0** under this declared clock-only intervention.
Do not claim a signal-value lag experiment from these numbers.

The unchanged cost/performance selector returned `DEVELOPMENT_CANDIDATE_ONLY`:
{
  "status": "DEVELOPMENT_CANDIDATE_ONLY",
  "fold_checks": [
    {
      "fold": 0,
      "wealth": true,
      "sharpe": true,
      "drawdown": true
    },
    {
      "fold": 1,
      "wealth": true,
      "sharpe": true,
      "drawdown": true
    }
  ],
  "cost_checks": {
    "Fixed50_50": true,
    "MetaCap0.15": true
  },
  "independent_test": "BLOCKED"
}
This is the literal inherited economic gate outcome. It does not establish a new
candidate: the portfolio is identical to the existing incumbent. Technical PASS
and economic guard results are reported separately; no guard/threshold changed.

CI.csv reports shared-day moving-block bootstrap10/20/40,2000 draws,RNG11,
95%percentile intervals per fold and equal-fold aggregate. Five seeds share the
same market history; these are conditional realized-path intervals, not policy
reruns on resampled markets or correction for repeated development and selection.
No independent comparison against Fixed50/50 is established.

## Receipts and limitations

Protocol/code first committed bdaa9afd0d0b691c90e42dc6e819b1c2e43c1857; execution
commit `d20e32fae3e3a9455185fe8ff226f5d03419ea05`. CONFIG_LOCK.json SHA256
`2d20f33313c50552f672f6206164ab60bd3240419cf1d033e28839c76e8a3947` precedes OPEN.json.23 narrow tests PASS (8 new timing,
9 numeric SF,6 prior e2e). Policy execution runtime192.345678s;
preflight77.747676s, excluding editing/commit/report time.
Before/after protected hashes are in run/PROTECTED_HASHES.csv;373 historical
identities match, as do25 checkpoint identities. Model/data/source hashes are
locked. The prior closed-payload exclusions remain in effect; no mixed-year2025
market content was parsed for this experiment.

RERUN.ps1 runs the fixed software checks and writes a fresh output namespace.
FEATURE_TIMING.csv, TIMING_PREFLIGHT.csv, CHECKPOINT_LINEAGE.json, DAILY_TIMING.csv,
LOG_MANIFEST.csv and the per-seed/paired/CI files bind the claims to their inputs.
The assumed09:30 receipt clock is not vendor evidence; adjusted Yahoo prices are
retrieval-vintage data, not a certified historical revision archive. Stop here;
no other timing/cap/grid or independent-test claim is authorized by this result.
