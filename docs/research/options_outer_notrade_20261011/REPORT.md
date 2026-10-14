# Outer no-trade study — resumed and evaluated2026-10-14

**NO_CANDIDATE / INDEPENDENT_TEST_BLOCKED. Technical PASS_WITH_LIMITATIONS.**

The single preregistered no-trade rule failed the unchanged development acceptance gate. No candidate evaluation on2021–2022 was run, and no alternative rule or threshold was tried.

Branch research/options-outer-notrade-20261011, parent25e5e99f5aa695c66872846d28d5a30fbf1a41ec. Source/preregistration commit d334345f472a8be579e82e89253e34102297308b; opening after CONFIG_LOCK and spec hash. Final handoff commit is given separately. Directory date identifies the interrupted start. Exactly one candidate, no retraining, no cap/grid changes. Reused25 NEW self-financing checkpoints from the previous study, not the older25 legacy-ledger checkpoints. All five expert types were re-queried with private-book feedback; the candidate uses independent branch streams, not old actions/beta/targets as inputs.

## Development results

Two2020 folds,125/128 sessions, seeds11/22/33/44/55. Each fold starts10000 USD. Average metrics over folds within seed, then mean +/- sample SD(ddof1) across five seeds; not one continuous yearly book. Fees0.10%, same prices, calendars, scaler, checkpoints and self-financing ledger.

| model               | final_wealth                | sharpe                | sortino               | max_drawdown           | turnover              | transaction_cost       |
|:--------------------|:----------------------------|:----------------------|:----------------------|:-----------------------|:----------------------|:-----------------------|
| Fixed50_50          | 10335.129564 +/- 176.921368 | 0.924031 +/- 0.522079 | 1.311556 +/- 0.627707 | -0.046224 +/- 0.013392 | 0.046266 +/- 0.007471 | 59.342458 +/- 9.497901 |
| MetaCap0.15         | 10386.707855 +/- 163.115990 | 1.082278 +/- 0.447918 | 1.536579 +/- 0.557344 | -0.044029 +/- 0.013084 | 0.043047 +/- 0.006874 | 55.331689 +/- 8.774459 |
| Constant15          | 10380.509157 +/- 177.247117 | 1.061899 +/- 0.487095 | 1.507338 +/- 0.625450 | -0.044078 +/- 0.012952 | 0.041756 +/- 0.006068 | 53.655738 +/- 7.704295 |
| OptionsEnsemble     | 10593.744708 +/- 309.169536 | 1.329794 +/- 0.457038 | 1.848889 +/- 0.761458 | -0.042096 +/- 0.016021 | 0.046925 +/- 0.004290 | 60.953778 +/- 5.028729 |
| CostBreakEvenHold15 | 10288.045529 +/- 197.417022 | 0.783012 +/- 0.510412 | 0.988429 +/- 0.671425 | -0.041141 +/- 0.019347 | 0.011595 +/- 0.005731 | 14.748220 +/- 7.348543 |

Unchanged original gate receipt (incumbent costs from THIS run):

```json
{
  "status": "NO_CANDIDATE",
  "fold_checks": [
    {
      "fold": 0,
      "wealth": false,
      "sharpe": false,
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
```

PER_FOLD_SEED.csv and PER_SEED.csv preserve unrounded metrics. PAIRED_FOLD_SEED/PER_SEED compare against all four incumbents. Mean paired differences:

| comparator      |   final_wealth |    sharpe |   sortino |   max_drawdown |   turnover |   transaction_cost |
|:----------------|---------------:|----------:|----------:|---------------:|-----------:|-------------------:|
| Constant15      |       -92.4636 | -0.278887 | -0.51891  |    0.00293727  | -0.0301609 |           -38.9075 |
| Fixed50_50      |       -47.084  | -0.141019 | -0.323128 |    0.00508349  | -0.0346711 |           -44.5942 |
| MetaCap0.15     |       -98.6623 | -0.299266 | -0.54815  |    0.00288814  | -0.0314523 |           -40.5835 |
| OptionsEnsemble |      -305.699  | -0.546783 | -0.860461 |    0.000955919 | -0.03533   |           -46.2056 |

CI.csv has paired moving-block percentile95% intervals, blocks10/20/40,2000 draws, RNG11, shared sampled dates across all seeds/models within each fold. Conditional on fitted policies and realized development paths; no re-query on bootstrap histories, no selection adjustment, no independent-market interpretation of five seeds. Do not infer superiority from positive point estimates or selected intervals.

## Accounting diagnosis, not causal attribution

Mean Options-minus-Fixed compounded gross wealth 261.255382652 USD; Options-minus-Meta 213.625017901. Mean Meta net wealth 10386.707855188, gross 10443.390637042, compounded fee drag 56.682781854, dollar fees 55.331689489. Gross compounds observed gross returns on fee-affected holdings; it is NOT a counterfactual zero-fee strategy.

Daily gross Options-minus-Meta return is decomposed exactly as (previous Options executed exposure - previous Meta raw proposal)*asset_return, plus (previous Meta raw - previous Meta smoothed target)*asset_return, plus (previous Meta target - previous Meta actual exposure)*asset_return. Initial prior proposals are zero. These are same-path accounting terms: the first contains mixture and different private-branch history, not an isolated causal beta effect. Average sums: mixing/exposure 0.020072701822, smoothing 0.000039170884, account residual -6.9920189762e-18. Raw daily sums are not compounded dollar attribution. DIAGNOSTIC_DAILY.csv asserts the daily identity.

Beta changes average 29.1 days/fold, cap hits 102.5, outer smoothing active 1.5. Replacing today's beta by yesterday's while holding the SAME current cash/units, branch proposals and fill prices gives L1 order-vector difference 3214.522021876 USD, signed total-traded-notional difference 964.120903872 USD, signed fee difference 0.964120904 USD. L1 order difference is NOT additional turnover: buy/sell netting can cancel. The arithmetic change in dollar cost is much smaller than the gross exposure gap; neither identifies a causal full-path explanation.

At the observed fill, mean 118.8/126.5 days could retain units within the inherited cap/movement checks. Same-day fees on feasible nonterminal days sum to 53.360669203 USD on average; these are NOT guaranteed multi-day savings, because subsequent holdings/actions differ. Full feasibility dates and per-seed/fold values are exported.

Options gross advantage is not uniform: two2020 seed/fold cases are negative against Fixed (seed44/fold0 and seed33/fold1). Seed11/fold0 contributes a particularly large positive gap. All cases remain in means; no seed selection.

## New execution path and verification

One cost break-even hysteresis mechanism: past20 mean asset returns, one-session benefit, exact zero-price-move fee preview, no tuned multiplier. Warmup follows incumbent for5 completed rows. HOLD retains cash/units and last executed beta label; it does not rebalance to the last target. A precommitted next-close risk check can force the already fixed target; no fill-price beta or benefit recomputation. This is an idealized conditional-close execution assumption, not demonstrated broker execution. Beta cap bounds the proposal coefficient/commitment label, not identifiable attribution of drifted holdings. Terminal no-order drift exception is retained for every comparator.

All ten fold/seed checkpoint paths were regenerated twice; four incumbents match frozen logs exactly in equity, costs, beta, target and units. Candidate repeats exactly. Saved-log verifier reconstructs cash/units, fees, smoothing, score lag, forecast, hysteresis and risk override. Seed44 included in both folds. Saved candidate days checked: 1265.72 tests PASS plus6 narrow repeats after an additional movement-bound assertion. Tests cover numerical true-hold versus target rebalancing, costs from drifted holdings, benefit threshold, warmup,20-window lag, memory, future-prefix mutation, unavailable quote, cap/movement risk fallback, terminal exception and unchanged gate adapter.

Execution counts:

|   fold |   seed |   sessions |   hold_requests |   risk_overrides |     cost |   traded_dollars |   BENEFIT_GT_FEE |   HOLD |   RISK_OVERRIDE |   TERMINAL |   WARMUP |
|-------:|-------:|-----------:|----------------:|-----------------:|---------:|-----------------:|-----------------:|-------:|----------------:|-----------:|---------:|
|      0 |     11 |        125 |             110 |                0 | 10.772   |         10772    |               10 |    109 |               0 |          1 |        5 |
|      0 |     22 |        125 |             105 |                0 | 13.6485  |         13648.5  |               15 |    104 |               0 |          1 |        5 |
|      0 |     33 |        125 |             119 |                0 |  3.80476 |          3804.76 |                1 |    118 |               0 |          1 |        5 |
|      0 |     44 |        125 |              98 |                0 | 21.5641  |         21564.1  |               22 |     97 |               0 |          1 |        5 |
|      0 |     55 |        125 |              95 |                7 | 28.3014  |         28301.4  |               25 |     87 |               7 |          1 |        5 |
|      1 |     11 |        128 |             115 |                0 |  9.70248 |          9702.48 |                8 |    114 |               0 |          1 |        5 |
|      1 |     22 |        128 |             118 |                0 |  6.97484 |          6974.84 |                5 |    117 |               0 |          1 |        5 |
|      1 |     33 |        128 |             112 |                0 | 13.1464  |         13146.4  |               11 |    111 |               0 |          1 |        5 |
|      1 |     44 |        128 |             110 |                0 | 16.7029  |         16702.9  |               13 |    109 |               0 |          1 |        5 |
|      1 |     55 |        128 |              95 |                7 | 22.8649  |         22864.9  |               28 |     87 |               7 |          1 |        5 |

Runtime: completed diagnostic 36.119s; candidate runner including hashes, double checkpoint inference and bootstrap 177.692s; independent saved verifier 18.936s. No training/pilot needed. Earlier diagnostic programming failure (list abs conversion) and synthetic discontinuous-price test fixture were fixed before registration; they produced no candidate market outcomes. No post-opening policy change.

Protected hashes: original373 MATCH;25 frozen self-financing checkpoint hashes MATCH; 3193 inherited protected paths MATCH, including prior outputs/checkpoints/CORE48 evidence. CHECKPOINT_LINEAGE.csv, CONFIG_LOCK.json, LOG_MANIFEST.csv and OUTPUT_MANIFEST.json bind inputs/code/results. Historical Table2 and Word unchanged; no push, no2025 opening.

## Limits and handoff

Both2020 development folds were already used in checkpoint validation;2021–2022 was already studied. No clean out-of-fold or independent confirmation. Vendor delivery/revision and research entitlement remain UNKNOWN. Prior-session assumed23:00 New York completion/next-session eligibility,23:30 decision, following-close execution and<=7-day quote-age contract remains unchanged. Retrieval-vintage adjusted prices are not a historical PIT archive.

HOLDOUT_AUDIT.md and METADATA_RECEIPT.json audit the unchanged41-file data inventory and prior hashed coverage evidence without opening2025. Raw options known through2023-12-29;2023 selection and2024 broader development prevent relabeling either untouched. Need an unused non2025 interval with SPY/SH/TLT prices and options chains, actual quote clocks, authenticated delivery/completion/revision receipts, research rights, full calendar/missingness coverage and a frozen evaluation protocol. No new source was identified.

Rerun from a clean checkout using RERUN.ps1 with a new output directory; never overwrite an existing run. All local detailed logs remain under artifacts/options_outer_notrade_20261011/run and are hashed. CSV summaries/daily candidate records and reproducibility files are committed under this directory. No manuscript file edited.
