# Self-financing ledger replay ? 2026-10-08

**PASS_WITH_LIMITATIONS / NO_CANDIDATE / INDEPENDENT_TEST_BLOCKED.** Implemented an exact self-financing cash/unit ledger and replayed all five comparators across five seeds and two2020 folds. The cost-gate verdict is unchanged. No new beta mechanism, training, checkpoint selection, Word edit, push or2025 access.

This is a **frozen-policy-trace accounting control**: beta and post-smoothing target paths remain identical to the prior study. Expert/gate decisions and their old fee-preview inputs are not recomputed using new ledger feedback. Consequently these results isolate accounting, not an end-to-end rerun of a controller redesigned for self-financing costs. All50 source logs and25 checkpoint hashes are preserved. The old study's rejection is not revised.

Parent7e34d5463d5e532ce189f551ea4b786af9b35c0b; branch research/options-self-financing-20261008; source/protocol lock and execution commit848628bce43a5bfd080b8870e1e13350699658fa. LOCK.json and OPEN.json prove lock-before-output. A later handoff commit adds reports and independent saved-log verification only.

## Corrected accounting

At execution close, old units q and cash C yield drifted risky holdings H=q*P and pretrade equity V=C+sum(H). Solve N=V-0.001*sum(abs(w*N-H)) for post-fee equity N. Trades=w*N-H; cash_after=C-sum(trades)-fees; units_after=w*N/P. No funding is injected and cash cannot become negative. Turnover is BOTH buy/sell notional summed, divided by pretrade equity; cash is not counted again as a traded asset. The fee/value fixed point sizes targets relative to post-fee equity exactly.

Same adjusted prices, fee0.10%, zero cash interest, initial10000 USD, fractional units and next-close execution as before. These are adjusted-price units, not literal historical unadjusted share/dividend bookkeeping. No spread/impact or authenticated intraday fill evidence was added. Old holdings earn the arriving price interval before trading. Final orders are cancelled: retain units/cash and charge0; never silently rebalance terminal holdings for free.

Delta0.05 and risky cap0.70 constrain frozen target instructions; they do not constrain price-driven drift or actual traded-notional changes. All nonterminal posttrade weights equal their frozen targets. A terminal weight may exceed0.70 due to drift with no order; this is logged rather than hidden. Smoothing has not been reapplied to drifted weights because doing so would change the policy.

## Numerical checks

| example                     | old_target   | pretrade_holdings   | trade                                     |   pretrade_equity |        fee |   turnover |   equity |    cash |
|:----------------------------|:-------------|:--------------------|:------------------------------------------|------------------:|-----------:|-----------:|---------:|--------:|
| initial_buy                 | [0.0]        | [0.0]               | [69.95103427600681]                       |               100 | 0.069951   |  0.69951   |   99.93  | 29.979  |
| unchanged_target_drift_sale | [0.7]        | [77.0]              | [-2.1014710297207984]                     |               107 | 0.00210147 |  0.0196399 |  106.998 | 32.0994 |
| mixed_buy_sell              | [0.4, 0.3]   | [48.0, 24.0]        | [-27.610916724982502, 26.972708187543745] |               102 | 0.0545836  |  0.535134  |  101.945 | 30.5836 |
| terminal_cancel             | [0.7]        | [77.0]              | [0.0]                                     |               107 | 0          |  0         |  107     | 30      |

Example unchanged-target sale: old risky weight0.70; holdings77 and cash30 after price10->11; pretrade risky fraction77/107, not0.70. Keeping target0.70 requires selling2.10147103, fee0.00210147, post-fee equity106.99789853, cash32.09936956. Old target-change ledger reports turnover0/cost0/equity107. Initial purchase also differs slightly because fees shrink the equity denominator: exact wealth100/1.0007, not100*(1-.0007). This is a recursive self-financing simulation, not the earlier fee-at-old-wealth approximation.

9 new tests cover these examples, mixed buy/sell cash conservation, liquidation, zero fees, terminal no-rebalance,200 random rebalances, invalid inputs, price-unit rescaling and future-prefix invariance. Together with48 prior tests:57 PASS. NUMERICAL_EXAMPLES.json/CSV retain full precision.

## Same allocations, new ledger

Five seeds11/22/33/44/55, folds2020-01-02..06-30 (125 sessions),2020-07-01..12-31 (128). Each fold resets10000. Per-seed equal-fold means then mean+/-sampleSD(ddof1); these are not continuously invested annual portfolio metrics. Original checkpoint selection already used2020?2021; all results remain already-seen development, not OOF or independent evaluation.

| model              | final_wealth        | sharpe              | sortino             | max_drawdown         | turnover            | transaction_cost   |
|:-------------------|:--------------------|:--------------------|:--------------------|:---------------------|:--------------------|:-------------------|
| Fixed50_50         | 10463.45 +/- 195.99 | 1.11084 +/- 0.42353 | 1.40565 +/- 0.48066 | -0.05873 +/- 0.01700 | 0.04452 +/- 0.00907 | 57.07 +/- 11.58    |
| MetaCap0.15        | 10498.88 +/- 159.64 | 1.24438 +/- 0.29958 | 1.56555 +/- 0.37870 | -0.05595 +/- 0.01639 | 0.04233 +/- 0.00736 | 54.41 +/- 9.41     |
| Constant15         | 10491.57 +/- 180.95 | 1.23379 +/- 0.32856 | 1.55450 +/- 0.41514 | -0.05530 +/- 0.01658 | 0.04040 +/- 0.00664 | 51.87 +/- 8.47     |
| OptionsEnsemble    | 10601.06 +/- 300.99 | 1.29923 +/- 0.48635 | 1.78361 +/- 0.83289 | -0.05345 +/- 0.01834 | 0.04923 +/- 0.00467 | 63.86 +/- 6.20     |
| PositiveEvidence15 | 10494.55 +/- 174.55 | 1.22283 +/- 0.30779 | 1.54362 +/- 0.33922 | -0.05669 +/- 0.01661 | 0.04338 +/- 0.00807 | 55.70 +/- 10.34    |

Turnover is mean daily traded-notional/pretrade-equity; MDD signed, includes initial wealth. Sharpe uses sqrt252, dailySD(ddof0), zero rf. The inherited Sortino uses SD of negative observations (not conventional downside RMS); retained for accounting comparability. Prices/dividend treatment and assumed options availability unchanged; vendor delivery/revision still UNKNOWN.

Average SELF_FINANCING minus LEGACY, keeping each seed/fold/policy trace fixed:

| model              |   final_wealth |      sharpe |   max_drawdown |   turnover |   transaction_cost |
|:-------------------|---------------:|------------:|---------------:|-----------:|-------------------:|
| Fixed50_50         |       -2.86554 | -0.0068008  |   -5.58761e-05 | 0.00214451 |            2.75322 |
| MetaCap0.15        |       -1.57158 | -0.00381468 |   -3.24873e-05 | 0.00117571 |            1.51298 |
| Constant15         |       -1.59956 | -0.00383067 |   -3.33802e-05 | 0.00119504 |            1.53817 |
| OptionsEnsemble    |       -1.96778 | -0.0045028  |   -6.54173e-05 | 0.00147071 |            1.89548 |
| PositiveEvidence15 |       -2.2148  | -0.00527707 |   -3.92526e-05 | 0.00165427 |            2.13073 |

Every requested seed difference is in ACCOUNTING_DELTA_PER_SEED.csv; underlying fold differences are in ACCOUNTING_DELTA_FOLD_SEED.csv. Gross return paths agree within float tolerance; the measured changes arise from actual drift-based trading costs and their compounding, not different beta/expert exposures. Original results are present as LEGACY rows, never overwritten.

## Unchanged gate criteria

Reuse the original candidate.select function, tolerance1e-12: each fold seed-mean wealth>Fixed, Sharpe>=Fixed and signed MDD>=Fixed; equal-fold/seed cost<=Fixed AND<=MetaCap0.15. No threshold or reference was tuned after outcomes. Comparator cost ceilings are evaluated under the same ledger as the candidate, not silently compared across ledgers.

PositiveEvidence15 passes both fold wealth/Sharpe/MDD guards. Mean cost55.695988 <=Fixed57.073116 but >Meta54.408565 by1.287423 USD. Therefore **NO_CANDIDATE**, as before. Candidate mean wealth10494.545207 exceeds Fixed10463.447288 by31.097919, Sharpe advantage0.111991; it trails Meta by4.337881 USD and0.021545 Sharpe. These descriptive gains versus Fixed do not waive the failed incumbent-cost condition.

Self-financing PositiveEvidence15 minus Fixed, by seed (equal-fold metric differences):

|   seed |   final_wealth |     sharpe |   max_drawdown |     turnover |   transaction_cost |
|-------:|---------------:|-----------:|---------------:|-------------:|-------------------:|
|     11 |       62.2332  |  0.120351  |    2.25963e-05 | -0.00140254  |         -1.64223   |
|     22 |       48.3689  |  0.165199  |    0.00856324  | -0.00202778  |         -2.37853   |
|     33 |       54.6863  |  0.280089  |    0.00194844  | -0.00286848  |         -3.57201   |
|     44 |       -1.12819 |  0.0190839 |   -6.39957e-06 | -5.119e-05   |         -0.0881675 |
|     55 |       -8.67057 | -0.0247664 |   -0.000361127 |  0.000653705 |          0.795304  |

Seeds44/55 lose wealth; seed55 also loses Sharpe. Full comparisons to Fixed/Meta for all models are retained in PAIRED_PER_SEED/PAIRED_FOLD_SEED.csv. COST_GATE.json records both old/new checks without revising old results.

## Conditional uncertainty and limits

| metric       |     delta |     ci_low |   ci_high |   block_length |
|:-------------|----------:|-----------:|----------:|---------------:|
| final_wealth | 31.0979   |  1.79297   | 64.1641   |             10 |
| sharpe       |  0.111991 |  0.0298852 |  0.223249 |             10 |
| final_wealth | 31.0979   |  8.08957   | 63.9822   |             20 |
| sharpe       |  0.111991 |  0.0485283 |  0.215069 |             20 |
| final_wealth | 31.0979   | 16.9484    | 60.9483   |             40 |
| sharpe       |  0.111991 |  0.0620824 |  0.172349 |             40 |

Shared-date moving blocks10/20/40,2000 draws each,RNG11, percentile95%; same sampled dates across fitted policies/seeds within each fold. CI.csv contains accounting deltas for all five models and candidate comparisons. These intervals condition on frozen paths, do not regenerate units/decisions at block joins or correct for repeated development use. Five seeds are not independent market histories. No superiority or independent confirmation follows from a positive conditional interval.

A new dynamic self-financing gate evaluation would require explicitly specifying decision-time cost forecasts and re-query/score feedback before running it. This accounting control intentionally makes no claim about that unrun experiment. No new beta candidate is proposed. Independent options data with authenticated delivery/revision remain unavailable;2025 remains closed.

## Verification, lineage and rerun

50 saved logs,100 deterministic replay passes; independent verifier reloads every log and checks unit/cash continuity, price marking, each buy/sell leg, fee, post-fee target, terminal no-trade, unchanged beta/target trace, metric summaries and gate checks. All373 historical hashes and1769 protected prior files match before/after. CHECKPOINT_LINEAGE.csv binds25 original checkpoints; FROZEN_INPUTS.json references unchanged price panel/scaler/split/options timeline. No original source/result file was modified.

Measured runtime: experiment including hashing/bootstrap 50.913 s; independent saved-log/hash verification 13.281 s;57-test command 31.759 s. No training/pilot required. Receipts: TEST_RECEIPT, COMPLETE, VERIFICATION; trace manifest LOG_MANIFEST.csv; output hashes OUTPUT_MANIFEST.json. Logs remain local under artifacts/options_self_financing_20261008/logs and are not bundled in Git; preserve that artifact directory with the commit.

Run RERUN.ps1 from this directory (optional fresh -Output namespace). It tests, runs the locked replay and verifies saved cash/unit identities. Existing frozen data/checkpoints/logs are required; no downloads. The wrapper is syntax-checked, and its component commands were actually run. The full wrapper was not executed a second time to duplicate results.

Suggested manuscript sentence: ?A frozen-allocation self-financing sensitivity analysis, charging actual drifted-holdings turnover under the same price and timing assumptions, preserved the negative cost-gate decision. The positive-evidence overlay exceeded incumbent mean cost by USD1.29; these results remain retrospective development evidence.? Keep historical Table2 and Word unchanged.
