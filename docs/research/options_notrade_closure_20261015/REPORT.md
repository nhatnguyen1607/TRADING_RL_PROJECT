# Closure of outer no-trade —2026-10-15

**NO_CANDIDATE — direction closed under its preregistered rule.** Analysis only from commit85b9d85e4924c79b376eab9709bfdded8487c410, branch analysis/options-notrade-closure-20261015. No policy replay, training, threshold search, new method,2021–2022 no-trade run,2025 access, Word/Table2 edit or push.

## Locked guards and consistency

The formal wealth/Sharpe/MDD guards apply to five-seed MEANS separately in each fold. Costs apply to equal-fold/seed means versus BOTH Fixed and MetaCap0.15, tolerance1e-12. Individual-seed pass columns below diagnose consistency; they are NOT additional or replacement acceptance conditions. Recalculation matches the frozen COST_GATE.json exactly.

|   fold |   seed |   wealth_delta |   sharpe_delta |   signed_mdd_delta | wealth_pass   | sharpe_pass   | mdd_pass   |
|-------:|-------:|---------------:|---------------:|-------------------:|:--------------|:--------------|:-----------|
|      0 |     11 |    -112.043295 |      -0.744232 |          -0.018346 | False         | False         | False      |
|      0 |     22 |    -264.618464 |      -0.650817 |           0.017525 | False         | False         | True       |
|      0 |     33 |      20.777039 |       0.249719 |           0.054422 | True          | True          | True       |
|      0 |     44 |    -303.869516 |      -0.691619 |          -0.007380 | False         | False         | False      |
|      0 |     55 |     -52.557739 |      -0.285244 |           0.004064 | False         | False         | True       |
|      1 |     11 |     161.224399 |       1.381809 |           0.009946 | True          | True          | True       |
|      1 |     22 |      -1.240205 |      -0.187998 |          -0.006737 | False         | False         | False      |
|      1 |     33 |    -132.598478 |      -1.027602 |           0.004013 | False         | False         | True       |
|      1 |     44 |     229.545188 |       0.666496 |          -0.004599 | True          | True          | False      |
|      1 |     55 |     -15.459275 |      -0.120703 |          -0.002072 | False         | False         | False      |

Fold0 mean candidate-minus-Fixed wealth **-142.462395 USD**, Sharpe **-0.424439**: both FAIL. Four of five seeds fail BOTH; seed33 alone passes. Mean signed MDD improves 0.010057, so that guard passes despite seeds11/44 individually worsening. Fold1 mean wealth +48.294326, Sharpe +0.142400, signed MDD +0.000110: official fold guards pass, but only2/5 seeds individually improve wealth/Sharpe and only2/5 pass MDD. This is not broad seed consistency.

Equal-fold mean wealth difference -47.084035 USD and Sharpe -0.141019 remain negative. Averaging does NOT turn rejection into acceptance, but materially dilutes fold0 losses (-142.462395/-0.424439) with fold1 gains. Reporting only the two-fold average would conceal which fold failed and the sparse fold1 seed support. Do not average away the mandatory fold guard. Candidate cost14.748220 <=Fixed59.342458 and <=Meta55.331689; costs pass without any reinterpretation. NO_CANDIDATE remains final.

## All-path accounting versus MetaCap0.15

Each saved log is checked using H_pre=units_before*execution_price, V_pre=cash_before+sum(H_pre), V_previous=cash_before+sum(units_before*previous_price), traded_dollars=(units_after-units_before)*execution_price, fee=0.001*sum(abs(traded_dollars)), cash_after=cash_before-sum(traded_dollars)-fee, equity=cash_after+sum(units_after*execution_price). Gross return=V_pre/V_previous-1; net return=equity/V_previous-1. Actual orders also satisfy post-fee target sizing. This reads logged holdings; it never generates new policy decisions.

Gross compounded wealth is10000*product(1+gross_return). It is NOT terminal net wealth plus sum(cost). Nor is it a new zero-fee policy simulation: observed holdings already depend on earlier fees/decisions. Mean gross wealth: candidate10303.227108, Meta10443.390637; net wealth10288.045529 versus10386.707855. Mean compounded fee drag15.181578 versus56.682782, distinct from actual dollar cost14.748220 versus55.331689.

Exact observed-dollar decomposition: sum over days/assets [(candidate units-Meta units)*price_change] + sum(Meta fee-candidate fee) = final wealth gap. Mean **gross P&L gap -139.245795 + fee savings 40.583469 = net wealth gap -98.662326 USD**. Different wealth scale and past decisions are included in the units term, so this is an accounting identity, not a controlled causal treatment effect. DAILY_ACCOUNTING.csv also verifies log(1+gross) and log(1-cost_fraction) contributions to the terminal wealth ratio.

Trade/allocation diagnostics for EVERY seed/fold:

|     fold |      seed |   candidate_adjustments |   meta_adjustments |   candidate_mean_turnover |   meta_mean_turnover |   candidate_cost |   meta_cost |   mean_risky_l1_gap |   max_hold_sessions |
|---------:|----------:|------------------------:|-------------------:|--------------------------:|---------------------:|-----------------:|------------:|--------------------:|--------------------:|
| 0.000000 | 11.000000 |               15.000000 |         124.000000 |                  0.008475 |             0.047077 |        10.771952 |   61.771038 |            0.221806 |           55.000000 |
| 0.000000 | 22.000000 |               20.000000 |         124.000000 |                  0.010843 |             0.039523 |        13.648494 |   50.444275 |            0.210487 |           51.000000 |
| 0.000000 | 33.000000 |                6.000000 |         124.000000 |                  0.003044 |             0.048627 |         3.804763 |   62.381560 |            0.269174 |          118.000000 |
| 0.000000 | 44.000000 |               27.000000 |         124.000000 |                  0.017365 |             0.047006 |        21.564065 |   59.749962 |            0.176591 |           47.000000 |
| 0.000000 | 55.000000 |               37.000000 |         124.000000 |                  0.022371 |             0.041721 |        28.301366 |   53.163632 |            0.082501 |           30.000000 |
| 1.000000 | 11.000000 |               13.000000 |         127.000000 |                  0.007574 |             0.043783 |         9.702475 |   55.707067 |            0.110245 |           48.000000 |
| 1.000000 | 22.000000 |               10.000000 |         127.000000 |                  0.005443 |             0.029356 |         6.974842 |   37.855126 |            0.165828 |           74.000000 |
| 1.000000 | 33.000000 |               16.000000 |         127.000000 |                  0.010346 |             0.054741 |        13.146397 |   69.827065 |            0.215364 |           38.000000 |
| 1.000000 | 44.000000 |               18.000000 |         127.000000 |                  0.012916 |             0.044642 |        16.702934 |   57.992533 |            0.174032 |           49.000000 |
| 1.000000 | 55.000000 |               40.000000 |         127.000000 |                  0.017569 |             0.033993 |        22.864912 |   44.424638 |            0.070225 |           17.000000 |

An adjustment means actual risky traded notional >1e-8 USD (numerical reporting tolerance, not a policy threshold). Candidate mean20.2 adjustments versus125.5 Meta, total202 versus1255. Mean daily turnover0.011595 versus0.043047. Mean risky allocation L1 deviation0.169625; with cash included0.273042. These are sums of absolute fractional-weight differences, not percent portfolio lost. Actual weight fractions still drift on no-trade days: mean125.5 between-row weight-change days despite20.2 trades. HOLD means unchanged cash/units, NOT constant fractions. All67 no-order runs are listed in HOLD_EPISODES.csv; pooled median7 sessions, maximum118 (fold0 seed33), with right-censor flags. This long-hold seed happens to pass fold0 individual guards, so duration alone does not prove harmfulness.

## Calendar-wide contribution and drawdown

Every calendar month is included below; no favourable-session selection. Values are seed-mean contributions in USD, each fold resets capital. Sum each fold's monthly net gaps to its terminal candidate-minus-Meta gap. Do not sum both independent folds and call it continuous yearly wealth.

|   fold | month   |   net_dollar_gap |   gross_dollar_gap |   fee_saving |   spy_pnl_gap |   sh_pnl_gap |   tlt_pnl_gap |   candidate_min_dd |   meta_min_dd |
|-------:|:--------|-----------------:|-------------------:|-------------:|--------------:|-------------:|--------------:|-------------------:|--------------:|
|      0 | 2020-01 |        -5.136154 |         -10.646456 |     5.510302 |      9.648426 |    -9.736811 |    -10.558071 |          -0.002413 |     -0.003894 |
|      0 | 2020-02 |       -88.984291 |         -97.185302 |     8.201011 |    -91.860902 |   -40.221189 |     34.896788 |          -0.021285 |     -0.017573 |
|      0 | 2020-03 |      -128.752511 |        -138.993916 |    10.241404 |    -46.728314 |   -77.105585 |    -15.160017 |          -0.044663 |     -0.044209 |
|      0 | 2020-04 |       -99.238138 |        -102.954800 |     3.716661 |   -155.519448 |    52.415174 |      0.149475 |          -0.023149 |     -0.021970 |
|      0 | 2020-05 |        67.171129 |          59.902872 |     7.268256 |     41.385967 |    30.542263 |    -12.025357 |          -0.020188 |     -0.021392 |
|      0 | 2020-06 |        34.774952 |          27.828621 |     6.946331 |      4.758305 |    19.598030 |      3.472286 |          -0.023442 |     -0.022178 |
|      1 | 2020-07 |        26.108233 |          21.144185 |     4.964049 |      5.582463 |     5.828451 |      9.733271 |          -0.002875 |     -0.003900 |
|      1 | 2020-08 |         6.519504 |           0.448435 |     6.071069 |      6.525993 |    14.564463 |    -20.642021 |          -0.007124 |     -0.007497 |
|      1 | 2020-09 |       -18.589795 |         -23.720107 |     5.130311 |     -0.608625 |   -21.011763 |     -2.099718 |          -0.026724 |     -0.021781 |
|      1 | 2020-10 |       -10.722460 |         -18.908334 |     8.185874 |    -25.140389 |    11.193868 |     -4.961813 |          -0.036008 |     -0.034203 |
|      1 | 2020-11 |       -17.598636 |         -26.558439 |     8.959803 |    -19.418130 |    -9.025381 |      1.885072 |          -0.034050 |     -0.031348 |
|      1 | 2020-12 |        37.123517 |          31.151649 |     5.971868 |     34.096060 |     1.137070 |     -4.081481 |          -0.016982 |     -0.019249 |

Fold0 February/March/April contribute -88.984291/-128.752511/-99.238138 USD net relative to Meta; May/June partly offset with +67.171129/+34.774952. April SPY dollar P&L difference is -155.519448, partially offset by SH +52.415174. These are logged exposure/scale associations, not an oracle assertion that a particular unexecuted trade should have been chosen. Fold1 September–November are negative, July/August/December positive. All60 seed/month rows and all1265 daily rows are exported.

Global drawdown peak/trough pairs, recomputed with initial10000 equity included:

|   fold |   seed | model               | peak_date           | trough_date         |       mdd |
|-------:|-------:|:--------------------|:--------------------|:--------------------|----------:|
|      0 |     11 | CostBreakEvenHold15 | 2020-03-09 00:00:00 | 2020-03-18 00:00:00 | -0.046504 |
|      0 |     11 | MetaCap0.15         | 2020-03-09 00:00:00 | 2020-03-18 00:00:00 | -0.033742 |
|      0 |     22 | CostBreakEvenHold15 | 2020-03-09 00:00:00 | 2020-03-18 00:00:00 | -0.038361 |
|      0 |     22 | MetaCap0.15         | 2020-03-09 00:00:00 | 2020-03-18 00:00:00 | -0.051041 |
|      0 |     33 | CostBreakEvenHold15 | 2020-03-23 00:00:00 | 2020-06-05 00:00:00 | -0.017233 |
|      0 |     33 | MetaCap0.15         | 2020-03-23 00:00:00 | 2020-06-08 00:00:00 | -0.058138 |
|      0 |     44 | CostBreakEvenHold15 | 2020-02-19 00:00:00 | 2020-03-18 00:00:00 | -0.066229 |
|      0 |     44 | MetaCap0.15         | 2020-02-19 00:00:00 | 2020-03-18 00:00:00 | -0.055814 |
|      0 |     55 | CostBreakEvenHold15 | 2020-02-20 00:00:00 | 2020-03-18 00:00:00 | -0.056111 |
|      0 |     55 | MetaCap0.15         | 2020-02-20 00:00:00 | 2020-03-18 00:00:00 | -0.064525 |
|      1 |     11 | CostBreakEvenHold15 | 2020-09-02 00:00:00 | 2020-11-10 00:00:00 | -0.021470 |
|      1 |     11 | MetaCap0.15         | 2020-09-02 00:00:00 | 2020-11-10 00:00:00 | -0.029566 |
|      1 |     22 | CostBreakEvenHold15 | 2020-09-02 00:00:00 | 2020-10-30 00:00:00 | -0.021059 |
|      1 |     22 | MetaCap0.15         | 2020-08-06 00:00:00 | 2020-10-30 00:00:00 | -0.013217 |
|      1 |     33 | CostBreakEvenHold15 | 2020-07-30 00:00:00 | 2020-09-23 00:00:00 | -0.021447 |
|      1 |     33 | MetaCap0.15         | 2020-07-09 00:00:00 | 2020-09-23 00:00:00 | -0.023588 |
|      1 |     44 | CostBreakEvenHold15 | 2020-09-02 00:00:00 | 2020-10-30 00:00:00 | -0.063453 |
|      1 |     44 | MetaCap0.15         | 2020-09-02 00:00:00 | 2020-10-30 00:00:00 | -0.057033 |
|      1 |     55 | CostBreakEvenHold15 | 2020-09-02 00:00:00 | 2020-10-30 00:00:00 | -0.059539 |
|      1 |     55 | MetaCap0.15         | 2020-09-02 00:00:00 | 2020-10-30 00:00:00 | -0.053624 |

DRAWDOWN_EPISODES.csv includes recovery or UNRECOVERED_WITHIN_FOLD and the other policy's drawdown on the same trough date. Monthly minima use each policy's running peak since fold start; they are not additive drawdown contributions. Four/five fold0 candidate troughs are March18; seed33 instead troughs June5. Fold1 troughs occur September23, October30 or November10. Mean MDD can improve while wealth/Sharpe worsen, and troughs/peaks need not align between policies. No causal attribution of MDD by simply summing daily drawdowns is valid.

## Interpretation and closure

Observation: large fee reduction coexists with different exposures/long holds, lower gross P&L and lower net wealth/Sharpe, especially fold0. Hypothesis only: the one-session past-mean break-even forecast and retained exposures may miss useful reallocations during changing regimes. This study does not isolate forecast error, holding duration, cash exposure or individual trade suppression as the cause. We do not turn the bad months into a new regime rule or threshold. The existing negative result closes this registered outer no-trade direction; it does not prove every conceivable no-trade rule fails.

DEVELOPMENT_HISTORY.md/CSV separates old cap tests, PositiveEvidence15 ledger stages, fresh self-financing training and this candidate. The same2020 folds were reused repeatedly and for expert checkpoint selection. No independent test claim is warranted. PROVENANCE_AUDIT.md/CSV retains vendor/acquisition/delivery/revision/license UNKNOWN and distinguishes genuine source clocks from modeled availability.

## Verification and handoff

Only4 new arithmetic-analysis tests ran (gross compounding, exact dollar/log attribution, corrupted fee/calendar detection, all hold-run enumeration). No full research tests/train/replay.50 saved logs and1265 candidate days validated; published per-fold and per-seed metrics match. Runtime61.627s including before/after hashes. All3298 protected/input paths match, covering original373, frozen25 checkpoints, CORE48 and prior no-trade outputs. CHECK_RECEIPT.json, INPUT_MANIFEST.json, TEST_RECEIPT.json and OUTPUT_MANIFEST.json record evidence. RERUN.ps1 regenerates analysis into a fresh directory. Historical artifacts stay in place.

Next action: obtain and review the specific provenance/unused-period package in NEXT_STEP.md, without opening strategy outcomes or accepting terms. No new candidate is justified by these logs alone; require an independently motivated hypothesis and a genuinely sealed evaluation protocol before separately authorizing another experiment. INDEPENDENT_TEST_BLOCKED remains.
