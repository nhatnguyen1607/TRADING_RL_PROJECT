# MarginalSleeveEvidence15 — one preregistered development run

**NO_CANDIDATE; INDEPENDENT_TEST_BLOCKED.** Exactly one implementation of the unchanged specification (SHA256 b59f1043cb81ebd01f237e744f733605e7570b719997176918ec60fdfd01a441). No training, reselection, grid expansion, candidate2021-2022 run,2023/2024 independent evaluation,2025 opening, Word/Table2 edit or push. Source/config pre-outcome commit: f42b1e35750c6a54127d0d1658baad06f246e329; OPEN.json binds code/lock/time. Parent dd8e0716fa5877c5aebacc0f3dc29f055a805923; branch research/options-marginal-sleeve-20261016. The25 SF-trained frozen checkpoints are reused; this is not new training and not the historical Table2 configuration.

## Preflight and causality

Read the entire prior REPORT and preregistration before implementation. No formula/threshold/guard/split changes. TIMING_PROTOCOL clarifies event ordering: date labels denote completed close events, not midnight fill timestamps. At d23:30 NY, only intervals completed through close d enter z=net(Constant15)-net(Fixed). An order filling at the next close cannot contribute its return/fee until the following decision. After-fill holdings first earn the next interval. Tests deliberately inject a future completed row (rejected), mutate a current-row net return (only next decision changes), and mutate future market features/prices (past actions/beta/targets invariant). Zero denominator, window20/min5, cap0.15, seed/calendar mismatch, allocation smoothing, terminal and cash/fee arithmetic are checked.

PREFLIGHT_TESTS records20 tests PASS (5 new candidate,6 chronological expert/book,9 numeric self-financing); PREFLIGHT also recomputes saved train-only scaler moments exactly on1198 rows through2019-12-31 and mutates all later features without changing moments. It verifies48/51 ordered features,25 checkpoint identities/hashes/validation-selected epochs, both calendars and options assumed clocks before opening results. This verification does not replace the inference scaler or train any expert. Candidate code is locked before market output. Checkpoint seed matching includes seed44.

Availability remains ASSUMED previous-session quotes,23:00 NY completion /next-session00:00 eligibility,23:30 decision, following-close fill, maximum quote age7 calendar days. Vendor delivery/revision and historical close/adjustment-vintage certification remain UNKNOWN. These tests establish consistency with the declared assumption, not historical point-in-time certification.

## Full same-protocol replay

Five seeds11/22/33/44/55, fold0 execution2020-01-02..2020-06-30 (125 sessions), fold1 execution2020-07-01..2020-12-31 (128), each book starts10000 USD. Each expert is re-queried with private self-financing account feedback. Outer candidate cannot affect independent shadow books, so sequential candidate processing of freshly regenerated branch streams is an exact factorization. No old action/target/beta file drives decisions; historical comparator logs are read only for post-inference parity. Repeated inference is exact for every expert/branch and candidate; all four incumbents exactly match frozen logs. The reused engine also computes its unchanged legacy PositiveEvidence private book internally, but it is not a new candidate or a selection comparison here.

50 saved comparator/candidate logs,1265 candidate days. Per-day logs include beta/evidence window/end/means, decision account, raw/target/executed weights, units, cash, actual order notional and fees. Independently vectorized shifted rolling evidence, saved-book cash/units conservation, fees from drifted holdings, all metric/CI point estimates and input hashes are verified again from saved CSVs. Fee=.001 times gross risky buy/sell notional; risky cap=.70 and per-asset decision movement<=.05 with unchanged smoothing. Terminal cancellation retains units, no fee.

## Each fold and seed — candidate

|        fold |         seed |      sessions |    final_wealth |       sharpe |      sortino |   max_drawdown |   gross_dollar_pnl |   transaction_cost |    turnover |
|------------:|-------------:|--------------:|----------------:|-------------:|-------------:|---------------:|-------------------:|-------------------:|------------:|
| 0.000000000 | 11.000000000 | 125.000000000 | 10896.088375016 |  2.433498023 |  3.585760244 |   -0.030032241 |      960.480418158 |       64.392043142 | 0.049371567 |
| 0.000000000 | 22.000000000 | 125.000000000 | 10429.675493590 |  1.226910453 |  1.412160830 |   -0.053099737 |      483.390128287 |       53.714634697 | 0.042157949 |
| 0.000000000 | 33.000000000 | 125.000000000 | 10060.348464885 |  0.193641724 |  0.272719259 |   -0.069649920 |      124.720321315 |       64.371856430 | 0.050323711 |
| 0.000000000 | 44.000000000 | 125.000000000 | 10743.995033667 |  1.513977356 |  1.906438366 |   -0.059290623 |      808.372694268 |       64.377660601 | 0.050682737 |
| 0.000000000 | 55.000000000 | 125.000000000 | 10567.591852096 |  1.359916744 |  1.617408422 |   -0.061106984 |      622.683205446 |       55.091353350 | 0.043296587 |
| 1.000000000 | 11.000000000 | 128.000000000 |  9804.562611860 | -1.631701528 | -1.914883778 |   -0.031826263 |     -136.707416383 |       58.729971757 | 0.046233678 |
| 1.000000000 | 22.000000000 | 128.000000000 | 10200.554134797 |  1.618407771 |  2.980937983 |   -0.014052947 |      239.506965897 |       38.952831100 | 0.030225317 |
| 1.000000000 | 33.000000000 | 128.000000000 | 10075.830741358 |  0.506949072 |  0.905963849 |   -0.024972134 |      151.018808752 |       75.188067394 | 0.059020303 |
| 1.000000000 | 44.000000000 | 128.000000000 | 10212.203262009 |  0.799135091 |  0.913471352 |   -0.059243233 |      273.530707042 |       61.327445033 | 0.047254418 |
| 1.000000000 | 55.000000000 | 128.000000000 | 10426.119994999 |  1.399907238 |  1.680758826 |   -0.056889154 |      474.151615338 |       48.031620339 | 0.036777221 |

## All comparator fold means

|   fold | model                    |    final_wealth |      sharpe |     sortino |   max_drawdown |   gross_dollar_pnl |   transaction_cost |    turnover |
|-------:|:-------------------------|----------------:|------------:|------------:|---------------:|-------------------:|-------------------:|------------:|
|      0 | Constant15               | 10597.335750187 | 1.449120386 | 1.922108750 |   -0.052771029 |      653.219199038 |       55.883448851 | 0.043543961 |
|      0 | Fixed50_50               | 10528.535688072 | 1.319703787 | 1.725282692 |   -0.054944534 |      590.080555835 |       61.544867762 | 0.048092896 |
|      0 | MarginalSleeveEvidence15 | 10539.539843851 | 1.345588860 | 1.758897424 |   -0.054635901 |      599.929353495 |       60.389509644 | 0.047166510 |
|      0 | MetaCap0.15              | 10606.238307271 | 1.472139899 | 1.949035567 |   -0.052651963 |      663.740400488 |       57.502093218 | 0.044791079 |
|      0 | OptionsEnsemble          | 10938.165780259 | 1.620312088 | 2.151014519 |   -0.054371280 |     1003.576136804 |       65.410356545 | 0.050090625 |
|      1 | Constant15               | 10163.682564480 | 0.674677318 | 1.092567926 |   -0.035384569 |      215.110591967 |       51.428027487 | 0.039967431 |
|      1 | Fixed50_50               | 10141.723439749 | 0.528357696 | 0.897829618 |   -0.037503505 |      198.863487617 |       57.140047868 | 0.044438893 |
|      1 | MarginalSleeveEvidence15 | 10143.854149005 | 0.538539529 | 0.913249647 |   -0.037396746 |      200.300136129 |       56.445987125 | 0.043902187 |
|      1 | MetaCap0.15              | 10167.177403106 | 0.692415563 | 1.124122327 |   -0.035405389 |      220.338688866 |       53.161285760 | 0.041303113 |
|      1 | OptionsEnsemble          | 10249.323635842 | 1.039276859 | 1.546763769 |   -0.029821619 |      305.820834389 |       56.497198546 | 0.043758965 |

## Equal-fold mean +/- sample SD across five seeds

First average the two reset folds within each seed, then sample SD(ddof=1). This does not make seeds independent market histories. SUMMARY.csv also gives separate-fold sample SD.

| model                    | final_wealth                | sharpe                | sortino               | max_drawdown           | gross_dollar_pnl          | transaction_cost       | turnover              |
|:-------------------------|:----------------------------|:----------------------|:----------------------|:-----------------------|:--------------------------|:-----------------------|:----------------------|
| Constant15               | 10380.509157 +/- 177.247117 | 1.061899 +/- 0.487095 | 1.507338 +/- 0.625450 | -0.044078 +/- 0.012952 | 434.164896 +/- 174.449209 | 53.655738 +/- 7.704295 | 0.041756 +/- 0.006068 |
| Fixed50_50               | 10335.129564 +/- 176.921368 | 0.924031 +/- 0.522079 | 1.311556 +/- 0.627707 | -0.046224 +/- 0.013392 | 394.472022 +/- 172.780828 | 59.342458 +/- 9.497901 | 0.046266 +/- 0.007471 |
| MarginalSleeveEvidence15 | 10341.696996 +/- 171.989759 | 0.942064 +/- 0.527195 | 1.336074 +/- 0.642670 | -0.046016 +/- 0.013492 | 400.114745 +/- 167.507397 | 58.417748 +/- 9.376556 | 0.045534 +/- 0.007381 |
| MetaCap0.15              | 10386.707855 +/- 163.115990 | 1.082278 +/- 0.447918 | 1.536579 +/- 0.557344 | -0.044029 +/- 0.013084 | 442.039545 +/- 159.830849 | 55.331689 +/- 8.774459 | 0.043047 +/- 0.006874 |
| OptionsEnsemble          | 10593.744708 +/- 309.169536 | 1.329794 +/- 0.457038 | 1.848889 +/- 0.761458 | -0.042096 +/- 0.016021 | 654.698486 +/- 309.031589 | 60.953778 +/- 5.028729 | 0.046925 +/- 0.004290 |

## Unchanged guards and stopping decision

|   fold | metric       |   mean_candidate_minus_fixed | required   |   seeds_positive |   seeds_negative |
|-------:|:-------------|-----------------------------:|:-----------|-----------------:|-----------------:|
|      0 | final_wealth |              11.004155778776 | >0         |                3 |                2 |
|      0 | sharpe       |               0.025885073228 | >=0        |                3 |                2 |
|      0 | max_drawdown |               0.000308633454 | >=0        |                2 |                3 |
|      1 | final_wealth |               2.130709255727 | >0         |                3 |                2 |
|      1 | sharpe       |               0.010181832694 | >=0        |                3 |                2 |
|      1 | max_drawdown |               0.000106758590 | >=0        |                3 |                2 |

Exact original gate (candidate-name adapter only):
```json
{
  "status": "NO_CANDIDATE",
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
    "MetaCap0.15": false
  },
  "independent_test": "BLOCKED"
}
```
Equal-fold/seed costs: candidate 58.417748384370, Fixed 59.342457815100, incumbent Meta 55.331689489146 USD. Candidate-minus-incumbent 3.086058895225; candidate-minus-Fixed -0.924709430730. These ceilings come from this exact replay, not an old rounded USD threshold. Every per-fold guard remains a veto regardless of pooled mean. No secondary contrast rescues a failed guard. No further candidate or threshold is run after this decision.

## Paired differences and uncertainty

PAIRED_FOLD_SEED and PAIRED_PER_SEED retain all40 contrasts against Fixed, Constant15, Meta and OptionsEnsemble; no seed is omitted. CI.csv reports both folds and equal-fold aggregates for blocks10/20/40,2000 draws,RNG11,95%percentile intervals. The same sampled day indices are used for all policies/seeds/comparisons within each fold. Selected block20 display (all block results retained, no choice of favourable block):

| fold       | comparator      | metric           |          delta |         ci_low |       ci_high |
|:-----------|:----------------|:-----------------|---------------:|---------------:|--------------:|
| equal_fold | Fixed50_50      | final_wealth     |    6.567432517 |   -1.013306862 |  17.620120161 |
| equal_fold | Fixed50_50      | sharpe           |    0.018033453 |   -0.021551561 |   0.054387530 |
| equal_fold | Fixed50_50      | max_drawdown     |    0.000207696 |   -0.000172330 |   0.000665478 |
| equal_fold | Fixed50_50      | transaction_cost |   -0.924709431 |   -1.226539202 |  -0.334945977 |
| equal_fold | MetaCap0.15     | final_wealth     |  -45.010858760 |  -84.212236783 | -22.002604289 |
| equal_fold | MetaCap0.15     | sharpe           |   -0.140213537 |   -0.224304963 |  -0.066621997 |
| equal_fold | MetaCap0.15     | max_drawdown     |   -0.001987648 |   -0.003388325 |  -0.000388757 |
| equal_fold | MetaCap0.15     | transaction_cost |    3.086058895 |    1.984872130 |   4.389548766 |
| equal_fold | Constant15      | final_wealth     |  -38.812160906 |  -79.957010451 |  -8.953438830 |
| equal_fold | Constant15      | sharpe           |   -0.119834658 |   -0.214604152 |  -0.044098612 |
| equal_fold | Constant15      | max_drawdown     |   -0.001938524 |   -0.003573542 |  -0.000343919 |
| equal_fold | Constant15      | transaction_cost |    4.762010215 |    3.820938960 |   5.916572103 |
| equal_fold | OptionsEnsemble | final_wealth     | -252.047711623 | -561.060850701 | -72.391819502 |
| equal_fold | OptionsEnsemble | sharpe           |   -0.387730279 |   -0.955871815 |  -0.041775148 |
| equal_fold | OptionsEnsemble | max_drawdown     |   -0.003919874 |   -0.009146453 |   0.010756193 |
| equal_fold | OptionsEnsemble | transaction_cost |   -2.536029161 |   -8.664479983 |   1.129781905 |
| 0          | Fixed50_50      | final_wealth     |   11.004155779 |   -2.241336246 |  29.073803909 |
| 0          | Fixed50_50      | sharpe           |    0.025885073 |   -0.046453678 |   0.082408886 |
| 0          | Fixed50_50      | max_drawdown     |    0.000308633 |   -0.000241553 |   0.001191654 |
| 0          | Fixed50_50      | transaction_cost |   -1.155358118 |   -1.558234236 |  -0.454124510 |
| 0          | MetaCap0.15     | final_wealth     |  -66.698463420 | -139.517303170 | -27.885775326 |
| 0          | MetaCap0.15     | sharpe           |   -0.126551039 |   -0.239703686 |  -0.033641374 |
| 0          | MetaCap0.15     | max_drawdown     |   -0.001983938 |   -0.004677904 |   0.000420792 |
| 0          | MetaCap0.15     | transaction_cost |    2.887416426 |    1.857070369 |   3.924838755 |
| 0          | Constant15      | final_wealth     |  -57.795906336 | -136.074997145 |  -3.677588757 |
| 0          | Constant15      | sharpe           |   -0.103531526 |   -0.230633646 |  -0.014570941 |
| 0          | Constant15      | max_drawdown     |   -0.001864872 |   -0.004779879 |   0.000486083 |
| 0          | Constant15      | transaction_cost |    4.506060793 |    3.152703678 |   5.963214433 |
| 0          | OptionsEnsemble | final_wealth     | -398.625936408 | -983.185778522 | -69.615253859 |
| 0          | OptionsEnsemble | sharpe           |   -0.274723229 |   -0.897715132 |   0.181417657 |
| 0          | OptionsEnsemble | max_drawdown     |   -0.000264621 |   -0.011620362 |   0.022586066 |
| 0          | OptionsEnsemble | transaction_cost |   -5.020846901 |  -14.329828066 |   1.633850197 |
| 1          | Fixed50_50      | final_wealth     |    2.130709256 |   -3.342512226 |  13.071890956 |
| 1          | Fixed50_50      | sharpe           |    0.010181833 |   -0.024288471 |   0.051513773 |
| 1          | Fixed50_50      | max_drawdown     |    0.000106759 |   -0.000328990 |   0.000530273 |
| 1          | Fixed50_50      | transaction_cost |   -0.694060743 |   -1.202647919 |   0.144425679 |
| 1          | MetaCap0.15     | final_wealth     |  -23.323254101 |  -46.313345713 |  -1.732766036 |
| 1          | MetaCap0.15     | sharpe           |   -0.153876034 |   -0.271372917 |  -0.043903231 |
| 1          | MetaCap0.15     | max_drawdown     |   -0.001991357 |   -0.003414715 |  -0.000368133 |
| 1          | MetaCap0.15     | transaction_cost |    3.284701364 |    1.394042146 |   5.454241671 |
| 1          | Constant15      | final_wealth     |  -19.828415476 |  -43.574950617 |   3.182613458 |
| 1          | Constant15      | sharpe           |   -0.136137790 |   -0.272319208 |  -0.020405598 |
| 1          | Constant15      | max_drawdown     |   -0.002012177 |   -0.003742946 |  -0.000373898 |
| 1          | Constant15      | transaction_cost |    5.017959637 |    3.567702694 |   6.561894204 |
| 1          | OptionsEnsemble | final_wealth     | -105.469486838 | -272.222582454 |  39.436042485 |
| 1          | OptionsEnsemble | sharpe           |   -0.500737330 |   -1.365702335 |   0.027388225 |
| 1          | OptionsEnsemble | max_drawdown     |   -0.007575127 |   -0.012617399 |   0.004408262 |
| 1          | OptionsEnsemble | transaction_cost |   -0.051211422 |   -6.576557552 |   3.606300269 |

Intervals are conditional on realized fitted-policy return/cost paths; block resampling does not re-query actions, correct repeated model selection or produce an untouched test. Five seeds are not five independent market histories. A favourable point estimate or interval is not an independent superiority claim.

## Accounting interpretation and scope

Gross dollar P&L is summed units_before*(execution_price-previous_price). Terminal wealth-10000 equals gross dollar P&L minus actual fees. This is observed-path accounting, not an isolated causal options effect. Gross compounded wealth is NOT computed by adding total fees to terminal wealth. The gross-dollar-P&L bootstrap derives each draw jointly from reconstructed wealth and fees, preserving their covariance. All models use identical prices/dates/ledger. Dynamic versus Constant15 reflects changed exposures/turnover and score-to-sleeve alignment, not an identified raw-options feature information effect.

Both2020 folds have repeatedly informed development AND the expert validation checkpoint choice (validation2020-01-02..2021-07-27). Results are EXPLORATORY/REUSED_DEVELOPMENT only. No eligible unused options period is established. Independent test still requires authenticated source/rights, delivery/revision receipts, matched SPY/SH/TLT calendar and an audited unused-period access history; quote timestamps alone do not establish delivery. No data acquisition or terms acceptance occurs here.

## Runtime, checksums and rerun

Runner wall time 99.375s, including repeated inference, bootstrap and hash checks; no training. PREFLIGHT.json and SAVED_VERIFICATION.json separately record preflight/test and saved-verification times. CHECKPOINT_AUDIT.csv binds25 selected checkpoint hashes/lineage; CONFIG_LOCK binds source, spec, data/scaler/calendar and 3358 inherited protected paths. COMPLETE/SAVED_VERIFICATION show373 historical hashes MATCH; prior artifacts and checkpoints preserved. LOG_MANIFEST and OUTPUT_MANIFEST bind every new log/report. No closed2025 payload is parsed.

Run RERUN.ps1 from a clean tree with a NEW output directory; it runs the narrow20-test set and the fixed runner only. No training/alternate grid/holdout path exists in this runner. Final handoff Git SHA is the commit containing this report, distinct from the pre-outcome code SHA above.
