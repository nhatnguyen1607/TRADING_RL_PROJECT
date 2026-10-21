# TrainOnlyNetGate15 — single preregistered development experiment

**NO_CANDIDATE; INDEPENDENT_TEST_BLOCKED.** Five gate fits, exactly one five-seed/two-fold2020 evaluation after checkpoint registry lock. No expert retraining, feature addition, new grid,2021-2022 candidate evaluation,2023/2024 independent test,2025 opening, Word/Table2 edit or push. Initial preregistration/code commit0f4fc626e0b98c3a365ee21ac33483c9574ecce2; native-type repair lock ce73f31efd1f3eefbccabf80f327fda1c4c5b4df; resumed execution commit 32d34968b14dda00aaba5e651a4c52d12032c9ff; parent dda402143fec32e8036e7aad721a01174ec6412d; branch research/options-train-only-netgate-20261017. Source hash lock and TRAIN_OPEN precede fitting; GATE_REGISTRY_LOCK precedes EVALUATION_OPEN.

## Mechanism and protocol

Exactly4 inputs: three original options Z20 features plus prior options-minus-base rolling score. Beta=.15*sigmoid(4 normalized inputs dot weights + bias), five parameters, no hidden layer. Window20/min5 score uses completed private-book net returns and turnover only. Warmup score0 still uses the same sigmoid; no alternative rule. Fit normalization ONLY on916 gate-fit decision rows (2015-05-13..2018-12-31 executions). Gate-validation is252 sessions in2019, separately reset. Adam float64/lr.01/20 updates/L2.0001; central difference h.0001 of exact net objective; max validation net terminal wealth among steps0..20, earliest tie. All choices locked before gate fitting; no2020 gate hyperparameter/scaler/checkpoint selection.

This nested gate split is within the OLD expert TRAIN. Expert scaler still uses1198 rows through2019, experts themselves include2019 training and were selected using2020-01-02..2021-07-27. Hence2019 is not expert-out-of-sample and2020 retains inherited expert-selection and repeated-development dependence. TrainOnly describes new gate optimization only; it does not make the whole frozen-expert stack historically prospective or independent.

## Exact net training versus cached private trajectories

J=-252/N*log(candidate terminal NET equity/10000)+.0001*sum(theta^2). Each finite-difference perturbation replays the candidate's own beta, smoothing, drifted-holding trades, fees, cash and units. There is NO gross-return proxy, labelled optimal-beta regression, fixed candidate action/target path or differentiable surrogate ledger. Finite differences approximate gradients of a nonsmooth objective; optimization is not guaranteed globally optimal.

Only independent private expert/Fixed/Options proposals are cached. Expert actions are generated with their own changing self-financing accounts; outer gate parameters cannot change those accounts under the frozen protocol. Because the original e.rollout has no outer callback, a new synchronous orchestration reuses the SAME environment/action/Book/score/transition functions; private branches/actions must match e.rollout exactly. Synthetic varied-parameter tests check this before fitting. Selected FULL916-session fit and252-session validation paths of EVERY seed were then compared against fresh simultaneous expert re-query: all equity, fee, beta and target differences exactlyZERO. This measured equality is conditional on the private-book contract and does not apply to a system where expert states receive outer-account feedback. All such checks passed BEFORE evaluation opened. Source/CP/stream hashes bind these comparisons; selected logs and private action/account receipts are retained per seed.

## Preflight and timeline

27 narrow tests PASS (7 new gate tests,6 e2e,9 numeric self-financing,5 previous marginal evidence). Tests deliberately inject unavailable quotes/release times and future score rows; the pipeline rejects them. Current-row outcomes cannot affect current inputs/targets; future feature mutation leaves past decisions unchanged. A deliberately discontinuous-price test first exposed the expected ledger rejection; its fixture was split into rejection and valid-prefix assertions before preflight lock. No market gate outcome informed that test change. Numeric gradient direction, exact net objective including fees, seed reproducibility, beta/cap/delta, terminal and cash conservation pass. During the first technical training attempt, inspection found numpy integer/boolean stream metadata serialized as strings. The run was stopped BEFORE any2020 evaluation, preserved under run/, and a lossless native-type conversion plus JSON roundtrip/replay test was committed and relocked. No formula, optimizer, split, threshold or selection criterion changed; restart uses identical seeds/configuration. AMENDMENT_NATIVE_TYPES and its receipt document this technical restart, including preserved checkpoints and runtime limits. Only run_native_types is the completed result; no cherry-picking between attempts.

Expert scaler train-only moments are recomputed exactly for verification, future-feature mutation cannot change them; it is not replaced. All25 frozen CP hashes/seed/epoch identities and prior selection criteria match. Four chronological intervals have916/252/125/128 executions. Each gate scaler is reverified from stored fit inputs; all selected optimizer/checkpoint and validation histories pass saved audit.

At decision d23:30 New York, close d and modeled fees are complete. Score uses intervals through d, never next-close d+1 outcomes. Three options features at d retain strictly earlier quote session, original quote clock, assumed23:00 completion/next-SPY-session00:00 eligibility, age<=7days. The assumed availability contract is checked per decision. Vendor delivery/revision remains UNKNOWN; quote timestamps are not vendor receipts. Adjusted-price retrieval-vintage and historical close timing assumptions remain. No historical point-in-time certification.

## Selected gate checkpoints and fit runtime

|   seed |   best_step |   fit_objective |   validation_wealth |   validation_sharpe |       seconds | parity     |
|-------:|------------:|----------------:|--------------------:|--------------------:|--------------:|:-----------|
|     11 |          20 |    -0.023405637 |     10687.991145693 |         2.238270515 |  93.839543800 | EXACT_ZERO |
|     22 |          20 |     0.006306044 |     10262.081559023 |         0.826829054 | 148.679636800 | EXACT_ZERO |
|     33 |          20 |    -0.009442509 |      9900.021953373 |        -0.416217126 | 242.683365800 | EXACT_ZERO |
|     44 |          20 |    -0.007565708 |     10666.601211148 |         1.662032783 | 343.053966800 | EXACT_ZERO |
|     55 |          20 |    -0.042424309 |     11812.104173356 |         3.849244612 | 366.163249600 | EXACT_ZERO |

Complete optimizer state and history saved at each step; deterministic training can resume after the last completed step. Initial step0 is allowed by preregistration, not a separately searched model. All5 seed-specific gate checkpoints/scalers were locked before2020 evaluation; no failed seed replacement.

## Candidate by fold and seed

|        fold |         seed |      sessions |    final_wealth |       sharpe |      sortino |   max_drawdown |   gross_dollar_pnl |   transaction_cost |    turnover |   beta_mean |
|------------:|-------------:|--------------:|----------------:|-------------:|-------------:|---------------:|-------------------:|-------------------:|------------:|------------:|
| 0.000000000 | 11.000000000 | 125.000000000 | 10975.507901108 |  2.532019786 |  3.784773024 |   -0.031000896 |     1038.819559372 |       63.311658264 | 0.048385074 | 0.085599104 |
| 0.000000000 | 22.000000000 | 125.000000000 | 10415.382269822 |  1.194205640 |  1.367737617 |   -0.053008106 |      467.776887649 |       52.394617827 | 0.041113860 | 0.084380375 |
| 0.000000000 | 33.000000000 | 125.000000000 | 10088.659899789 |  0.276567446 |  0.388228372 |   -0.064035291 |      149.506971033 |       60.847071243 | 0.047578976 | 0.082928765 |
| 0.000000000 | 44.000000000 | 125.000000000 | 10756.211330040 |  1.548128100 |  1.959431115 |   -0.057204803 |      818.239133635 |       62.027803595 | 0.048821720 | 0.084314128 |
| 0.000000000 | 55.000000000 | 125.000000000 | 10594.616754695 |  1.412453585 |  1.669301426 |   -0.062664985 |      647.380297771 |       52.763543076 | 0.041402835 | 0.080526058 |
| 1.000000000 | 11.000000000 | 128.000000000 |  9821.978233390 | -1.435841739 | -1.749457270 |   -0.030494081 |     -122.958863331 |       55.062903278 | 0.043325606 | 0.084454229 |
| 1.000000000 | 22.000000000 | 128.000000000 | 10206.527845725 |  1.670428469 |  3.108653310 |   -0.013469789 |      244.484953695 |       37.957107969 | 0.029439692 | 0.085268077 |
| 1.000000000 | 33.000000000 | 128.000000000 | 10076.512938939 |  0.526805460 |  0.944651061 |   -0.024129350 |      147.708053333 |       71.195114394 | 0.055873125 | 0.082928637 |
| 1.000000000 | 44.000000000 | 128.000000000 | 10222.370557930 |  0.842214819 |  0.963035229 |   -0.058082639 |      282.662657109 |       60.292099178 | 0.046434352 | 0.078424643 |
| 1.000000000 | 55.000000000 | 128.000000000 | 10445.718093979 |  1.486485603 |  1.837479424 |   -0.054888583 |      491.976450572 |       46.258356593 | 0.035390981 | 0.081729526 |

## All comparator fold means

|   fold | model              |    final_wealth |      sharpe |     sortino |   max_drawdown |   gross_dollar_pnl |   transaction_cost |    turnover |   beta_mean |
|-------:|:-------------------|----------------:|------------:|------------:|---------------:|-------------------:|-------------------:|------------:|------------:|
|      0 | Constant15         | 10597.335750187 | 1.449120386 | 1.922108750 |   -0.052771029 |      653.219199038 |       55.883448851 | 0.043543961 | 0.150000000 |
|      0 | Fixed50_50         | 10528.535688072 | 1.319703787 | 1.725282692 |   -0.054944534 |      590.080555835 |       61.544867762 | 0.048092896 | 0.000000000 |
|      0 | MetaCap0.15        | 10606.238307271 | 1.472139899 | 1.949035567 |   -0.052651963 |      663.740400488 |       57.502093218 | 0.044791079 | 0.130990699 |
|      0 | OptionsEnsemble    | 10938.165780259 | 1.620312088 | 2.151014519 |   -0.054371280 |     1003.576136804 |       65.410356545 | 0.050090625 | 1.000000000 |
|      0 | TrainOnlyNetGate15 | 10566.075631091 | 1.392674911 | 1.833894311 |   -0.053582816 |      624.344569892 |       58.268938801 | 0.045460493 | 0.083549686 |
|      1 | Constant15         | 10163.682564480 | 0.674677318 | 1.092567926 |   -0.035384569 |      215.110591967 |       51.428027487 | 0.039967431 | 0.150000000 |
|      1 | Fixed50_50         | 10141.723439749 | 0.528357696 | 0.897829618 |   -0.037503505 |      198.863487617 |       57.140047868 | 0.044438893 | 0.000000000 |
|      1 | MetaCap0.15        | 10167.177403106 | 0.692415563 | 1.124122327 |   -0.035405389 |      220.338688866 |       53.161285760 | 0.041303113 | 0.130302925 |
|      1 | OptionsEnsemble    | 10249.323635842 | 1.039276859 | 1.546763769 |   -0.029821619 |      305.820834389 |       56.497198546 | 0.043758965 | 1.000000000 |
|      1 | TrainOnlyNetGate15 | 10154.621533993 | 0.618018523 | 1.020872351 |   -0.036212888 |      208.774650275 |       54.153116283 | 0.042092751 | 0.082561022 |

## Equal-fold-within-seed mean +/- sample SD(ddof1)

| model              | final_wealth                | sharpe                | sortino               | max_drawdown           | gross_dollar_pnl          | transaction_cost       | turnover              | beta_mean             |
|:-------------------|:----------------------------|:----------------------|:----------------------|:-----------------------|:--------------------------|:-----------------------|:----------------------|:----------------------|
| Constant15         | 10380.509157 +/- 177.247117 | 1.061899 +/- 0.487095 | 1.507338 +/- 0.625450 | -0.044078 +/- 0.012952 | 434.164896 +/- 174.449209 | 53.655738 +/- 7.704295 | 0.041756 +/- 0.006068 | 0.150000 +/- 0.000000 |
| Fixed50_50         | 10335.129564 +/- 176.921368 | 0.924031 +/- 0.522079 | 1.311556 +/- 0.627707 | -0.046224 +/- 0.013392 | 394.472022 +/- 172.780828 | 59.342458 +/- 9.497901 | 0.046266 +/- 0.007471 | 0.000000 +/- 0.000000 |
| MetaCap0.15        | 10386.707855 +/- 163.115990 | 1.082278 +/- 0.447918 | 1.536579 +/- 0.557344 | -0.044029 +/- 0.013084 | 442.039545 +/- 159.830849 | 55.331689 +/- 8.774459 | 0.043047 +/- 0.006874 | 0.130647 +/- 0.010094 |
| OptionsEnsemble    | 10593.744708 +/- 309.169536 | 1.329794 +/- 0.457038 | 1.848889 +/- 0.761458 | -0.042096 +/- 0.016021 | 654.698486 +/- 309.031589 | 60.953778 +/- 5.028729 | 0.046925 +/- 0.004290 | 1.000000 +/- 0.000000 |
| TrainOnlyNetGate15 | 10360.348583 +/- 175.523411 | 1.005347 +/- 0.497261 | 1.427383 +/- 0.614767 | -0.044898 +/- 0.013152 | 416.559610 +/- 172.143634 | 56.211028 +/- 8.606004 | 0.043777 +/- 0.006774 | 0.083055 +/- 0.001843 |

SUMMARY.csv also retains separate-fold sample SD. Five seeds are not five market histories; separately reset folds are not independent tests. Each book starts10000 USD, same SPY/SH/TLT prices, decision/fill schedule, fee.001, risky cap.70, movement.05, unchanged decrease-first smoothing and terminal cancellation. All4 incumbents exactly match previously frozen logs; no old log drives the new policy.50 daily logs and1265 candidate days are saved and independently checked.

## Unchanged conjunctive gate

|   fold | metric       |      mean_delta |   positive_seeds |   negative_seeds |
|-------:|:-------------|----------------:|-----------------:|-----------------:|
|      0 | final_wealth | 37.539943018591 |                5 |                0 |
|      0 | sharpe       |  0.072971124591 |                5 |                0 |
|      0 | max_drawdown |  0.001361718311 |                3 |                2 |
|      1 | final_wealth | 12.898094244014 |                5 |                0 |
|      1 | sharpe       |  0.089660826422 |                5 |                0 |
|      1 | max_drawdown |  0.001290616571 |                5 |                0 |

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

Equal-fold/seed cost USD: candidate 56.211027541807; Fixed 59.342457815100; Meta incumbent 55.331689489146. Candidate-minus-Meta 0.879338052661. Per-fold mean wealth>Fixed, Sharpe>=Fixed and signed MDD>=Fixed remain separate vetoes; costs must be<=BOTH Fixed and same-run Meta, tolerance1e-12. No old rounded USD ceiling or pooled-mean rescue. Verdict above is final; no further parameter/period exploration.

## Paired uncertainty and accounting

PAIRED_FOLD_SEED includes every seed/fold against Fixed, Constant15, Meta and Options; CI.csv includes shared-day moving blocks10/20/40,2000 draws,RNG11,95%percentile intervals, both folds and equal-fold aggregation. Block20 display (all blocks reported, no block selection):

| fold       | comparator      | metric           |          delta |         ci_low |       ci_high |
|:-----------|:----------------|:-----------------|---------------:|---------------:|--------------:|
| equal_fold | Fixed50_50      | final_wealth     |   25.219018631 |   10.911999400 |  48.462767547 |
| equal_fold | Fixed50_50      | sharpe           |    0.081315976 |    0.029839077 |   0.138558879 |
| equal_fold | Fixed50_50      | max_drawdown     |    0.001326167 |    0.000416510 |   0.002227451 |
| equal_fold | Fixed50_50      | transaction_cost |   -3.131430273 |   -3.803136878 |  -2.366537817 |
| equal_fold | MetaCap0.15     | final_wealth     |  -26.359272646 |  -48.315832923 | -12.735011801 |
| equal_fold | MetaCap0.15     | sharpe           |   -0.076931014 |   -0.130420727 |  -0.022985070 |
| equal_fold | MetaCap0.15     | max_drawdown     |   -0.000869176 |   -0.001641771 |   0.000023145 |
| equal_fold | MetaCap0.15     | transaction_cost |    0.879338053 |   -0.035461629 |   1.716477023 |
| equal_fold | Constant15      | final_wealth     |  -20.160574792 |  -39.728831265 |  -6.060150003 |
| equal_fold | Constant15      | sharpe           |   -0.056552135 |   -0.108600162 |  -0.015242601 |
| equal_fold | Constant15      | max_drawdown     |   -0.000820053 |   -0.001780233 |  -0.000053752 |
| equal_fold | Constant15      | transaction_cost |    2.555289373 |    2.031689854 |   3.111042156 |
| equal_fold | OptionsEnsemble | final_wealth     | -233.396125509 | -524.538533055 | -65.286564475 |
| equal_fold | OptionsEnsemble | sharpe           |   -0.324447757 |   -0.852690884 |   0.000386925 |
| equal_fold | OptionsEnsemble | max_drawdown     |   -0.002801402 |   -0.007348073 |   0.011347047 |
| equal_fold | OptionsEnsemble | transaction_cost |   -4.742750004 |  -10.472804470 |  -1.575450852 |
| 0          | Fixed50_50      | final_wealth     |   37.539943019 |   11.254878606 |  80.508901524 |
| 0          | Fixed50_50      | sharpe           |    0.072971125 |   -0.008860384 |   0.150109511 |
| 0          | Fixed50_50      | max_drawdown     |    0.001361718 |    0.000090875 |   0.003116554 |
| 0          | Fixed50_50      | transaction_cost |   -3.275928961 |   -4.084677042 |  -2.347866556 |
| 0          | MetaCap0.15     | final_wealth     |  -40.162676180 |  -78.853516166 | -17.317115585 |
| 0          | MetaCap0.15     | sharpe           |   -0.079464988 |   -0.159321043 |  -0.010722298 |
| 0          | MetaCap0.15     | max_drawdown     |   -0.000930853 |   -0.002447324 |   0.000326940 |
| 0          | MetaCap0.15     | transaction_cost |    0.766845583 |   -0.345054201 |   1.588300897 |
| 0          | Constant15      | final_wealth     |  -31.260119096 |  -68.172435575 |  -6.774991641 |
| 0          | Constant15      | sharpe           |   -0.056445475 |   -0.121929621 |  -0.005890136 |
| 0          | Constant15      | max_drawdown     |   -0.000811787 |   -0.002506455 |   0.000357449 |
| 0          | Constant15      | transaction_cost |    2.385489950 |    1.650425712 |   3.109543542 |
| 0          | OptionsEnsemble | final_wealth     | -372.090149168 | -918.816693719 | -68.455787046 |
| 0          | OptionsEnsemble | sharpe           |   -0.227637177 |   -0.828133543 |   0.208386567 |
| 0          | OptionsEnsemble | max_drawdown     |    0.000788464 |   -0.009586304 |   0.022535748 |
| 0          | OptionsEnsemble | transaction_cost |   -7.141417744 |  -15.854920587 |  -1.018653553 |
| 1          | Fixed50_50      | final_wealth     |   12.898094244 |    1.988571475 |  26.051918501 |
| 1          | Fixed50_50      | sharpe           |    0.089660826 |    0.017480027 |   0.169423174 |
| 1          | Fixed50_50      | max_drawdown     |    0.001290617 |    0.000239002 |   0.002205797 |
| 1          | Fixed50_50      | transaction_cost |   -2.986931585 |   -4.076127156 |  -1.790909213 |
| 1          | MetaCap0.15     | final_wealth     |  -12.555869113 |  -31.505345779 |   1.309190623 |
| 1          | MetaCap0.15     | sharpe           |   -0.074397040 |   -0.142301254 |   0.000764781 |
| 1          | MetaCap0.15     | max_drawdown     |   -0.000807499 |   -0.001501813 |   0.000162725 |
| 1          | MetaCap0.15     | transaction_cost |    0.991830522 |   -0.387881521 |   2.398979895 |
| 1          | Constant15      | final_wealth     |   -9.061030487 |  -21.732447390 |   2.933090841 |
| 1          | Constant15      | sharpe           |   -0.056658796 |   -0.133867443 |   0.000761810 |
| 1          | Constant15      | max_drawdown     |   -0.000828319 |   -0.001769151 |  -0.000032167 |
| 1          | Constant15      | transaction_cost |    2.725088795 |    1.925167318 |   3.511660722 |
| 1          | OptionsEnsemble | final_wealth     |  -94.702101849 | -251.297585638 |  40.403958897 |
| 1          | OptionsEnsemble | sharpe           |   -0.421258336 |   -1.255684777 |   0.051211467 |
| 1          | OptionsEnsemble | max_drawdown     |   -0.006391269 |   -0.010579680 |   0.004882699 |
| 1          | OptionsEnsemble | transaction_cost |   -2.344082264 |   -8.301864429 |   0.750838710 |

CI is conditional on fitted realized paths, not a fresh policy rerun on resampled markets, selection correction or independent superiority proof. Gross dollar P&L=sum(units_before*price_change), and net wealth change=P&L-fees. Adding fees to terminal wealth does NOT yield a zero-cost policy or gross compounded wealth. The paired gross-dollar-P&L CI uses joint reconstructed wealth and cost draws; it is observed-path accounting, not causal raw-options information attribution. Candidate beta distribution/change counts are in BETA_DIAGNOSTIC and every daily log.

## Evidence and reproducibility

Final resumed invocation runtime 1160.161s includes input checks, the unfinished seed33 steps, seeds44/55, remaining joint parity, the sole evaluation and bootstrap. Seeds11/22 were reused from completed fits. Recorded step-level time over all5 seeds is 811.173s; it overlaps invocation timers and must not be added to them. Total active wall time across interruptions was not continuously measured and is UNKNOWN. The preserved, discarded serialization attempt recorded 101.006s of step work separately. RUNTIME_LINEAGE.json gives each timer scope and commit lineage. PREFLIGHT and VERIFICATION provide separate test/saved-audit runtimes.373 original hashes,25 frozen SF checkpoint hashes and 3501 protected paths MATCH. New5 gate checkpoints are separate from old25 experts. CONFIG_LOCK, CHECKPOINT_AUDIT, GATE_CHECKPOINT_AUDIT, LOG_MANIFEST and output manifest bind provenance. No old artifact changed.

Use RERUN_NATIVE_TYPES.ps1 with a NEW directory; it tests then executes the sole locked protocol under CONFIG_LOCK_NATIVE_TYPES.json. The initial RERUN.ps1/CONFIG_LOCK.json are preserved technical-attempt evidence. Report command: python -m training.repair.train_only_netgate_report --root NEW_RUN --doc NEW_REPORT. Training resumes only completed steps under identical identity; an evaluation-opening receipt cannot be overwritten or silently reopened. Final Git handoff SHA is the commit containing this report, distinct from the locked source SHA above.

INDEPENDENT_TEST_BLOCKED persists: vendor delivery/revision/rights and an audited unused common options/equity interval are still absent.2023/2024 are not assumed independent and2025 stays closed. Any favourable result is DEVELOPMENT_CANDIDATE_ONLY, not paper evidence of confirmed superiority; any failed guard is NO_CANDIDATE. Word/Table2 unchanged.


Saved optimizer resume verification is in RESUME_VERIFICATION.json: one recorded TRAIN update per seed is restored and reproduced exactly; this is not another evaluation or checkpoint selection. Overlapping steps of the metadata-repair restart are also checked for identical parameters, objective and validation metrics.
