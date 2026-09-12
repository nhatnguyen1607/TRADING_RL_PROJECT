# Phase 5 MetaGate development results

Verdict: NO_CANDIDATE_FOR_LOCKBOX. No G2-G5 candidate passes the preregistered development gate; 2025 remains closed. No final candidate lock is authorized by these results.

ORIGINAL_RESEARCH_HEAD_SHA=40da5866d145765e2d21c0c2dbfde036a1bc9fff. The historical baseline is unchanged. All numbers below describe upgraded development evidence only.

## Reproducibility and provenance

160/160 prefix expert fits and 425/425 test runs verify: 85 per fold across all five folds, 10 seeds for each stochastic method and one deterministic run per classical method/fold. All frozen selection sources verify. No expert retraining, development rerun, changed seed, fold, hyperparameter or model calculation was needed for this reporting repair.

Authoritative Panel A SHA256: 6272bdfa13104f898262abdcbe6851adc5b1b58007071304f99452dc3c06fcea. Preregistration SHA256: a02f7254801d1e3344d5dc51d773029dfbd8ed9e9aaa537b673081ee095a6be3. Seeds: 42,7,13,21,37,61,73,89,101,137. Primary proportional cost: 0.001. Development tests cover 2020-2024 only.

The first automatic report completed successfully. Its later rerun failed because pandas' default CSV parser did not preserve binary float values before serialization. Classification: FLOAT_SERIALIZATION_DIFFERENCE; scientific impact: NUMERICAL_PRESENTATION_ONLY. The old table05 remains valid and byte-preserved; it is not superseded as invalid evidence. Old and correctly regenerated SHA256 both equal d67a3bb5153e5f9bf76c4578705f1d2a19c6bf8c69dfcabeecd735fb3340d304. Maximum default-parser error was 1.7763568394002505e-15; no sign, zero inclusion, evidence level, gate or ranking changes.

Report fix: round-trip float parsing and separate report_v2_deterministic output namespace. Bootstrap mathematics unchanged: moving contiguous blocks of 20, 1000 samples, preregistered seed 42, shared temporal indices across seeds/methods within each fold, equal fold weights. Fold/seed keys are sorted and dates checked for chronological uniqueness. Statistical calculation is serial; multiprocessing does not reorder its aggregation. No statistical seed search.

## Aggregate results

Equal-fold means of per-run metrics. Returns, drawdown and daily L1 turnover are fractions; costs and wealth are USD for initial capital 10000 per run. Mean maximum drawdown is the mean of run drawdowns, not a stitched-path drawdown. The aggregate CSV also gives run medians, standard deviations and fold-cluster CIs.

| model | total_return | sharpe | sortino | max_drawdown | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- | --- |
| AC | -0.011035 | -0.059366 | -0.193245 | -0.084939 | 0.008954 | 22.567490 |
| BuyHold | 0.107522 | 1.120032 | 1.545011 | -0.115388 | 0.002782 | 7.014003 |
| DQN | -0.017771 | -0.025034 | 0.009928 | -0.104668 | 0.098773 | 245.676031 |
| EqualWeight | -0.002210 | -0.054396 | -0.175490 | -0.046789 | 0.002782 | 6.997103 |
| G0 | -0.013370 | -0.107940 | -0.150557 | -0.073914 | 0.052208 | 130.271155 |
| G1 | -0.021628 | -0.294439 | -0.420873 | -0.079698 | 0.075644 | 188.140706 |
| G2 | -0.014867 | -0.131245 | -0.185481 | -0.074868 | 0.056223 | 140.167136 |
| G3 | -0.018513 | -0.142855 | -0.194903 | -0.079464 | 0.051699 | 127.838758 |
| G4 | -0.016720 | -0.124000 | -0.156916 | -0.077059 | 0.049174 | 122.071176 |
| G5 | -0.015630 | -0.093596 | -0.134478 | -0.076958 | 0.047921 | 118.743127 |
| MinVariance | 0.010803 | 1.940801 | 3.425839 | -0.010668 | 0.006406 | 16.162565 |
| RiskParity | 0.026770 | 0.626258 | 1.208101 | -0.024993 | 0.019097 | 48.223217 |
| VolTarget | -0.002210 | -0.054396 | -0.175490 | -0.046789 | 0.002782 | 6.997103 |

G5 improves mean Sharpe over historical adaptive G1, but does not establish superiority over fixed G0. All G0-G5 mean development net returns are negative. BuyHold and MinVariance provide stronger classical comparisons on this panel; the MetaGate is not supported as a successful new main method. No results are discarded or tuned away.

## Paired comparisons

Sharpe deltas and 95% paired moving-block intervals:

| comparison | delta | ci_low | ci_high | samples | seed |
| --- | --- | --- | --- | --- | --- |
| G1_vs_G0 | -0.186499 | -0.375176 | -0.035006 | 1000 | 42 |
| G2_vs_G0 | -0.023305 | -0.085520 | 0.017872 | 1000 | 42 |
| G3_vs_G2 | -0.011610 | -0.099324 | 0.104430 | 1000 | 42 |
| G4_vs_G3 | 0.018855 | -0.097873 | 0.115714 | 1000 | 42 |
| G5_vs_G0 | 0.014344 | -0.079510 | 0.119168 | 1000 | 42 |
| G5_vs_G1 | 0.200842 | 0.035007 | 0.413911 | 1000 | 42 |
| G5_vs_G4 | 0.030403 | -0.030813 | 0.110848 | 1000 | 42 |

G5 vs G0: favorable median paired Sharpe in 2/5 folds; median paired daily turnover delta -0.0090648759; median paired absolute drawdown delta +0.0015411552; evidence INSUFFICIENT. G5 vs G1: 4/5 favorable folds; turnover delta -0.0321529745; absolute drawdown delta -0.0056510228; evidence STRONG under the fixed descriptive development rubric. These median risk/cost deltas differ from equal-fold mean bootstrap deltas.

## Development success gate

| model | positive_median_sharpe_vs_G0 | positive_median_sharpe_vs_G1 | positive_folds_vs_G0 | positive_folds_vs_G1 | turnover | drawdown | validation_feasible | integrity | passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G2 | False | True | False | True | True | True | True | True | False |
| G3 | False | True | False | True | True | True | True | True | False |
| G4 | False | True | False | True | True | True | True | True | False |
| G5 | True | True | False | True | True | True | True | True | False |

All four variants fail the required >=3 positive fold medians against G0. G2-G4 additionally fail positive median paired Sharpe against G0. G5 meets the other criteria. Thresholds and ranking rule were not relaxed. Selected candidate: NONE. FINAL_METHOD_CANDIDATE_LOCK: absent. GO_NO_GO=NO_GO.

## Per-fold and multi-seed evidence

Median Sharpe across 10 seeds per stochastic method; classical methods have one run per fold:

| model | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | --- | --- | --- | --- | --- |
| AC | 0.536048 | -0.371633 | -1.295001 | 0.285296 | 0.095787 |
| BuyHold | 0.639565 | 1.979447 | -0.674690 | 1.766151 | 1.889687 |
| DQN | -0.266526 | -0.044209 | -0.752034 | 1.000212 | 0.526798 |
| EqualWeight | 0.725451 | -0.255828 | -1.464109 | 0.557682 | 0.164821 |
| G0 | -0.356109 | 0.004485 | -1.088632 | 0.724685 | 0.412170 |
| G1 | 0.093044 | -0.430346 | -1.224371 | 0.396728 | 0.169186 |
| G2 | -0.289880 | -0.063026 | -1.149080 | 0.674970 | 0.306263 |
| G3 | -0.253711 | -0.092254 | -1.076443 | 0.628059 | 0.336724 |
| G4 | -0.281424 | -0.206588 | -1.047170 | 0.777829 | 0.260190 |
| G5 | -0.280642 | 0.143990 | -1.018476 | 0.688184 | 0.336200 |
| MinVariance | 0.320253 | -1.135378 | -0.465742 | 5.913223 | 5.071647 |
| RiskParity | 1.451300 | -0.761704 | -1.272648 | 2.666687 | 1.047654 |
| VolTarget | 0.725451 | -0.255828 | -1.464109 | 0.557682 | 0.164821 |

Per-fold seed standard deviations are in tables/table04_seed_dispersion.csv; aggregate run standard deviations and fold-cluster CIs are in metrics/aggregate.csv. Fifty fold/seed runs are not fifty independent market histories. Five market folds limit uncertainty assessment. Four interrupted expert attempts were preserved with technical-failure receipts and replaced; no completed expert was retrained. Shared-prediction orchestration races were repaired without changing model outputs or frozen selections.

## Alpha diagnostics

Means across the 50 run diagnostics; std_alpha is average within-run alpha SD, not pooled SD:

| model | mean_alpha | std_alpha | mean_abs_delta | boundary_hit_rate | AC_preference | DQN_preference | near_half_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 0.500000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| G1 | 0.492218 | 0.216728 | 0.052329 | 0.762676 | 0.472681 | 0.507207 | 0.032417 |
| G2 | 0.516198 | 0.057195 | 0.010870 | 0.000000 | 0.561005 | 0.359503 | 0.171663 |
| G3 | 0.520047 | 0.095401 | 0.003084 | 0.363862 | 0.528141 | 0.392366 | 0.113516 |
| G4 | 0.547856 | 0.102315 | 0.003268 | 0.394757 | 0.574855 | 0.345653 | 0.098063 |
| G5 | 0.555004 | 0.098340 | 0.002925 | 0.496458 | 0.574148 | 0.346360 | 0.097926 |

G5 reaches an alpha boundary about 49.65% of the time, prefers AC about 57.41% and remains within 0.01 of 0.5 about 9.79%. These reveal frequent saturation, not a fixed 50/50 collapse. Alpha describes the arriving blend; asset smoothing can make executed portfolio weights differ from the raw two-expert mixture. Coefficients/M1 logit sensitivities are retained in diagnostics/context_coefficients_and_sensitivity.csv; relation plots are descriptive associations, not causal attribution.

## Friction replay

Median metrics at fixed selected targets, without feedback-policy retraining or reselection:

| model | fee | sharpe | total_return | turnover | max_drawdown |
| --- | --- | --- | --- | --- | --- |
| G0 | 0.001000 | -0.018233 | -0.001177 | 0.053508 | -0.064636 |
| G0 | 0.001500 | -0.170546 | -0.007441 | 0.053508 | -0.067226 |
| G0 | 0.002000 | -0.315343 | -0.013661 | 0.053508 | -0.068471 |
| G1 | 0.001000 | -0.245881 | -0.014171 | 0.076057 | -0.063469 |
| G1 | 0.001500 | -0.353523 | -0.024587 | 0.076057 | -0.064752 |
| G1 | 0.002000 | -0.464858 | -0.034228 | 0.076057 | -0.070505 |
| G2 | 0.001000 | -0.151751 | -0.008843 | 0.054967 | -0.062078 |
| G2 | 0.001500 | -0.231770 | -0.014515 | 0.054967 | -0.063414 |
| G2 | 0.002000 | -0.365943 | -0.021305 | 0.054967 | -0.064748 |
| G3 | 0.001000 | -0.125167 | -0.010433 | 0.045940 | -0.069652 |
| G3 | 0.001500 | -0.291357 | -0.015758 | 0.045940 | -0.071553 |
| G3 | 0.002000 | -0.451231 | -0.020662 | 0.045940 | -0.073425 |
| G4 | 0.001000 | -0.108650 | -0.011446 | 0.043608 | -0.066785 |
| G4 | 0.001500 | -0.216943 | -0.015225 | 0.043608 | -0.068587 |
| G4 | 0.002000 | -0.318387 | -0.020507 | 0.043608 | -0.071222 |
| G5 | 0.001000 | -0.044200 | -0.005550 | 0.041164 | -0.065991 |
| G5 | 0.001500 | -0.136927 | -0.012211 | 0.041164 | -0.066686 |
| G5 | 0.002000 | -0.227458 | -0.016943 | 0.041164 | -0.067380 |

## Artifacts and limitations

Canonical versioned outputs: artifacts/upgrade_v1/metagate/report_v2_deterministic/. Full metrics, ten tables, paired statistics, alpha/context/friction diagnostics, figures and PHASE5_DEVELOPMENT_RECEIPT.json are retained there. Forensic evidence and repeat-test receipts: artifacts/upgrade_v1/metagate/report_audit_20260912/. Original reports remain untouched.

G6 official evidence remains BLOCKED_BY_OPTIONS_PROVENANCE. Latest-retrieval macro vintage is not point-in-time revision history; daily close execution is approximate. CPU-trained experts used the frozen fixed-epoch schedule. This is conditional development evidence, not confirmatory holdout evidence. No claim of 2025 strategy performance is made. FINAL_LOCKBOX_2025=CLOSED; strategy_metric_access_count=0. No push.

Validation: all 44 V1 tests pass. Full report generated twice with 21 byte-identical CSVs and 7235 original files hash-preserved. Isolated paired-statistics repeat artifacts are retained in the forensic directory. Official gate fits: 350.
