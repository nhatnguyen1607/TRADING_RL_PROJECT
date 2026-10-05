# Historical five-seed diagnostic

PASS_WITH_LIMITATIONS. All 25 selected checkpoints and 40 saved logs replayed; actions, net equity, net returns, turnover and cost match. Original exploratory period: 360 sessions 2021-07-28-2022-12-29. No candidate cap was evaluated on this period. No expert retraining.

| model           |   wealth_mean |   wealth_sd |   Sharpe_mean |   Sharpe_sd |   MDD_mean |   turnover_mean |   cost_mean |   net_return_mean |
|:----------------|--------------:|------------:|--------------:|------------:|-----------:|----------------:|------------:|------------------:|
| AC              |   8617.875046 |  566.487882 |     -1.154147 |    0.259875 |  -0.176751 |        0.030389 |  101.665726 |         -0.138212 |
| DQN             |   9054.486741 |  507.160976 |     -0.843878 |    0.454182 |  -0.141466 |        0.094885 |  324.965854 |         -0.094551 |
| Fixed 50_50      |   8882.841305 |  483.948917 |     -1.147786 |    0.266297 |  -0.148689 |        0.051410 |  175.813328 |         -0.111716 |
| MetaOptions     |   8918.679399 |  444.746263 |     -1.176179 |    0.291863 |  -0.143558 |        0.048244 |  165.246567 |         -0.108132 |
| OptionsDQN      |   9229.212501 |  801.407313 |     -0.666896 |    0.727157 |  -0.131253 |        0.093444 |  323.087834 |         -0.077079 |
| OptionsEnsemble |   9383.527642 |  385.890453 |     -0.611247 |    0.432583 |  -0.114851 |        0.050264 |  176.063231 |         -0.061647 |
| OptionsPPO      |   9472.593246 |  372.723935 |     -0.357359 |    0.144368 |  -0.116059 |        0.019500 |   69.320005 |         -0.052741 |
| SAC             |   8696.088928 |   80.397691 |     -1.250405 |    0.165255 |  -0.158848 |        0.084169 |  283.262240 |         -0.130391 |

Options Ensemble exceeds MetaOptions terminal wealth in all five seeds. Meta minus Fixed is +35.838094 USD in mean wealth but -0.028393 mean net Sharpe; the user goal is therefore not met by the incumbent on this observed path.

|   seed |   beta_mean |   beta_min |   beta_max |   cap_hits |   delta_blocks |   risky_blocks |
|-------:|------------:|-----------:|-----------:|-----------:|---------------:|---------------:|
|     11 |    0.134291 |   0.000145 |   0.150000 | 296.000000 |       5.000000 |       0.000000 |
|     22 |    0.120577 |   0.000022 |   0.150000 | 265.000000 |       7.000000 |       0.000000 |
|     33 |    0.119500 |   0.000001 |   0.150000 | 255.000000 |      15.000000 |       0.000000 |
|     44 |    0.144117 |   0.006448 |   0.150000 | 333.000000 |       4.000000 |       0.000000 |
|     55 |    0.141629 |   0.012972 |   0.150000 | 319.000000 |       4.000000 |       0.000000 |

The cap binds 1468/1800 (81.56%) rows, including the five-observation warmup each seed. Counts retain terminal beta but exclude cancelled terminal orders from actual constraint-block counts. There are 35 asset-delta blocking sessions across seeds and zero outer risky-cap blocking sessions (zero executed outer weights at 0.70). A cap-hit alone does not prove a profitable alternative. Full daily uncapped softmax, beta and constraint flags: BETA_CONSTRAINT_DAILY.csv.

Exact realized-path attribution relative to Options Ensemble:

|        seed |   mixing_log_growth |   smoothing_log_growth |   cost_log_growth |   total_log_ratio |
|------------:|--------------------:|-----------------------:|------------------:|------------------:|
| 11.00000000 |         -0.03394896 |            -0.00025308 |        0.00203577 |       -0.03216628 |
| 22.00000000 |         -0.09918349 |            -0.00057943 |       -0.00565842 |       -0.10542134 |
| 33.00000000 |         -0.03075858 |             0.00070517 |       -0.00114342 |       -0.03119683 |
| 44.00000000 |         -0.00607756 |            -0.00016166 |        0.00295525 |       -0.00328397 |
| 55.00000000 |         -0.08910505 |            -0.00007104 |        0.00544717 |       -0.08372892 |

For each day, raw outer target is (1-beta)*Fixed executed weights + beta*Options executed weights. The previous raw target minus Options held weights contributes the mixing gross-return gap; actual Meta held weights minus previous raw target contributes the smoothing gap. Multiply each by the common log-return secant slope, then add log(1-cost_Meta)-log(1-cost_Options). Their sum equals log(terminal Meta/terminal Options) to 1e-11. This is an additive pathwise accounting attribution, not a rerun of an unconstrained counterfactual. Costs are multiplicative fractions; dollar cost differences alone are not wealth attribution.

Mixing contribution is negative for every seed; smoothing has much smaller magnitude and is slightly positive for seed 33. Fee effects vary in sign and cannot explain the main shortfall. This supports dilution of the better-performing options path as the dominant observed accounting mechanism, not an out-of-sample causal promise that raising cap improves wealth or Sharpe. All means are below initial USD 10,000. Existing beta formula, smoothing and risk limits are retained for validation.

Options delivery/revision timestamps remain UNKNOWN; clocks and assumed availability are not historical point-in-time proof. Table2 and original evidence remain unchanged.

Final validation selection: both registered higher caps fail the cost guard, so0.15 is retained. See REPORT.md, PREREGISTRATION.md, VALIDATION_ELIGIBILITY.csv and the complete per-seed/paired-bootstrap files. No independent holdout evaluation.
