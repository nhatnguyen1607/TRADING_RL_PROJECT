# Gen3 post-development ensemble diagnostic

VERDICT=DIAGNOSTIC_COMPLETE_NO_GEN3_CANDIDATE

Diagnostic-only inspection of existing development artifacts; no training, new policy allocation, alpha optimization, threshold search, MetaGate implementation or 2025 access. Allowed changes are this document, DECISION_LOG.md and TASK_STATUS.md. ORIGINAL_RESEARCH_HEAD_SHA=40da5866d145765e2d21c0c2dbfde036a1bc9fff remains immutable.

## 1. Evidence and scope

Frozen research runner:984e2196b7d35d85faccdd9bbbeecf80aed0ebfc. Manifest:355681f438bf346a3bbd112318e446e20a8f6f9d8b79dd9277e7182f2e4022ee. Experiment:artifacts/upgrade_v1/gen3_hold_dqn/generation3_hold_dqn_v1. The later documentation commit does not replace this experiment code identity.

Verified100 COMPLETE fits (50 primary,50 HOLD_ONLY) using RunRegistry/completion-file hashes, training completion references,375 existing evaluation records and50 additional frozen AC streams. Recomputed canonical metrics from425 saved ledgers; all375 reported records agree to1e-12. Both report directories match all25 hashes in REPORT_REPRODUCIBILITY.json (PASS). No final candidate lock exists. Coordinator records COMPLETE,100 fits,98 reused on recovery and2 technical replacements; performance retrains0. Expert and ensemble gate objects independently recomputed from per-run ledgers exactly match the immutable summary. This is not a new report run or bootstrap run.

Summary SHA256:285286afa14e4b2e57ddb2a11fe4c9ce99202daeaf4ed91c7daf54ba82702589. The two authorized shutdown replacements were fold4/HOLD_ONLY/seeds101,137; interrupted attempts remain preserved. FINAL_LOCKBOX_2025=CLOSED; strategy_metric_access_count=0. Verification is bounded by stored provenance, date guards and recorded access history, not an independent OS-wide forensic audit.

Source files:report_v1_deterministic/{SUMMARY.json,per_run.csv,hold_per_seed.csv,hold_equal_fold_mean.csv,paired_*.csv}; EXPERIMENT_MANIFEST.json sources; fold0..4_test_index.json; each referenced trades.csv/decisions.csv; TRAINING_COMPLETE.json; REPORT_REPRODUCIBILITY.json. Source logic:gen3_reporting.py:success_gate, statistics.py:paired_bootstrap, accounting.py:ledger_metrics, metagate.py:evaluate_gate, frozen GEN3_HOLD_DQN_PREREGISTRATION.md. No source artifacts were rewritten.

## 2. Definitions and drawdown gate audit

All tables use net total return, Sharpe, Sortino, signed maximum drawdown (negative), mean daily risky-weight L1 turnover and total dollar cost per initial$10,000 run. Return/DD/turnover are fractions unless labelled pp. Fold summaries average10 seeds; overall means give each of5 folds equal weight. MaxDD summaries aggregate per-run MaxDD, not a synthetic stitched equity curve. Positive delta abs(MaxDD) means worse.

DRAWDOWN_GATE_AUDIT=ESTIMAND_DIFFERENCE. Implementation matches the preregistration; no sign bug, gate bug or incorrect field label was found. The absolute-DD paired field is a separate diagnostic, not the ensemble aggregate decision statistic.

- Ensemble aggregate gate:median(absDD_G0V3)<=median(absDD_G0V2). Actual0.05931032308152634 versus0.058289424687249014, deterioration+0.001020898394277326 (+0.10209pp):FAIL.
- Paired diagnostic:median(absDD_G0V3-absDD_G0V2)=-0.0031351359213026564 (-0.31351pp). Different ordering across seeds means median(a-b) is not median(a)-median(b).
- Fold0 ensemble gate:median(absDD_G0V3)-median(absDD_G0V2)=+0.025409845429716027 (+2.54098pp), exceeding2pp:FAIL. Fold0 paired-median deterioration is only about+0.000068; it is deliberately NOT the preregistered ensemble criterion.
- Expert V3-vs-V2 gate instead uses paired-median DD delta:-0.005208634752678409; all fold paired medians<=.02:PASS.
- Legacy paired aggregate guards also fail:V3-vs-V1+0.0008294158853732747;G0V3-vs-G0V1+0.003995195928985562.

WOULD_GEN3_VERDICT_CHANGE=NO. Even if the ensemble aggregate criterion were hypothetically ignored, the actual fold0 guard and both legacy aggregate guards still veto eligibility. No criterion or verdict was changed.

## 3. Expert-to-ensemble transmission

Expert gate PASS is a specific median-based result, not universal risk improvement: mean absolute DQN DD worsens by0.29311pp versusV2, despite paired-median improvement. Per-run and fold data are in the appendices.

For each matched fold/seed, define delta_D=M(DQN_V3)-M(DQN_V2), delta_G=M(G0_V3)-M(G0_V2). Descriptive transmission=delta_G/delta_D; for turnover/cost, equivalently ratio of reductions with both signs reversed. Zero denominators are NA; negative denominators or near-zero gains make ratios unstable. Ratios are neither mixing weights nor causal effects. Do not average individual ratios to obtain the aggregate ratio. Sharpe is nonlinear in the return distribution and not conserved by blending.

| metric | D_mean_delta | G_mean_delta | ratio_of_means | D_median_delta | G_median_delta | ratio_of_medians |
| --- | --- | --- | --- | --- | --- | --- |
| sharpe | 0.02624688 | -0.03837409 | -1.462044 | 0.1229634 | 0.08263195 | 0.6720044 |
| turnover | -0.03566324 | -0.0171866 | 0.4819137 | -0.03368394 | -0.01601793 | 0.4755363 |
| transaction_cost | -90.13393 | -43.14923 | 0.4787235 | -85.89758 | -41.67421 | 0.4851616 |

About48.19% of mean turnover reduction and47.87% of mean cost reduction survive the fixed blend; the median-based ratios are47.55%/48.52%. Mean Sharpe improvement does not survive:expert+0.02625,ensemble-0.03837 (signed ratio-1.462; small denominator). Median Sharpe deltas+0.12296/+0.08263 imply a67.20% descriptive ratio. Both must remain visible. Mean return changes are+0.4440pp expert and+0.2322pp ensemble.

Overall equal-fold levels (including classical baselines):

| model | total_return | sharpe | sortino | max_drawdown | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- | --- |
| AC | -0.01103548 | -0.05936554 | -0.1932455 | -0.08493856 | 0.008954228 | 22.56749 |
| BuyHold | 0.1075215 | 1.120032 | 1.545011 | -0.1153881 | 0.00278224 | 7.014003 |
| DQN_V1 | -0.01777068 | -0.02503435 | 0.009928023 | -0.1046683 | 0.09877268 | 245.676 |
| DQN_V2 | -0.007091671 | 0.07062332 | 0.1680371 | -0.1020484 | 0.08323646 | 207.7738 |
| DQN_V3 | -0.002651631 | 0.0968702 | 0.1967925 | -0.1049795 | 0.04757322 | 117.6399 |
| DQN_V3_HOLD_ONLY | -0.0021286 | 0.1132456 | 0.2114572 | -0.09913784 | 0.06305754 | 157.187 |
| EqualWeight | -0.002210211 | -0.05439649 | -0.1754904 | -0.04678925 | 0.00278224 | 6.997103 |
| G0_V1 | -0.01337023 | -0.1079402 | -0.1505572 | -0.07391435 | 0.0522079 | 130.2712 |
| G0_V2 | -0.008193195 | 0.02925867 | 0.04920273 | -0.07553712 | 0.04482728 | 112.0916 |
| G0_V3 | -0.005871043 | -0.009115418 | -0.0140812 | -0.07760447 | 0.02764068 | 68.9424 |
| MinVariance | 0.01080336 | 1.940801 | 3.425839 | -0.01066846 | 0.006405537 | 16.16256 |
| RiskParity | 0.02676995 | 0.6262579 | 1.208101 | -0.02499318 | 0.0190965 | 48.22322 |
| VolTarget | -0.002210211 | -0.05439649 | -0.1754904 | -0.04678925 | 0.00278224 | 6.997103 |

## 4. AC contribution and complementarity

| fold | model | total_return | sharpe | sortino | max_drawdown | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | AC | 0.003169837 | 0.4151807 | 0.4496159 | -0.1565708 | 0.004392766 | 11.37187 |
| 0 | DQN_V3 | 0.00538469 | 0.1366156 | 0.1839186 | -0.1574393 | 0.04719133 | 119.7103 |
| 0 | G0_V3 | 0.007299333 | 0.159465 | 0.1890126 | -0.127226 | 0.02561003 | 65.8472 |
| 1 | AC | -0.01625211 | -0.2693004 | -0.5018697 | -0.05028628 | 0.01474085 | 37.29127 |
| 1 | DQN_V3 | 0.00934383 | 0.1351996 | 0.2122291 | -0.06111745 | 0.04258187 | 105.6114 |
| 1 | G0_V3 | -0.003677126 | -0.02852758 | 0.0007062013 | -0.04404071 | 0.02730933 | 67.87115 |
| 2 | AC | -0.06763296 | -1.019588 | -1.800466 | -0.1032177 | 0.004661355 | 11.47346 |
| 2 | DQN_V3 | -0.1253214 | -1.105556 | -1.511972 | -0.1675655 | 0.06299571 | 147.7524 |
| 2 | G0_V3 | -0.09481401 | -1.359692 | -2.172682 | -0.1234066 | 0.03362349 | 80.3987 |
| 3 | AC | 0.01455454 | 0.3063887 | 0.5073019 | -0.08140119 | 0.004844425 | 12.02429 |
| 3 | DQN_V3 | 0.09038552 | 1.205445 | 1.951572 | -0.06502603 | 0.04028996 | 104.3899 |
| 3 | G0_V3 | 0.05245369 | 0.8893043 | 1.504358 | -0.05318751 | 0.02246755 | 57.16749 |
| 4 | AC | 0.01098327 | 0.2704915 | 0.3791902 | -0.0332168 | 0.01613175 | 40.67655 |
| 4 | DQN_V3 | 0.006949173 | 0.1126462 | 0.1482157 | -0.07374914 | 0.04480725 | 110.7355 |
| 4 | G0_V3 | 0.009382903 | 0.2938736 | 0.4081997 | -0.04016158 | 0.02919301 | 73.42744 |

Daily return correlation uses aligned standalone net returns. Downside correlation is Pearson correlation on dates where either expert has negative net return; this explicitly specified union-conditioned measure can be negative because of conditioning and is not tail independence. Covariance uses sample ddof=1 in daily return-fraction squared units. Each cell below is a mean of per-seed statistics, not a pooled correlation. Earlier Phase5 prose used population covariance; do not compare those covariance numbers directly without that denominator distinction.

| expert | fold | correlation | downside_correlation | covariance | joint_loss_fraction |
| --- | --- | --- | --- | --- | --- |
| DQN_V1 | 0 | -0.02230795 | -0.3004749 | -9.165481e-06 | 0.3055336 |
| DQN_V1 | 1 | 0.140603 | -0.2190554 | 1.608877e-06 | 0.3305556 |
| DQN_V1 | 2 | 0.1243077 | -0.195037 | 1.190837e-06 | 0.3521912 |
| DQN_V1 | 3 | 0.1952283 | -0.1516322 | 3.399415e-06 | 0.3024 |
| DQN_V1 | 4 | 0.02793445 | -0.2645637 | 5.86797e-08 | 0.231746 |
| DQN_V2 | 0 | 0.03248554 | -0.2659644 | -5.692254e-06 | 0.316996 |
| DQN_V2 | 1 | 0.1106836 | -0.2706148 | 8.665548e-07 | 0.3186508 |
| DQN_V2 | 2 | 0.1674132 | -0.1532147 | 2.484246e-06 | 0.3625498 |
| DQN_V2 | 3 | 0.1320175 | -0.1719807 | 1.151208e-06 | 0.268 |
| DQN_V2 | 4 | 0.1671003 | -0.1541719 | 2.585199e-06 | 0.2650794 |
| DQN_V3 | 0 | 0.1534898 | -0.1375769 | 9.318124e-06 | 0.2956522 |
| DQN_V3 | 1 | 0.1787018 | -0.2045686 | 1.306879e-06 | 0.3349206 |
| DQN_V3 | 2 | 0.01925911 | -0.2892409 | -3.160917e-06 | 0.3350598 |
| DQN_V3 | 3 | 0.1141036 | -0.1921531 | 8.101026e-07 | 0.2788 |
| DQN_V3 | 4 | 0.1348622 | -0.166078 | 1.489556e-06 | 0.2488095 |

AC contribution classification=D (VARIES_BY_FOLD), with A/B/C all present. Mean G0V3 MaxDD is shallower than mean DQN_V3 in every fold (mean absoluteDD7.7604% versus10.4979% overall), showing real diversification. AC dilutes DQN mean Sharpe in folds1 and3; fold2 both experts and the blend are weak. AC helps relative to DQN in folds0 and4, but G0 can still be below the better expert. AC's mean return is-1.1035%, DQN_V3-0.2652%, G0V3-0.5871%; low cost does not guarantee useful allocation.

GEN3_COMPLEMENTARITY=MIXED. Mean correlations AC-DQN V1/V2/V3=0.09315/0.12194/0.12008; downside correlations=-0.22615/-0.20319/-0.19792. AgainstV2, fold0 correlation rises0.03249->0.15349 and covariance flips-5.69e-6->+9.32e-6, while fold2 correlation falls0.16741->0.01926. No uniform complementarity gain.

Better-expert identity below uses median paired DQN-minus-AC Sharpe (positive=DQN). It does not retrospectively select an expert. V3 andV2 favor AC in folds0,4 and DQN in1,2,3:two chronological identity changes, unchanged byGen3. The fold2 mean favors AC but median favors DQN; this is another dispersion effect. Relative toV1, median winner changes in fold4. This ex-post pattern does not establish a causal predictor of when to reweight.

| expert | fold | mean | median | DQN_better_seeds |
| --- | --- | --- | --- | --- |
| DQN_V1 | 0 | -0.7163213 | -1.016784 | 4 |
| DQN_V1 | 1 | 0.2233677 | 0.5172987 | 6 |
| DQN_V1 | 2 | 0.102746 | 0.1888835 | 6 |
| DQN_V1 | 3 | 0.5106632 | 0.4993273 | 7 |
| DQN_V1 | 4 | 0.05120041 | 0.1592381 | 5 |
| DQN_V2 | 0 | -0.7440967 | -0.7965864 | 2 |
| DQN_V2 | 1 | 0.6178116 | 0.4403475 | 8 |
| DQN_V2 | 2 | -0.02575005 | 0.1420901 | 6 |
| DQN_V2 | 3 | 1.079662 | 0.7418097 | 8 |
| DQN_V2 | 4 | -0.2776825 | -0.4770539 | 3 |
| DQN_V3 | 0 | -0.2785651 | -0.3356022 | 4 |
| DQN_V3 | 1 | 0.4044999 | 0.4138804 | 7 |
| DQN_V3 | 2 | -0.08596736 | 0.1395734 | 7 |
| DQN_V3 | 3 | 0.8990566 | 0.7666267 | 8 |
| DQN_V3 | 4 | -0.1578454 | -0.3260188 | 2 |

A supplementary, unoptimized signal check uses the previous20 daily AC-minus-DQN net-return differences averaged and shifted one session, correlated with the current spread. It is explicitly a rolling arithmetic-mean spread, not a fitted predictor or a reproduction of every convention in Phase5's earlier diagnostic. V3 correlations are negative in all5 fold averages (table). No window/threshold was searched; no policy was simulated. These values provide no affirmative evidence for profitable recent-winner chasing.

| expert | fold | lag20_correlation |
| --- | --- | --- |
| DQN_V1 | 0 | -0.05151033 |
| DQN_V1 | 1 | -0.06339074 |
| DQN_V1 | 2 | -0.0479955 |
| DQN_V1 | 3 | -0.04058867 |
| DQN_V1 | 4 | -0.05076618 |
| DQN_V2 | 0 | -0.08063253 |
| DQN_V2 | 1 | -0.0846774 |
| DQN_V2 | 2 | -0.03563117 |
| DQN_V2 | 3 | -0.02687305 |
| DQN_V2 | 4 | -0.05499269 |
| DQN_V3 | 0 | -0.05630165 |
| DQN_V3 | 1 | -0.0842676 |
| DQN_V3 | 2 | -0.04062145 |
| DQN_V3 | 3 | -0.0567138 |
| DQN_V3 | 4 | -0.05202377 |

## 5. Fold0 failure: actual drawdown windows and accounting attribution

The gate compares two medians over10 different equity paths. There is no single 'median portfolio' peak/trough date. The table lists each actual G0V3 peak/trough, alongside the same-seed G0V2 full-fold MaxDD; V2 may attain its trough in a different window. Peak includes initial equity where relevant; interval rows begin after the peak close and end at the trough close.

For each arriving ledger row, decompose gross_G=0.5*gross_AC+0.5*gross_DQN+residual. Multiply each gross component by G0's actual previous wealth, and subtract its actual cost_dollars. Contributions sum exactly to actual G0 dollar equity change; over each peak/trough window their sum divided by peak wealth equals drawdown to1e-10. This is an accounting attribution at G0 wealth, not causal PnL credited to an independently managed expert. Residual includes differences between actual G0 holdings and half-expert holdings, including finite precision. It is negligible in these windows; no alternate allocation was executed.

PnL uses previous holdings: a HOLD decision at the arriving row cannot explain that same row's market PnL. Both current-decision HOLD frequency and preceding-decision HOLD frequency are reported. HOLD retains existing risky exposure; it does not move to cash.

| seed | peak | trough | sessions | G0V3_dd | G0V2_dd | AC_interval_return | DQN_interval_return | joint_loss_fraction | hold_decision_fraction | hold_arriving_fraction | G0_cost | G0_mean_turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 2020-03-06 | 2020-03-18 | 8 | -0.09307932 | -0.1108904 | -0.04672494 | -0.1410117 | 0.5 | 0 | 0 | 5.257262 | 0.066875 |
| 7 | 2020-04-29 | 2020-09-02 | 88 | -0.05941738 | -0.09380299 | -0.0865704 | -0.03357984 | 0.3522727 | 0.6477273 | 0.6363636 | 10.95055 | 0.01159091 |
| 13 | 2020-02-19 | 2020-03-18 | 20 | -0.1761552 | -0.1753172 | -0.1350155 | -0.2166368 | 0.6 | 0.55 | 0.55 | 2.327712 | 0.01362262 |
| 21 | 2020-03-23 | 2020-12-31 | 197 | -0.1713191 | -0.148497 | -0.3359861 | 0.02716612 | 0.3705584 | 0.4822335 | 0.4822335 | 46.57888 | 0.02366937 |
| 37 | 2020-02-19 | 2020-03-23 | 23 | -0.1811057 | -0.1136012 | -0.1298667 | -0.2306532 | 0.6086957 | 0.7391304 | 0.6956522 | 2.191301 | 0.01128205 |
| 61 | 2020-02-19 | 2020-03-23 | 23 | -0.1319083 | -0.06097216 | -0.008527557 | -0.2453634 | 0.3478261 | 0.8695652 | 0.8695652 | 0 | 0 |
| 73 | 2020-02-19 | 2020-03-18 | 20 | -0.0764301 | -0.1019861 | 0.01467906 | -0.1624727 | 0.2 | 0.55 | 0.55 | 7.962055 | 0.041 |
| 89 | 2020-03-23 | 2020-12-31 | 197 | -0.1680222 | -0.2231822 | -0.3359861 | 0.03425663 | 0.3756345 | 0.3401015 | 0.3401015 | 40.4388 | 0.02060311 |
| 101 | 2020-03-23 | 2020-09-02 | 114 | -0.143403 | -0.1441059 | -0.1847832 | -0.1024779 | 0.4736842 | 0.2368421 | 0.2368421 | 23.95988 | 0.02047009 |
| 137 | 2020-03-06 | 2020-03-18 | 8 | -0.07141978 | -0.05650321 | -0.02645315 | -0.1172792 | 0.25 | 0 | 0 | 3.350707 | 0.03999999 |

| seed | AC_gross_dollars_pp | DQN_gross_dollars_pp | smoothing_residual_dollars_pp | cost_dollars_negative_pp |
| --- | --- | --- | --- | --- |
| 42 | -2.277885 | -6.979557 | 5.463769e-08 | -0.05048989 |
| 7 | -4.362829 | -1.477969 | 1.583436e-07 | -0.1009406 |
| 13 | -6.569851 | -11.02299 | 3.875924e-08 | -0.02267871 |
| 21 | -18.58942 | 1.87499 | 1.27956e-07 | -0.4174851 |
| 37 | -6.324084 | -11.76489 | 3.850475e-08 | -0.0215869 |
| 61 | -0.3926454 | -12.79818 | 1.149245e-15 | 0 |
| 73 | 0.8153886 | -8.379925 | 1.575767e-07 | -0.07847427 |
| 89 | -18.60626 | 2.161805 | 3.772662e-08 | -0.3577594 |
| 101 | -9.390718 | -4.736843 | -3.406381e-07 | -0.2127381 |
| 137 | -1.240212 | -5.87048 | 1.072451e-07 | -0.03128646 |

Failure is an interaction of inherited exposures and seed/regime paths, not simply transaction costs or universally bad AC. Fold0 median absoluteDD rises11.2246%->13.7656%. Seeds37 and61 worsen by6.7504pp and7.0936pp; seed21 by2.2823pp. Five seeds worsen at all, while five improve; the difference of marginal medians reflects changed distribution/order statistics, not a universal2.54pp deterioration.

- March decline, seed61:2020-02-19 to03-23, DQN holds70% SPY throughout (30% cash), AC30% SPY/20% SH/20% TLT, G0 approximately50% SPY/10% SH/10% TLT. G0 DD=-13.1908%, DQN same-window return=-24.5363%, AC=-0.8528%. Thus AC substantially reduces this DQN loss. DQN contribution-12.7982pp,AC-0.3926pp; cost/turnover exactly0, preceding-HOLD86.96%. Zero trading cost did not remove market risk.
- March decline, seed37:61% of window dates have simultaneous negative gross expert returns. DQN mean SPY exposure66.53%,AC45%; G0 drawdown-18.1106%, decomposed DQN-11.7649pp,AC-6.3241pp,cost-0.0216pp. Blending reduces the DQN same-window loss(-23.0653%) but is worse than AC(-12.9867%). Seed13 has the same qualitative simultaneous-loss pattern.
- Post-March recovery, seeds21 and89:AC retains70% SH, has-33.5986% standalone window return through12-31; DQN is positive+2.7166%/+3.4257%. Actual G0 loses17.1319%/16.8022%. AC contributes-18.5894pp/-18.6063pp, DQN offsets+1.8750pp/+2.1618pp. Fixed blending worsens these windows relative to DQN and softens AC's losses. SH exposure here is the already-existing long inverse ETF allocation, not a newly introduced short position.

Consequently fixed50/50 reduces March DQN losses for several seeds but transmits persistent AC inverse exposure during recovery. No optimized counterfactual weight was calculated. The changing mechanisms and small cost contribution argue against diagnosing only an execution-cost bottleneck.

Window-mean held exposures (asset order SPY/SH/TLT; cash residual). Start/trough arrays are held weights, before the arriving row's action:

| seed | model | SPY_mean | SH_mean | TLT_mean | cash_mean | start_held | trough_held | cost | mean_turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | AC | 0.3 | 0.2 | 0.2 | 0.3 | [0.30000001192092896, 0.20000000298023224, 0.20000000298023224] | [0.30000001192092896, 0.20000000298023224, 0.20000000298023224] | 0 | 0 |
| 42 | DQN_V3 | 0.6225 | 0 | 0.0525 | 0.325 | [0.5200000405311584, 0.0, 0.09000000357627869] | [0.5400000214576721, 0.0, 0.1599999964237213] | 10.23533 | 0.13375 |
| 42 | G0_V3 | 0.46125 | 0.1 | 0.12625 | 0.3125 | [0.4100000262260437, 0.10000000149011612, 0.14500001072883606] | [0.42000001668930054, 0.10000000149011612, 0.17999999225139618] | 5.257262 | 0.066875 |
| 7 | AC | 0 | 0.4 | 0.3 | 0.3 | [0.0, 0.4000000059604645, 0.30000001192092896] | [0.0, 0.4000000059604645, 0.30000001192092896] | 0 | 0 |
| 7 | DQN_V3 | 0.2490187 | 0.2258596 | 0.2251217 | 0.3 | [0.699999988079071, 0.0, 0.0] | [0.0, 0.5600000023841858, 0.14000001549720764] | 21.85993 | 0.02318182 |
| 7 | G0_V3 | 0.1245093 | 0.3129298 | 0.2625609 | 0.3 | [0.3499999940395355, 0.20000000298023224, 0.15000000596046448] | [0.0, 0.47999998927116394, 0.2200000137090683] | 10.95055 | 0.01159091 |
| 13 | AC | 0.45 | 0 | 0.25 | 0.3 | [0.44999998807907104, 0.0, 0.25] | [0.44999998807907104, 0.0, 0.25] | 0 | 0 |
| 13 | DQN_V3 | 0.685641 | 0.007179487 | 0.007179487 | 0.3 | [0.699999988079071, 0.0, 0.0] | [0.5564102530479431, 0.07179487496614456, 0.07179487496614456] | 4.372221 | 0.02724523 |
| 13 | G0_V3 | 0.5678205 | 0.003589744 | 0.1285897 | 0.3 | [0.574999988079071, 0.0, 0.125] | [0.5032051205635071, 0.03589743748307228, 0.16089743375778198] | 2.327712 | 0.01362262 |
| 21 | AC | 0 | 0.7 | 0 | 0.3 | [0.0, 0.699999988079071, 0.0] | [0.0, 0.699999988079071, 0.0] | 0 | 0 |
| 21 | DQN_V3 | 0.1785027 | 0.3047684 | 0.2046432 | 0.3120856 | [0.2800000011920929, 0.20000000298023224, 0.20000000298023224] | [0.0, 0.6399999856948853, 0.060000013560056686] | 97.89934 | 0.04733874 |
| 21 | G0_V3 | 0.08925137 | 0.5023842 | 0.1023216 | 0.3060428 | [0.14000000059604645, 0.44999998807907104, 0.10000000149011612] | [0.0, 0.6699999570846558, 0.030000006780028343] | 46.57888 | 0.02366937 |
| 37 | AC | 0.45 | 0 | 0.25 | 0.3 | [0.44999998807907104, 0.0, 0.25] | [0.44999998807907104, 0.0, 0.25] | 0 | 0 |
| 37 | DQN_V3 | 0.6653066 | 0.01248607 | 0.01908584 | 0.3031215 | [0.699999988079071, 0.0, 0.0] | [0.47641023993492126, 0.0, 0.15179488062858582] | 4.051342 | 0.0225641 |
| 37 | G0_V3 | 0.5576533 | 0.006243033 | 0.1345429 | 0.3015608 | [0.574999988079071, 0.0, 0.125] | [0.46320509910583496, 0.0, 0.2008974403142929] | 2.191301 | 0.01128205 |
| 61 | AC | 0.3 | 0.2 | 0.2 | 0.3 | [0.30000001192092896, 0.20000000298023224, 0.20000000298023224] | [0.30000001192092896, 0.20000000298023224, 0.20000000298023224] | 0 | 0 |
| 61 | DQN_V3 | 0.7 | 0 | 0 | 0.3 | [0.699999988079071, 0.0, 0.0] | [0.699999988079071, 0.0, 0.0] | 0 | 0 |
| 61 | G0_V3 | 0.5 | 0.1 | 0.1 | 0.3 | [0.5, 0.10000000149011612, 0.10000000149011612] | [0.5, 0.10000000149011612, 0.10000000149011612] | 0 | 0 |
| 73 | AC | 0.2 | 0.25 | 0.25 | 0.3 | [0.20000000298023224, 0.25, 0.25] | [0.20000000298023224, 0.25, 0.25] | 0 | 0 |
| 73 | DQN_V3 | 0.5688981 | 0.04328985 | 0.08781207 | 0.3 | [0.699999988079071, 0.0, 0.0] | [0.20000000298023224, 0.25, 0.25] | 14.76294 | 0.082 |
| 73 | G0_V3 | 0.384449 | 0.1466449 | 0.168906 | 0.3 | [0.44999998807907104, 0.125, 0.125] | [0.20000000298023224, 0.25, 0.25] | 7.962055 | 0.041 |
| 89 | AC | 0 | 0.7 | 0 | 0.3 | [0.0, 0.699999988079071, 0.0] | [0.0, 0.699999988079071, 0.0] | 0 | 0 |
| 89 | DQN_V3 | 0.1580805 | 0.3126097 | 0.2185043 | 0.3108055 | [0.30000001192092896, 0.20000000298023224, 0.20000000298023224] | [0.0, 0.4000000059604645, 0.30000001192092896] | 86.21466 | 0.04120621 |
| 89 | G0_V3 | 0.07904024 | 0.5063048 | 0.1092522 | 0.3054028 | [0.15000000596046448, 0.44999998807907104, 0.10000000149011612] | [0.0, 0.550000011920929, 0.15000000596046448] | 40.4388 | 0.02060311 |
| 101 | AC | 0 | 0.4 | 0.3 | 0.3 | [0.0, 0.4000000059604645, 0.30000001192092896] | [0.0, 0.4000000059604645, 0.30000001192092896] | 0 | 0 |
| 101 | DQN_V3 | 0.2245209 | 0.3439766 | 0.1060032 | 0.3254993 | [0.0, 0.4000000059604645, 0.30000001192092896] | [0.0, 0.699999988079071, 0.0] | 46.65703 | 0.04094017 |
| 101 | G0_V3 | 0.1122605 | 0.3719883 | 0.2030016 | 0.3127496 | [0.0, 0.4000000059604645, 0.30000001192092896] | [0.0, 0.550000011920929, 0.15000000596046448] | 23.95988 | 0.02047009 |
| 137 | AC | 0.2 | 0.25 | 0.25 | 0.3 | [0.20000000298023224, 0.25, 0.25] | [0.20000000298023224, 0.25, 0.25] | 0 | 0 |
| 137 | DQN_V3 | 0.47 | 0 | 0.23 | 0.3 | [0.44999998807907104, 0.0, 0.25] | [0.44999998807907104, 0.0, 0.25] | 6.522664 | 0.07999999 |
| 137 | G0_V3 | 0.335 | 0.125 | 0.24 | 0.3 | [0.32499998807907104, 0.125, 0.25] | [0.32499998807907104, 0.125, 0.25] | 3.350707 | 0.03999999 |

Three worst net-return rows within each seed's own G0V3 drawdown window (existing decisions only):

| seed | date | G0_net | AC_gross | DQN_gross | AC_contribution_dollars | DQN_contribution_dollars | smoothing_dollars | cost | hold_at_current_cutoff | hold_preceding_decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 2020-03-12 | -0.03768595 | -0.008244017 | -0.06697389 | -41.61701 | -338.094 | 0 | 0.7773265 | False | False |
| 42 | 2020-03-16 | -0.0368017 | 0.003147157 | -0.07659644 | 15.69906 | -382.0882 | 0 | 0.7688214 | False | False |
| 42 | 2020-03-18 | -0.02562391 | -0.01472414 | -0.03636778 | -71.35062 | -176.232 | 4.073477e-06 | 0.755526 | False | False |
| 7 | 2020-08-12 | -0.008500269 | -0.008144774 | -0.008855764 | -43.12819 | -46.89302 | 2.136709e-06 | 0 | True | False |
| 7 | 2020-08-26 | -0.005884251 | -0.005349893 | -0.006418608 | -27.78284 | -33.33285 | 1.625891e-06 | 0 | True | True |
| 7 | 2020-07-10 | -0.005700719 | -0.005700719 | -0.005700719 | -30.87656 | -30.87656 | 0 | 0 | False | False |
| 13 | 2020-03-16 | -0.05495847 | -0.03304907 | -0.07659644 | -150.7263 | -349.332 | 0 | 1.237931 | False | True |
| 13 | 2020-03-12 | -0.05423961 | -0.04150533 | -0.06697389 | -191.2865 | -308.664 | 0 | 0 | True | True |
| 13 | 2020-03-09 | -0.04151631 | -0.02836668 | -0.05466594 | -137.781 | -265.5201 | 0 | 0 | False | False |
| 21 | 2020-03-24 | -0.03079954 | -0.06473118 | 0.003151478 | -361.1034 | 17.58054 | 7.686943e-06 | 0.108135 | False | True |
| 21 | 2020-04-06 | -0.02638021 | -0.04809898 | -0.004661451 | -259.8026 | -25.17844 | -1.873993e-14 | 0 | True | True |
| 21 | 2020-03-26 | -0.01718356 | -0.04111986 | 0.006752732 | -221.4084 | 36.35984 | 4.713204e-06 | 0 | True | False |
| 37 | 2020-03-16 | -0.05495847 | -0.03304907 | -0.07659644 | -149.0699 | -345.493 | 0 | 1.224327 | False | True |
| 37 | 2020-03-12 | -0.05423961 | -0.04150533 | -0.06697389 | -189.1843 | -305.2719 | 0 | 0 | True | True |
| 37 | 2020-03-09 | -0.04151631 | -0.02836668 | -0.05466594 | -136.2668 | -262.6022 | 0 | 0 | True | True |
| 61 | 2020-03-12 | -0.03760895 | -0.008244017 | -0.06697389 | -39.136 | -317.9385 | 0 | 0 | True | True |
| 61 | 2020-03-16 | -0.03672464 | 0.003147157 | -0.07659644 | 14.82768 | -360.8804 | 0 | 0 | True | True |
| 61 | 2020-03-09 | -0.02854309 | -0.002420244 | -0.05466594 | -11.92071 | -269.2526 | 0 | 0 | True | True |
| 73 | 2020-03-11 | -0.02018034 | -0.006927305 | -0.03316804 | -34.05711 | -163.066 | 4.919206e-06 | 1.304511 | False | False |
| 73 | 2020-03-17 | -0.01887786 | -0.02304913 | -0.0145703 | -111.1307 | -70.25028 | 1.057219e-06 | 0.6571309 | False | True |
| 73 | 2020-03-09 | -0.01788307 | 0.01064118 | -0.04625018 | 53.14581 | -230.9897 | 4.803381e-06 | 0.784869 | False | False |
| 89 | 2020-03-24 | -0.02988381 | -0.06473118 | 0.004963546 | -365.8396 | 28.05235 | 7.787764e-06 | 0 | False | False |
| 89 | 2020-04-06 | -0.02110697 | -0.04809898 | 0.005885039 | -262.6122 | 32.13131 | 5.590324e-06 | 0 | False | False |
| 89 | 2020-03-26 | -0.01718356 | -0.04111986 | 0.006752732 | -224.5243 | 36.87154 | 4.779533e-06 | 0 | False | False |
| 101 | 2020-03-24 | -0.04257351 | -0.04257351 | -0.04257351 | -239.7447 | -239.7447 | 0 | 0 | True | True |
| 101 | 2020-04-06 | -0.02272891 | -0.02826852 | -0.01718929 | -151.6392 | -92.20754 | -1.119364e-05 | 0 | True | True |
| 101 | 2020-03-26 | -0.02213778 | -0.02202042 | -0.02202042 | -117.9968 | -117.9968 | 0 | 1.257724 | False | True |
| 137 | 2020-03-18 | -0.02321619 | -0.00954442 | -0.03688797 | -48.58707 | -187.7828 | 3.840817e-06 | 0 | False | False |
| 137 | 2020-03-12 | -0.02168668 | 0.006438452 | -0.04965527 | 33.57598 | -258.948 | 7.916474e-06 | 0.8163564 | False | False |
| 137 | 2020-03-11 | -0.01911035 | -0.006927305 | -0.03113644 | -36.82912 | -165.5373 | 3.861981e-06 | 0.8344529 | False | False |

## 6. Seed dispersion

SEED_DISPERSION=INTERACTION_OF_FOLD_AND_SEED. Individual-seed risk failures exist even though the expert fold-median gate passes. V3-vsV2 has20/50 positive absolute-DD deltas,14/50 above2pp; G0V3-vsG0V2 has19/50 positive deltas,8/50 above2pp. These are diagnostics, not substituted gates. Sharpe improves in30/50 expert pairs and27/50 ensemble pairs. The worst expert/ensemble absoluteDD deterioration is fold2 seed137:+13.5307pp/+8.8370pp. Fold0 accounts for the formal ensemble fold-risk veto, while fold3 seed37 drives much of the adverse mean Sharpe. It is not a single uniformly bad seed across every fold.

Fold dispersion:

DQN_V3 minusV2

| fold | sharpe_mean | sharpe_median | sharpe_wins | DD_worse | DD_over2pp | DD_min | DD_max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.4655316 | 0.409242 | 9 | 4 | 4 | -0.1615275 | 0.1143852 |
| 1 | -0.2133116 | -0.04905631 | 5 | 3 | 3 | -0.03591736 | 0.06637809 |
| 2 | -0.06021731 | 0.06776607 | 6 | 4 | 3 | -0.05233234 | 0.1353069 |
| 3 | -0.1806054 | -0.008554432 | 5 | 4 | 2 | -0.03481651 | 0.06400624 |
| 4 | 0.1198372 | 0.2290619 | 5 | 5 | 2 | -0.03046394 | 0.05076064 |

G0_V3 minusV2

| fold | sharpe_mean | sharpe_median | sharpe_wins | DD_worse | DD_over2pp | DD_min | DD_max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.2984309 | 0.3092379 | 8 | 5 | 3 | -0.05516 | 0.07093611 |
| 1 | -0.1502581 | -0.04122891 | 4 | 6 | 1 | -0.01636876 | 0.02696952 |
| 2 | -0.1003247 | 0.00311834 | 5 | 3 | 2 | -0.0263065 | 0.08837005 |
| 3 | -0.3831528 | -0.01181826 | 5 | 3 | 1 | -0.01969554 | 0.05205005 |
| 4 | 0.1434342 | 0.1444168 | 5 | 2 | 1 | -0.01758135 | 0.02967164 |

Per-seed averages over all5 folds; complete fold/seed deltas follow in Appendix B. Averaging is descriptive and does not remove any seed:

DQN

| seed | sharpe | abs_dd | turnover | transaction_cost |
| --- | --- | --- | --- | --- |
| 7 | 0.1382568 | 0.009012406 | -0.05142593 | -129.2826 |
| 13 | 0.2018147 | -0.007121042 | -0.02332724 | -59.68652 |
| 21 | -0.6151856 | 0.01411346 | -0.04238017 | -110.1414 |
| 37 | -0.1101361 | 0.02092418 | -0.02777203 | -68.82163 |
| 42 | 0.3001735 | -0.02824392 | -0.03065968 | -74.30295 |
| 61 | 0.03102906 | 0.01728516 | -0.03142066 | -77.45785 |
| 73 | -0.003535834 | -0.0141445 | -0.04400374 | -111.648 |
| 89 | 0.09319635 | -0.01105932 | -0.04654869 | -116.3116 |
| 101 | 0.1531834 | -0.002803849 | -0.02214649 | -58.54948 |
| 137 | 0.07367249 | 0.03134792 | -0.03694774 | -95.13741 |

G0

| seed | sharpe | abs_dd | turnover | transaction_cost |
| --- | --- | --- | --- | --- |
| 7 | 0.1125336 | -0.0102999 | -0.02546605 | -63.16552 |
| 13 | 0.06105612 | 0.0003690825 | -0.01146498 | -28.55925 |
| 21 | -0.4219189 | 0.01318655 | -0.02083243 | -52.39761 |
| 37 | -0.5471021 | 0.01613367 | -0.01210757 | -29.7578 |
| 42 | 0.2390209 | -0.01000066 | -0.01517041 | -37.65991 |
| 61 | 0.1261273 | 0.01167072 | -0.01510412 | -37.58976 |
| 73 | 0.05851959 | -0.006468483 | -0.02189986 | -54.95946 |
| 89 | -0.1387307 | -0.00114308 | -0.02122103 | -54.77972 |
| 101 | 0.0765373 | -0.004897521 | -0.01036862 | -26.70685 |
| 137 | 0.05021599 | 0.01212321 | -0.01823096 | -45.91644 |

## 7. Median versus bootstrap point estimate

MEDIAN_VS_BOOTSTRAP_DIAGNOSIS=EXPECTED_ESTIMAND_DIFFERENCE, with OUTLIER_SENSITIVITY. No aggregation bug found. Gate is median of50 matched per-run Sharpe differences:+0.08263195. The reported bootstrap point estimate is the arithmetic mean of10 matched-seed Sharpe differences in each fold, then mean across5 folds:-0.03837409. Balanced10 seeds/fold makes this equal the mean of50 deltas; it is not Sharpe of a pooled daily series and not the mean of bootstrap draws.

Existing bootstrap CI95[-0.18494976,+0.20766264] comes from1000 moving-block resamples, length20,seed42:shared temporal indices for the paired strategies and all seeds within each fold; canonical metrics rebuilt on each sampled ledger, then seed mean/fold mean. No new bootstrap was run. Both signs are valid for their named estimands;CI spans0.

Ensemble fold mean Sharpe deltas=+0.298431,-0.150258,-0.100325,-0.383153,+0.143434; corresponding medians=+0.309238,-0.041229,+0.003118,-0.011818,+0.144417. Negative skew in folds1-3 explains the divergence. Fold3 seed37 alone contributes-3.853353 to the sum of50 deltas (-0.077067 to their mean), versus full sum-1.918704. The five most negative pairs sum-8.277728. This is a descriptive contribution breakdown; no observation is discarded, no trimmed estimate replaces the frozen statistic and no seed is retrained.

| fold | seed | sharpe | abs_dd | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- |
| 3 | 37 | -3.853353 | 0.05205005 | -0.004155686 | -13.50101 |
| 1 | 89 | -1.493408 | 0.02696952 | -0.01598324 | -45.37174 |
| 1 | 61 | -1.114255 | 0.01609121 | -0.02573281 | -68.01896 |
| 2 | 137 | -0.954029 | 0.08837005 | -0.01106618 | -30.66067 |
| 3 | 21 | -0.862683 | 0.01877106 | -0.02674123 | -69.90762 |

## 8. HOLD mechanism value

Use saved Gen3 diagnostics; mechanism denominators exclude terminal cancellation. Primary HOLD frequency43.8302%, HOLD_ONLY38.0397%. Mean within-seed median streak2.41/1.89 sessions; mean per-seed longest streak19.40/13.76. Pooled distributions are separately labelled below. Pooled median is2 for both, q90 is9/7, max47/27. Pooling does not replace the seed->fold->equal-fold aggregation.

Relative toV1, mean turnover reductions are0.05119945 primary and0.03571514 HOLD_ONLY; mean costs drop$128.0361/$88.4890. Mean Sharpe increases+0.12190/+0.13828. Thus HOLD-only reproduces most of the net-performance improvement and substantial activity reduction; the Gen2 regularizer adds further turnover/cost suppression, not clear incremental Sharpe benefit in this development sample. Primary versusHOLD_ONLY costs are lower by$39.5471, turnover lower by0.0154843, but mean Sharpe lower by0.0163754 and mean absoluteDD worse by0.58416pp. Both Sharpe CIs versusV1 span0. This ablation is not a clean causal attribution of every architectural/training-path change; no new factorial experiment was run.

HOLD preserves exposure, including stale risk; seed61's zero-turnover drawdown is the direct warning. Primary expert gate PASS does not mean every path is safer. HOLD_ONLY remains diagnostic and ineligible; its slightly higher mean Sharpe cannot replace the failed primary candidate.

| model | pooled_streak_count | pooled_median | pooled_q90 | pooled_max |
| --- | --- | --- | --- | --- |
| DQN_V3 | 1387 | 2 | 9 | 47 |
| DQN_V3_HOLD_ONLY | 1535 | 2 | 7 | 27 |

| model | fold | hold_frequency | hold_streak_median | hold_streak_longest | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- | --- |
| DQN_V3 | 0 | 0.3730159 | 2.1 | 22.7 | 0.04719133 | 119.7103 |
| DQN_V3 | 1 | 0.5011952 | 2.7 | 19.3 | 0.04258187 | 105.6114 |
| DQN_V3 | 2 | 0.3564 | 1.75 | 14.6 | 0.06299571 | 147.7524 |
| DQN_V3 | 3 | 0.4927711 | 2.5 | 20.6 | 0.04028996 | 104.3899 |
| DQN_V3 | 4 | 0.4681275 | 3 | 19.8 | 0.04480725 | 110.7355 |
| DQN_V3_HOLD_ONLY | 0 | 0.3234127 | 1.8 | 15.1 | 0.06182943 | 154.7922 |
| DQN_V3_HOLD_ONLY | 1 | 0.4286853 | 2.05 | 14.9 | 0.05763216 | 144.1694 |
| DQN_V3_HOLD_ONLY | 2 | 0.2856 | 1.5 | 9.2 | 0.08724961 | 211.351 |
| DQN_V3_HOLD_ONLY | 3 | 0.4682731 | 2.1 | 17.7 | 0.05591781 | 143.7257 |
| DQN_V3_HOLD_ONLY | 4 | 0.3960159 | 2 | 11.9 | 0.05265869 | 131.8967 |

## 9. Classical reality check

CLASSICAL_COMPETITIVENESS=FAIL. G0V3 equal-fold mean net return=-0.5871%,Sharpe=-0.009115,absoluteDD7.7604%,mean daily turnover2.7641%,cost$68.94. BuyHold has+10.7522% return,Sharpe1.1200,absoluteDD11.5388%,cost$7.01:ensemble has lower drawdown but11.3393pp less return and1.1291 lower Sharpe. Different exposures mean raw-return superiority alone is not the frozen veto; report it nonetheless.

MinVariance has+1.0803% return,Sharpe1.9408,absoluteDD1.06685%,cost$16.16. RiskParity has+2.6770%,Sharpe0.6263,absoluteDD2.4993%,cost$48.22. G0V3 is behind both return/risk-adjusted/risk/cost profiles in these aggregate results. VersusEqualWeight/VolTarget, its Sharpe is0.04528 higher but return is0.36608pp lower and absoluteDD3.08152pp worse, with much larger turnover/cost. EqualWeight andVolTarget have identical saved results and are not independent corroborations. Every classical comparison fails the preregistered risk-adjusted competitiveness test; ensemble mean return also fails the nonnegative requirement. See complete absolute levels in Section3 and classical fold rows in Appendix A.

## 10. Bottleneck and prospective Gen4 decision

PRIMARY_POST_GEN3_BOTTLENECK=MULTIPLE_INTERACTING_LIMITATIONS. Evidence includes approximately48% cost/turnover transmission, loss of mean Sharpe gain (+0.02625 expert ->-0.03837 ensemble), adverse fold0 marginal DD(+2.541pp), seed137 fold2 extreme risk(+13.531pp DQN), persistent HOLD exposure, persistent AC inverse exposure during recovery, and weak classical competitiveness. Fixed blending is one constraint; these artifacts do not establish that reweighting alone fixes expert risk or predictive quality.

GEN4_PRIMARY_RECOMMENDATION=SHRINKAGE_RESIDUAL_METAGATE, limited to design/preregistration as a testable hypothesis; NO_GO for implementation/training/lockbox now. The expert median gate now passes, AC still provides mechanical diversification, and relative expert performance varies by fold. These support investigating small context-conditioned deviations around0.5 rather than treating either expert as universally best. Preserve a fixed50/50 anchor, small bounded residual and explicit mean reversion; no numerical bound, recurrence coefficient, features or threshold is selected from this diagnostic. There is no demonstrated causal timing signal or promised improvement. The adverse lagged-spread correlations and previous Phase5 failures must be addressed in a future preregistration before funding a training run.

Novelty classification:EXISTS_BUT_PARTIAL as a previously proposed design direction, not a newly discovered ensemble idea. Phase5 POST_DEVELOPMENT_DIAGNOSTIC.md already recommended this residual/mean-reverting fallback. Existing G3-G5 uses previous_alpha+bounded tanh increment followed by clamp[.25,.75]; it is bounded but can persist at boundaries, not mathematically unconstrained. A meaningful future delta must be an explicit pull toward0.5 plus the frozen improved DQN_V3 and frozen AC, with causal inputs and prospectively frozen tests. Merely renaming the old gate or writing alpha=0.5+delta is not novelty. No new allocation was evaluated here.

GEN4_FALLBACK=HOLD_EXPOSURE_PERSISTENCE_RISK_STUDY (one alternative only; design/diagnostic first). If a causal, stable reweighting signal cannot be justified prospectively, investigate exposure persistence under HOLD and inherited expert state/risk limitations before another gate. Seed61 and the simultaneous March losses motivate this narrower failure mechanism. This is not authorization to add a stop-loss, threshold, new reward or train a new expert.

NEXT_GO_NO_GO=GO_FOR_SEPARATELY_AUTHORIZED_GEN4_DESIGN_AND_PREREGISTRATION_ONLY. NO_GO for training, candidate promotion or2025 access. Gen3 remains NO_GEN3_CANDIDATE. No gate relaxation, seed exclusion, ablation substitution or performance-driven rerun is proposed.

## 11. Research validity and verification limits

Phase5,Gen2 andGen3 2020-2024 outcomes have all been inspected. AnyGen4 evaluated on2020-2024 is POST-DEVELOPMENT EXPLORATORY EVIDENCE, not independent confirmation.2025 remains the sole untouched final lockbox. Multiple seeds are algorithm replicates on five market histories; no best-seed reporting. Correlations, drawdown attribution and fold winners are descriptive and endogenous. No historical numbers, frozen gates, report files or method code were changed. No push.

Validation:100 fit registries;375 evaluation registries plus50 AC; all25 canonical/repeat report hashes; canonical accounting and saved metric equality; both gate objects exactly reconstructed; every fold0 daily dollar attribution and peak-to-trough sum reconciled. Signed-DD bootstrap conventions and raw/marginal/paired aggregation were checked against code and preregistration. The analysis helper and intermediate calculations were temporary files outside the repository; only the three authorized documentation files are tracked changes.

## Appendix A. Full per-fold and per-seed levels

All requested fold summaries (six canonical measures); AC and deterministic classical records retain their existing identities:

| fold | model | total_return | sharpe | sortino | max_drawdown | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | AC | 0.003169837 | 0.4151807 | 0.4496159 | -0.1565708 | 0.004392766 | 11.37187 |
| 0 | BuyHold | 0.1299712 | 0.6395652 | 0.7214645 | -0.2453634 | 0.002766798 | 7.010638 |
| 0 | DQN_V1 | -0.06245652 | -0.3011406 | -0.340812 | -0.173707 | 0.08503178 | 205.3167 |
| 0 | DQN_V2 | -0.05639468 | -0.328916 | -0.4200804 | -0.1645575 | 0.06321606 | 155.3159 |
| 0 | DQN_V3 | 0.00538469 | 0.1366156 | 0.1839186 | -0.1574393 | 0.04719133 | 119.7103 |
| 0 | DQN_V3_HOLD_ONLY | -0.00900024 | -0.001457975 | 0.01426591 | -0.1670758 | 0.06182943 | 154.7922 |
| 0 | EqualWeight | 0.03717544 | 0.7254513 | 0.9720756 | -0.03915985 | 0.002766798 | 7.0022 |
| 0 | G0_V1 | -0.0274384 | -0.2422659 | -0.3407833 | -0.1202289 | 0.04416295 | 110.7612 |
| 0 | G0_V2 | -0.023757 | -0.138966 | -0.194896 | -0.1228858 | 0.03331953 | 84.30861 |
| 0 | G0_V3 | 0.007299333 | 0.159465 | 0.1890126 | -0.127226 | 0.02561003 | 65.8472 |
| 0 | MinVariance | 0.006831463 | 0.3202533 | 0.3259369 | -0.02679805 | 0.01084254 | 27.54073 |
| 0 | RiskParity | 0.06831876 | 1.4513 | 2.092665 | -0.03567059 | 0.01816791 | 47.30687 |
| 0 | VolTarget | 0.03717544 | 0.7254513 | 0.9720756 | -0.03915985 | 0.002766798 | 7.0022 |
| 1 | AC | -0.01625211 | -0.2693004 | -0.5018697 | -0.05028628 | 0.01474085 | 37.29127 |
| 1 | BuyHold | 0.1886721 | 1.979447 | 2.79855 | -0.03590669 | 0.002777778 | 7.022637 |
| 1 | DQN_V1 | -0.004055694 | -0.04593267 | -0.08995554 | -0.06682658 | 0.09891908 | 248.4915 |
| 1 | DQN_V2 | 0.02100355 | 0.3485112 | 0.5512934 | -0.05571485 | 0.08716628 | 218.8193 |
| 1 | DQN_V3 | 0.00934383 | 0.1351996 | 0.2122291 | -0.06111745 | 0.04258187 | 105.6114 |
| 1 | DQN_V3_HOLD_ONLY | 0.01033607 | 0.2065523 | 0.3361869 | -0.06380662 | 0.05763216 | 144.1694 |
| 1 | EqualWeight | -0.008761188 | -0.2558276 | -0.4632322 | -0.03475424 | 0.002777778 | 6.988305 |
| 1 | G0_V1 | -0.009534286 | -0.181625 | -0.2427875 | -0.04349696 | 0.05384055 | 134.2805 |
| 1 | G0_V2 | 0.003186453 | 0.1217305 | 0.2466171 | -0.04191069 | 0.04834462 | 120.6174 |
| 1 | G0_V3 | -0.003677126 | -0.02852758 | 0.0007062013 | -0.04404071 | 0.02730933 | 67.87115 |
| 1 | MinVariance | -0.006637025 | -1.135378 | -1.756939 | -0.008272449 | 0.005650387 | 14.18824 |
| 1 | RiskParity | -0.01370147 | -0.7617038 | -1.206265 | -0.02292311 | 0.01426203 | 35.59601 |
| 1 | VolTarget | -0.008761188 | -0.2558276 | -0.4632322 | -0.03475424 | 0.002777778 | 6.988305 |
| 2 | AC | -0.06763296 | -1.019588 | -1.800466 | -0.1032177 | 0.004661355 | 11.47346 |
| 2 | BuyHold | -0.11977 | -0.6746903 | -1.078574 | -0.1658001 | 0.002788845 | 6.980155 |
| 2 | DQN_V1 | -0.1028915 | -0.9168423 | -1.291862 | -0.1400733 | 0.1126976 | 269.7712 |
| 2 | DQN_V2 | -0.111643 | -1.045338 | -1.51305 | -0.1557679 | 0.09361292 | 224.1841 |
| 2 | DQN_V3 | -0.1253214 | -1.105556 | -1.511972 | -0.1675655 | 0.06299571 | 147.7524 |
| 2 | DQN_V3_HOLD_ONLY | -0.08516132 | -0.7305379 | -1.014397 | -0.1361184 | 0.08724961 | 211.351 |
| 2 | EqualWeight | -0.06736422 | -1.464109 | -2.649989 | -0.08890445 | 0.002788845 | 6.995066 |
| 2 | G0_V1 | -0.08392975 | -1.180213 | -1.886276 | -0.1102772 | 0.05828977 | 140.1226 |
| 2 | G0_V2 | -0.08879186 | -1.259368 | -1.99823 | -0.1193048 | 0.04880248 | 117.4262 |
| 2 | G0_V3 | -0.09481401 | -1.359692 | -2.172682 | -0.1234066 | 0.03362349 | 80.3987 |
| 2 | MinVariance | -0.00510216 | -0.4657423 | -0.8175635 | -0.0151363 | 0.005910571 | 14.76836 |
| 2 | RiskParity | -0.02829097 | -1.272648 | -2.14114 | -0.04336313 | 0.02518559 | 61.84994 |
| 2 | VolTarget | -0.06736422 | -1.464109 | -2.649989 | -0.08890445 | 0.002788845 | 6.995066 |
| 3 | AC | 0.01455454 | 0.3063887 | 0.5073019 | -0.08140119 | 0.004844425 | 12.02429 |
| 3 | BuyHold | 0.1646267 | 1.766151 | 2.845614 | -0.07053841 | 0.0028 | 7.04266 |
| 3 | DQN_V1 | 0.06118582 | 0.8170519 | 1.300391 | -0.07437744 | 0.1046537 | 270.6137 |
| 3 | DQN_V2 | 0.1120605 | 1.386051 | 2.244092 | -0.06312597 | 0.07661009 | 201.5634 |
| 3 | DQN_V3 | 0.09038552 | 1.205445 | 1.951572 | -0.06502603 | 0.04028996 | 104.3899 |
| 3 | DQN_V3_HOLD_ONLY | 0.07258887 | 1.044804 | 1.585023 | -0.05365432 | 0.05591781 | 143.7257 |
| 3 | EqualWeight | 0.02299515 | 0.5576821 | 1.005953 | -0.04557621 | 0.0028 | 7.005375 |
| 3 | G0_V1 | 0.03793746 | 0.668048 | 1.104158 | -0.06064791 | 0.05423226 | 137.9455 |
| 3 | G0_V2 | 0.06215185 | 1.272457 | 1.976314 | -0.05059006 | 0.04032191 | 103.6644 |
| 3 | G0_V3 | 0.05245369 | 0.8893043 | 1.504358 | -0.05318751 | 0.02246755 | 57.16749 |
| 3 | MinVariance | 0.03168721 | 5.913223 | 10.74473 | -0.001126455 | 0.004564727 | 11.47569 |
| 3 | RiskParity | 0.07971779 | 2.666687 | 6.068153 | -0.01033534 | 0.01688027 | 42.57577 |
| 3 | VolTarget | 0.02299515 | 0.5576821 | 1.005953 | -0.04557621 | 0.0028 | 7.005375 |
| 4 | AC | 0.01098327 | 0.2704915 | 0.3791902 | -0.0332168 | 0.01613175 | 40.67655 |
| 4 | BuyHold | 0.1741077 | 1.889687 | 2.438003 | -0.05933203 | 0.002777778 | 7.013923 |
| 4 | DQN_V1 | 0.01936448 | 0.321692 | 0.4718789 | -0.06835739 | 0.09256128 | 234.187 |
| 4 | DQN_V2 | -0.000484729 | -0.007190992 | -0.02206896 | -0.07107601 | 0.09557695 | 238.9865 |
| 4 | DQN_V3 | 0.006949173 | 0.1126462 | 0.1482157 | -0.07374914 | 0.04480725 | 110.7355 |
| 4 | DQN_V3_HOLD_ONLY | 0.0005936239 | 0.04686773 | 0.136207 | -0.075034 | 0.05265869 | 131.8967 |
| 4 | EqualWeight | 0.004903758 | 0.1648211 | 0.257741 | -0.02555152 | 0.002777778 | 6.994568 |
| 4 | G0_V1 | 0.01611384 | 0.3963549 | 0.6129025 | -0.03492074 | 0.05051396 | 128.246 |
| 4 | G0_V2 | 0.006244579 | 0.1504394 | 0.2162076 | -0.04299418 | 0.05334789 | 134.4416 |
| 4 | G0_V3 | 0.009382903 | 0.2938736 | 0.4081997 | -0.04016158 | 0.02919301 | 73.42744 |
| 4 | MinVariance | 0.0272373 | 5.071647 | 8.633035 | -0.00200907 | 0.005059459 | 12.83981 |
| 4 | RiskParity | 0.02780563 | 1.047654 | 1.227092 | -0.01267374 | 0.02098671 | 53.7875 |
| 4 | VolTarget | 0.004903758 | 0.1648211 | 0.257741 | -0.02555152 | 0.002777778 | 6.994568 |

All50 matched fold/seed tuples for each of AC,DQN_V2,DQN_V3,G0_V2,G0_V3. These250 rows make the transmission audit reviewable without selecting a seed:

| fold | seed | model | total_return | sharpe | sortino | max_drawdown | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 7 | AC | -0.05341407 | -0.2196414 | -0.3158599 | -0.2152728 | 0.002766798 | 6.998357 |
| 0 | 7 | DQN_V2 | 0.01990061 | 0.2147651 | 0.2741063 | -0.1128384 | 0.04942201 | 129.3511 |
| 0 | 7 | DQN_V3 | 0.1009067 | 0.5652915 | 0.6547773 | -0.1849206 | 0.04993747 | 134.0674 |
| 0 | 7 | G0_V2 | -0.009654649 | -0.05673876 | -0.1009004 | -0.09380299 | 0.02609441 | 68.28846 |
| 0 | 7 | G0_V3 | 0.03713599 | 0.5129651 | 0.8529739 | -0.05941738 | 0.02635214 | 69.41892 |
| 0 | 13 | AC | 0.1401478 | 1.050456 | 1.126829 | -0.1351103 | 0.002766798 | 6.998046 |
| 0 | 13 | DQN_V2 | -0.1980713 | -1.274684 | -1.446804 | -0.2298019 | 0.04165942 | 96.31198 |
| 0 | 13 | DQN_V3 | -0.1179716 | -0.5606849 | -0.606245 | -0.2166368 | 0.0463987 | 105.0233 |
| 0 | 13 | G0_V2 | -0.04121367 | -0.2574742 | -0.2510618 | -0.1753172 | 0.02185738 | 53.25066 |
| 0 | 13 | G0_V3 | 0.00553178 | 0.1116429 | 0.1099438 | -0.1761552 | 0.02458275 | 60.36963 |
| 0 | 21 | AC | -0.1678638 | -0.6437492 | -0.9164524 | -0.3359861 | 0.002766798 | 6.986033 |
| 0 | 21 | DQN_V2 | 0.07782109 | 0.5420966 | 0.5673688 | -0.1457309 | 0.07899018 | 207.2598 |
| 0 | 21 | DQN_V3 | 0.01113257 | 0.1666862 | 0.2205879 | -0.07440776 | 0.04640596 | 121.7613 |
| 0 | 21 | G0_V2 | -0.03813271 | -0.3096038 | -0.4476005 | -0.148497 | 0.04032513 | 103.0196 |
| 0 | 21 | G0_V3 | -0.07543942 | -0.5316853 | -0.7750464 | -0.1713191 | 0.02458638 | 62.6727 |
| 0 | 37 | AC | 0.1401478 | 1.050456 | 1.126829 | -0.1351103 | 0.002766798 | 6.998046 |
| 0 | 37 | DQN_V2 | -0.0134744 | -0.01377065 | -0.01900644 | -0.1296664 | 0.06445464 | 155.9735 |
| 0 | 37 | DQN_V3 | -0.02182743 | -0.007095229 | -0.007987718 | -0.2440517 | 0.05529042 | 134.2152 |
| 0 | 37 | G0_V2 | 0.06712805 | 0.7677744 | 0.8496725 | -0.1136012 | 0.03357119 | 85.83715 |
| 0 | 37 | G0_V3 | 0.05906856 | 0.4497102 | 0.4551476 | -0.1811057 | 0.02902861 | 74.15138 |
| 0 | 42 | AC | 0.05513775 | 1.35279 | 1.549264 | -0.04672494 | 0.002766798 | 7.001411 |
| 0 | 42 | DQN_V2 | -0.01158226 | 0.02097458 | 0.02674561 | -0.1865865 | 0.07343978 | 178.864 |
| 0 | 42 | DQN_V3 | 0.09401612 | 0.5943241 | 0.6484003 | -0.1456511 | 0.03865613 | 103.9465 |
| 0 | 42 | G0_V2 | 0.02477428 | 0.3027883 | 0.3595525 | -0.1108904 | 0.03810329 | 96.40493 |
| 0 | 42 | G0_V3 | 0.07832879 | 0.8224344 | 0.8757543 | -0.09307932 | 0.02071146 | 54.87017 |
| 0 | 61 | AC | 0.05513775 | 1.35279 | 1.549264 | -0.04672494 | 0.002766798 | 7.001411 |
| 0 | 61 | DQN_V2 | -0.09547892 | -0.6035129 | -0.7769231 | -0.1479202 | 0.07061533 | 169.8346 |
| 0 | 61 | DQN_V3 | -0.1053718 | -0.3847718 | -0.4771709 | -0.2453634 | 0.0449711 | 105.9899 |
| 0 | 61 | G0_V2 | -0.02048529 | -0.216686 | -0.2932006 | -0.06097216 | 0.03669106 | 92.204 |
| 0 | 61 | G0_V3 | -0.02251577 | -0.1348379 | -0.1627026 | -0.1319083 | 0.02386895 | 59.67411 |
| 0 | 73 | AC | 0.02787503 | 0.4500597 | 0.6439372 | -0.041726 | 0.002766798 | 7.001932 |
| 0 | 73 | DQN_V2 | -0.08693669 | -0.3039444 | -0.3645937 | -0.2453634 | 0.05533383 | 133.2297 |
| 0 | 73 | DQN_V3 | -0.03066465 | -0.1340652 | -0.1688539 | -0.1624727 | 0.04792972 | 118.9522 |
| 0 | 73 | G0_V2 | -0.02303655 | -0.1879603 | -0.2380087 | -0.1019861 | 0.02873411 | 72.59493 |
| 0 | 73 | G0_V3 | 0.001752022 | 0.06139836 | 0.08558146 | -0.0764301 | 0.02534826 | 64.88834 |
| 0 | 89 | AC | -0.1678638 | -0.6437492 | -0.9164524 | -0.3359861 | 0.002766798 | 6.986033 |
| 0 | 89 | DQN_V2 | -0.1850523 | -1.311725 | -1.555466 | -0.2310379 | 0.07579162 | 167.6407 |
| 0 | 89 | DQN_V3 | 0.04490597 | 0.4657838 | 0.7182072 | -0.06951037 | 0.04957691 | 131.7251 |
| 0 | 89 | G0_V2 | -0.1672939 | -1.300908 | -1.586133 | -0.2231822 | 0.03833059 | 90.90074 |
| 0 | 89 | G0_V3 | -0.05958629 | -0.3971258 | -0.6155581 | -0.1680222 | 0.02617185 | 66.77453 |
| 0 | 101 | AC | -0.05341407 | -0.2196414 | -0.3158599 | -0.2152728 | 0.002766798 | 6.998357 |
| 0 | 101 | DQN_V2 | -0.03863197 | -0.3422278 | -0.597997 | -0.1238835 | 0.06543306 | 171.2112 |
| 0 | 101 | DQN_V3 | 0.007873518 | 0.1257298 | 0.1723818 | -0.1126949 | 0.05339118 | 135.8109 |
| 0 | 101 | G0_V2 | -0.04257257 | -0.315413 | -0.5389926 | -0.1441059 | 0.03409993 | 88.57879 |
| 0 | 101 | G0_V3 | -0.01930648 | -0.08206963 | -0.1120762 | -0.143403 | 0.02807899 | 72.24962 |
| 0 | 137 | AC | 0.05580804 | 0.622037 | 0.9646596 | -0.0577938 | 0.01902648 | 50.74907 |
| 0 | 137 | DQN_V2 | -0.03244064 | -0.2171318 | -0.3082337 | -0.09274567 | 0.05702073 | 143.4822 |
| 0 | 137 | DQN_V3 | 0.07084759 | 0.5349575 | 0.6850893 | -0.1186837 | 0.03935569 | 105.6108 |
| 0 | 137 | G0_V2 | 0.01291702 | 0.1845613 | 0.2977123 | -0.05650321 | 0.03538821 | 92.00686 |
| 0 | 137 | G0_V3 | 0.06802414 | 0.7822174 | 1.176108 | -0.07141978 | 0.0273709 | 73.40259 |
| 1 | 7 | AC | -0.1089924 | -1.615178 | -2.66559 | -0.1135783 | 0.002777778 | 6.961013 |
| 1 | 7 | DQN_V2 | 0.05534308 | 0.9294798 | 1.61291 | -0.03622506 | 0.1011404 | 262.2919 |
| 1 | 7 | DQN_V3 | 0.1031231 | 1.627729 | 2.157405 | -0.03296091 | 0.02795957 | 72.76116 |
| 1 | 7 | G0_V2 | -0.02935149 | -0.5729021 | -0.9496639 | -0.03542344 | 0.05164163 | 127.6432 |
| 1 | 7 | G0_V3 | -0.006962218 | -0.1939843 | -0.296642 | -0.03794176 | 0.01536868 | 38.04538 |
| 1 | 13 | AC | -0.1089924 | -1.615178 | -2.66559 | -0.1135783 | 0.002777778 | 6.961013 |
| 1 | 13 | DQN_V2 | 0.002622426 | 0.07328755 | 0.1076547 | -0.08090097 | 0.08236255 | 201.0187 |
| 1 | 13 | DQN_V3 | -0.004726997 | -0.03505066 | -0.04993299 | -0.07538596 | 0.02920281 | 70.94832 |
| 1 | 13 | G0_V2 | -0.05405344 | -1.038412 | -1.574024 | -0.07596967 | 0.04257016 | 101.5433 |
| 1 | 13 | G0_V3 | -0.05730116 | -1.114065 | -1.583937 | -0.07709482 | 0.0159903 | 38.41439 |
| 1 | 21 | AC | 0.01724685 | 0.6016881 | 0.9585206 | -0.02659583 | 0.002777778 | 6.987559 |
| 1 | 21 | DQN_V2 | -0.02491689 | -0.3766804 | -0.6045932 | -0.0558705 | 0.0789692 | 195.5797 |
| 1 | 21 | DQN_V3 | -0.0547834 | -0.9449865 | -1.431175 | -0.08307045 | 0.04018239 | 95.67605 |
| 1 | 21 | G0_V2 | -0.003601566 | -0.07205819 | -0.12124 | -0.03767524 | 0.04063539 | 101.4761 |
| 1 | 21 | G0_V3 | -0.01908122 | -0.497701 | -0.8234584 | -0.0470972 | 0.02148008 | 52.84447 |
| 1 | 37 | AC | -0.005354082 | -0.1491658 | -0.2367274 | -0.0309616 | 0.02619048 | 65.61806 |
| 1 | 37 | DQN_V2 | -0.0005354035 | 0.02329917 | 0.03816034 | -0.04903891 | 0.1039081 | 256.3222 |
| 1 | 37 | DQN_V3 | 0.0272432 | 0.4490321 | 0.7057285 | -0.04726423 | 0.045 | 114.6629 |
| 1 | 37 | G0_V2 | -0.00122738 | -0.01434076 | -0.02335708 | -0.03127612 | 0.05975704 | 148.3776 |
| 1 | 37 | G0_V3 | 0.01159012 | 0.3017253 | 0.4738138 | -0.03480793 | 0.03399604 | 85.8268 |
| 1 | 42 | AC | 0.01724685 | 0.6016881 | 0.9585206 | -0.02659583 | 0.002777778 | 6.987559 |
| 1 | 42 | DQN_V2 | 0.04598646 | 0.7784964 | 1.171375 | -0.05040512 | 0.08516471 | 213.2106 |
| 1 | 42 | DQN_V3 | 0.04318614 | 0.788722 | 1.328835 | -0.04509223 | 0.04952134 | 126.914 |
| 1 | 42 | G0_V2 | 0.03214265 | 0.8479578 | 1.346403 | -0.03209452 | 0.04309823 | 108.3007 |
| 1 | 42 | G0_V3 | 0.03046327 | 0.841153 | 1.509778 | -0.03160162 | 0.02614956 | 66.45564 |
| 1 | 61 | AC | -0.004693407 | -0.04925908 | -0.07493033 | -0.04075387 | 0.06963069 | 172.6629 |
| 1 | 61 | DQN_V2 | 0.02436114 | 0.4173843 | 0.623741 | -0.0546676 | 0.1015347 | 258.0986 |
| 1 | 61 | DQN_V3 | -0.07370817 | -1.340156 | -1.933726 | -0.08770448 | 0.04462863 | 106.4446 |
| 1 | 61 | G0_V2 | 0.0142861 | 0.3687463 | 0.6106101 | -0.03614445 | 0.07210647 | 181.1793 |
| 1 | 61 | G0_V3 | -0.03581688 | -0.7455083 | -1.075675 | -0.05223566 | 0.04637366 | 113.1603 |
| 1 | 73 | AC | -0.02179776 | -0.5940994 | -1.063249 | -0.03903154 | 0.002777778 | 6.987745 |
| 1 | 73 | DQN_V2 | 0.01257538 | 0.2153424 | 0.3007558 | -0.06073698 | 0.05898229 | 148.1652 |
| 1 | 73 | DQN_V3 | -0.02915486 | -0.3645363 | -0.534007 | -0.0556326 | 0.04323972 | 106.5776 |
| 1 | 73 | G0_V2 | -0.00406412 | -0.07740725 | -0.1128312 | -0.04958755 | 0.0307213 | 76.38227 |
| 1 | 73 | G0_V3 | -0.0248623 | -0.5041799 | -0.7838797 | -0.04113289 | 0.02265161 | 55.87291 |
| 1 | 89 | AC | 0.09641085 | 1.314699 | 1.896846 | -0.0337044 | 0.03214286 | 85.7714 |
| 1 | 89 | DQN_V2 | 0.06253457 | 0.9428792 | 1.556827 | -0.03446781 | 0.09260272 | 238.0913 |
| 1 | 89 | DQN_V3 | -0.05566656 | -0.8149292 | -1.131421 | -0.1008459 | 0.05014991 | 119.9884 |
| 1 | 89 | G0_V2 | 0.08251064 | 1.889644 | 3.442886 | -0.02099079 | 0.05663915 | 147.6676 |
| 1 | 89 | G0_V3 | 0.01872998 | 0.3962358 | 0.569824 | -0.04796031 | 0.04065591 | 102.2959 |
| 1 | 101 | AC | -0.02179776 | -0.5940994 | -1.063249 | -0.03903154 | 0.002777778 | 6.987745 |
| 1 | 101 | DQN_V2 | 0.04622836 | 0.6616716 | 0.9510855 | -0.05160718 | 0.0690675 | 173.3407 |
| 1 | 101 | DQN_V3 | 0.09924836 | 1.322777 | 1.905016 | -0.03590669 | 0.01990829 | 50.00877 |
| 1 | 101 | G0_V2 | 0.01248822 | 0.3306908 | 0.5152416 | -0.04429517 | 0.03592264 | 89.28478 |
| 1 | 101 | G0_V3 | 0.03795668 | 0.9969355 | 1.609655 | -0.03125367 | 0.01134303 | 28.22532 |
| 1 | 137 | AC | -0.02179776 | -0.5940994 | -1.063249 | -0.03903154 | 0.002777778 | 6.987745 |
| 1 | 137 | DQN_V2 | -0.01416357 | -0.1800477 | -0.2449815 | -0.0832284 | 0.09793061 | 242.074 |
| 1 | 137 | DQN_V3 | 0.03867753 | 0.6633939 | 1.105568 | -0.04731104 | 0.07602602 | 192.1321 |
| 1 | 137 | G0_V2 | -0.01726509 | -0.4446139 | -0.6678539 | -0.05564999 | 0.05035419 | 124.3187 |
| 1 | 137 | G0_V3 | 0.008512476 | 0.2341129 | 0.4075831 | -0.03928123 | 0.03908444 | 97.57041 |
| 2 | 7 | AC | -0.0246523 | -0.1742743 | -0.2971147 | -0.08118836 | 0.002788845 | 7.006037 |
| 2 | 7 | DQN_V2 | -0.04717968 | -0.3751847 | -0.5652157 | -0.09838801 | 0.1143903 | 282.0067 |
| 2 | 7 | DQN_V3 | -0.00175061 | 0.06321096 | 0.09671674 | -0.1109828 | 0.03253534 | 81.4318 |
| 2 | 7 | G0_V2 | -0.03172361 | -0.4953522 | -0.7475521 | -0.06261327 | 0.05795214 | 143.8873 |
| 2 | 7 | G0_V3 | -0.005995224 | -0.09620679 | -0.1638591 | -0.0496235 | 0.01766209 | 44.22333 |
| 2 | 13 | AC | -0.0246523 | -0.1742743 | -0.2971147 | -0.08118836 | 0.002788845 | 7.006037 |
| 2 | 13 | DQN_V2 | -0.2586175 | -2.560654 | -3.776265 | -0.2614973 | 0.08132444 | 180.104 |
| 2 | 13 | DQN_V3 | -0.1904963 | -1.944602 | -2.577474 | -0.2154804 | 0.09651737 | 225.0837 |
| 2 | 13 | G0_V2 | -0.1466176 | -2.046333 | -3.160407 | -0.1619504 | 0.04141919 | 97.54569 |
| 2 | 13 | G0_V3 | -0.1084053 | -1.624192 | -2.564442 | -0.1356439 | 0.04965311 | 119.9743 |
| 2 | 21 | AC | -0.2094473 | -1.603822 | -2.863915 | -0.25729 | 0.002788845 | 6.995557 |
| 2 | 21 | DQN_V2 | -0.1293118 | -1.257206 | -1.646036 | -0.1400204 | 0.1059137 | 250.6613 |
| 2 | 21 | DQN_V3 | -0.1489511 | -1.181158 | -1.7229 | -0.200828 | 0.03957705 | 91.01922 |
| 2 | 21 | G0_V2 | -0.1680448 | -1.741034 | -3.018004 | -0.1965079 | 0.05315608 | 122.0851 |
| 2 | 21 | G0_V3 | -0.1766875 | -1.818214 | -3.072532 | -0.2107481 | 0.02118295 | 48.20646 |
| 2 | 37 | AC | -0.0646638 | -1.295001 | -2.357366 | -0.08892754 | 0.002788845 | 6.995147 |
| 2 | 37 | DQN_V2 | -0.1313395 | -1.464264 | -2.152128 | -0.1802219 | 0.09002291 | 209.3862 |
| 2 | 37 | DQN_V3 | -0.1072368 | -0.9285623 | -1.188743 | -0.13869 | 0.08187912 | 195.1769 |
| 2 | 37 | G0_V2 | -0.09787491 | -1.600567 | -2.554952 | -0.1334011 | 0.04640588 | 110.157 |
| 2 | 37 | G0_V3 | -0.08461554 | -1.289531 | -1.996507 | -0.1085645 | 0.04233398 | 101.7459 |
| 2 | 42 | AC | -0.07316557 | -1.540355 | -2.588155 | -0.09299473 | 0.002788845 | 6.995232 |
| 2 | 42 | DQN_V2 | -0.1143694 | -0.9455033 | -1.369795 | -0.1738152 | 0.07791957 | 185.9802 |
| 2 | 42 | DQN_V3 | -0.07831358 | -0.6764487 | -0.9697688 | -0.1214829 | 0.06514147 | 153.0042 |
| 2 | 42 | G0_V2 | -0.09281855 | -1.219833 | -1.864043 | -0.1249014 | 0.04011516 | 96.26179 |
| 2 | 42 | G0_V3 | -0.07462789 | -1.064349 | -1.55614 | -0.1041495 | 0.03396516 | 80.70297 |
| 2 | 61 | AC | -0.0611046 | -1.348878 | -2.23178 | -0.08261703 | 0.02151394 | 51.74516 |
| 2 | 61 | DQN_V2 | -0.158141 | -1.305341 | -1.848931 | -0.1753973 | 0.07022735 | 161.9035 |
| 2 | 61 | DQN_V3 | -0.1432846 | -1.245856 | -1.716549 | -0.1689696 | 0.05909015 | 141.1124 |
| 2 | 61 | G0_V2 | -0.1089186 | -1.650614 | -2.431512 | -0.1266482 | 0.04539256 | 106.9193 |
| 2 | 61 | G0_V3 | -0.1010978 | -1.567198 | -2.41761 | -0.1185591 | 0.03857031 | 92.74379 |
| 2 | 73 | AC | -0.0646638 | -1.295001 | -2.357366 | -0.08892754 | 0.002788845 | 6.995147 |
| 2 | 73 | DQN_V2 | -0.09779973 | -0.9104638 | -1.412935 | -0.1709177 | 0.1318695 | 314.6692 |
| 2 | 73 | DQN_V3 | -0.1396745 | -1.201888 | -1.748795 | -0.164025 | 0.05440651 | 125.4046 |
| 2 | 73 | G0_V2 | -0.08012559 | -1.246946 | -2.045263 | -0.1266768 | 0.06732917 | 161.6094 |
| 2 | 73 | G0_V3 | -0.1012732 | -1.52665 | -2.438231 | -0.124678 | 0.02859768 | 67.66386 |
| 2 | 89 | AC | -0.0646638 | -1.295001 | -2.357366 | -0.08892754 | 0.002788845 | 6.995147 |
| 2 | 89 | DQN_V2 | -0.09693198 | -1.054358 | -1.469428 | -0.1221914 | 0.09695295 | 234.9746 |
| 2 | 89 | DQN_V3 | -0.1614879 | -1.420488 | -1.798866 | -0.1858568 | 0.06484768 | 145.9635 |
| 2 | 89 | G0_V2 | -0.08000877 | -1.367496 | -2.197775 | -0.1015171 | 0.04987089 | 120.8733 |
| 2 | 89 | G0_V3 | -0.1126016 | -1.778157 | -2.625614 | -0.1349761 | 0.03381826 | 79.05964 |
| 2 | 101 | AC | -0.0246523 | -0.1742743 | -0.2971147 | -0.08118836 | 0.002788845 | 7.006037 |
| 2 | 101 | DQN_V2 | -0.09130819 | -0.7159957 | -1.083898 | -0.1602505 | 0.07637361 | 189.2137 |
| 2 | 101 | DQN_V3 | -0.142517 | -1.400888 | -1.876363 | -0.1590539 | 0.06727867 | 157.6252 |
| 2 | 101 | G0_V2 | -0.05421388 | -0.8146161 | -1.291782 | -0.09875631 | 0.03958123 | 98.68242 |
| 2 | 101 | G0_V3 | -0.08158057 | -1.467511 | -2.642611 | -0.09867725 | 0.03471504 | 84.08679 |
| 2 | 137 | AC | -0.0646638 | -1.295001 | -2.357366 | -0.08892754 | 0.002788845 | 6.995147 |
| 2 | 137 | DQN_V2 | 0.008569172 | 0.1355872 | 0.1941318 | -0.07497893 | 0.09113482 | 232.9419 |
| 2 | 137 | DQN_V3 | -0.1395012 | -1.118876 | -1.61698 | -0.2102859 | 0.06868374 | 161.7023 |
| 2 | 137 | G0_V2 | -0.02757216 | -0.4108852 | -0.6710056 | -0.06007564 | 0.04680247 | 116.2406 |
| 2 | 137 | G0_V3 | -0.1012556 | -1.364914 | -2.249275 | -0.1484457 | 0.03573629 | 85.57995 |
| 3 | 7 | AC | -0.05763908 | -0.8167642 | -1.327405 | -0.0880623 | 0.0028 | 7.009863 |
| 3 | 7 | DQN_V2 | 0.1029987 | 1.224724 | 1.882889 | -0.0743377 | 0.07384438 | 197.3213 |
| 3 | 7 | DQN_V3 | 0.09605284 | 1.178235 | 1.979533 | -0.05440541 | 0.02561857 | 67.66137 |
| 3 | 7 | G0_V2 | 0.02173143 | 0.5395484 | 0.8664799 | -0.04284098 | 0.03808219 | 96.60736 |
| 3 | 7 | G0_V3 | 0.01828829 | 0.4448598 | 0.7426555 | -0.03898593 | 0.01420929 | 35.79922 |
| 3 | 13 | AC | 0.1111108 | 1.403821 | 2.239127 | -0.08695542 | 0.0028 | 7.025524 |
| 3 | 13 | DQN_V2 | 0.07592237 | 1.007685 | 1.650742 | -0.07888379 | 0.07478953 | 195.5154 |
| 3 | 13 | DQN_V3 | 0.08645529 | 1.360747 | 2.133505 | -0.05721497 | 0.0460893 | 119.6742 |
| 3 | 13 | G0_V2 | 0.09377809 | 1.291762 | 2.091294 | -0.07563765 | 0.03879476 | 101.2021 |
| 3 | 13 | G0_V3 | 0.09896355 | 1.444529 | 2.309767 | -0.07215474 | 0.02444465 | 63.34625 |
| 3 | 21 | AC | 0.01188968 | 0.2852958 | 0.5220466 | -0.0512472 | 0.0028 | 7.006037 |
| 3 | 21 | DQN_V2 | 0.1948769 | 2.365381 | 3.97895 | -0.0386944 | 0.08454134 | 227.9095 |
| 3 | 21 | DQN_V3 | 0.08325668 | 1.022066 | 1.578052 | -0.07598345 | 0.03105887 | 81.29545 |
| 3 | 21 | G0_V2 | 0.1002619 | 1.848803 | 3.099244 | -0.03622653 | 0.04367067 | 113.1218 |
| 3 | 21 | G0_V3 | 0.0480028 | 0.9861203 | 1.572011 | -0.05499759 | 0.01692944 | 43.21415 |
| 3 | 37 | AC | -0.09482951 | -1.086266 | -1.778615 | -0.1097967 | 0.0028 | 6.955935 |
| 3 | 37 | DQN_V2 | 0.1889847 | 2.187988 | 3.583074 | -0.04334797 | 0.06262205 | 168.7926 |
| 3 | 37 | DQN_V3 | -0.02430957 | -0.2897835 | -0.4172088 | -0.1073542 | 0.05431067 | 133.6582 |
| 3 | 37 | G0_V2 | 0.04100046 | 2.124252 | 2.739631 | -0.008194898 | 0.03271102 | 83.07764 |
| 3 | 37 | G0_V3 | -0.05759387 | -1.729101 | -1.986701 | -0.06024495 | 0.02855534 | 69.57664 |
| 3 | 42 | AC | 0.04409241 | 1.099815 | 1.801143 | -0.04162669 | 0.0028 | 7.008044 |
| 3 | 42 | DQN_V2 | 0.145693 | 1.744513 | 2.733158 | -0.07259518 | 0.07221715 | 191.4007 |
| 3 | 42 | DQN_V3 | 0.1305232 | 1.773893 | 2.754706 | -0.05661672 | 0.0557688 | 148.0062 |
| 3 | 42 | G0_V2 | 0.09441313 | 1.707545 | 2.690117 | -0.05486547 | 0.03718857 | 96.4012 |
| 3 | 42 | G0_V3 | 0.08701662 | 1.778597 | 2.93264 | -0.04867948 | 0.0292844 | 75.91457 |
| 3 | 61 | AC | 0.01188968 | 0.2852958 | 0.5220466 | -0.0512472 | 0.0028 | 7.006037 |
| 3 | 61 | DQN_V2 | 0.09393094 | 1.124217 | 1.843352 | -0.0722074 | 0.04776726 | 123.8303 |
| 3 | 61 | DQN_V3 | 0.1292818 | 1.533871 | 2.505631 | -0.06445022 | 0.0288269 | 75.48836 |
| 3 | 61 | G0_V2 | 0.05318974 | 1.077301 | 1.82312 | -0.05174853 | 0.02528363 | 64.31489 |
| 3 | 61 | G0_V3 | 0.07013567 | 1.423313 | 2.283859 | -0.04748212 | 0.01549345 | 39.61409 |
| 3 | 73 | AC | 0.04409241 | 1.099815 | 1.801143 | -0.04162669 | 0.0028 | 7.008044 |
| 3 | 73 | DQN_V2 | 0.1101749 | 1.515976 | 2.491952 | -0.05091668 | 0.09582659 | 251.9561 |
| 3 | 73 | DQN_V3 | 0.09361117 | 1.344299 | 2.229661 | -0.05878651 | 0.04827486 | 126.1803 |
| 3 | 73 | G0_V2 | 0.07717642 | 1.530734 | 2.537714 | -0.04031528 | 0.04899329 | 126.5065 |
| 3 | 73 | G0_V3 | 0.06897255 | 1.392906 | 2.354042 | -0.04979758 | 0.02553743 | 65.65584 |
| 3 | 89 | AC | 0.1646267 | 1.766151 | 2.845614 | -0.07053841 | 0.0028 | 7.04266 |
| 3 | 89 | DQN_V2 | 0.034904 | 0.5130454 | 0.8205955 | -0.0846788 | 0.1033853 | 268.8273 |
| 3 | 89 | DQN_V3 | 0.08913795 | 1.364137 | 2.440309 | -0.04986229 | 0.04081028 | 105.0579 |
| 3 | 89 | G0_V2 | 0.09887849 | 1.393327 | 2.147161 | -0.0669798 | 0.05277264 | 139.7864 |
| 3 | 89 | G0_V3 | 0.1269085 | 1.756418 | 2.900325 | -0.06005678 | 0.02180514 | 56.74765 |
| 3 | 101 | AC | -0.07663737 | -0.931301 | -1.477037 | -0.1113473 | 0.02324425 | 57.13662 |
| 3 | 101 | DQN_V2 | 0.1401656 | 1.648048 | 2.673119 | -0.05580843 | 0.05176615 | 134.7722 |
| 3 | 101 | DQN_V3 | 0.1206435 | 1.472988 | 2.355715 | -0.07156092 | 0.04116141 | 105.8012 |
| 3 | 101 | G0_V2 | 0.02979354 | 1.034413 | 1.48476 | -0.02251964 | 0.03489168 | 88.40309 |
| 3 | 101 | G0_V3 | 0.0201039 | 0.8251155 | 1.008441 | -0.01259971 | 0.03152637 | 79.32838 |
| 3 | 137 | AC | -0.01305024 | -0.04197489 | -0.07504388 | -0.1615641 | 0.0028 | 7.044138 |
| 3 | 137 | DQN_V2 | 0.0329536 | 0.5289304 | 0.7830854 | -0.05978936 | 0.09934119 | 255.3089 |
| 3 | 137 | DQN_V3 | 0.0992023 | 1.294 | 1.955812 | -0.05402557 | 0.03097993 | 81.07595 |
| 3 | 137 | G0_V2 | 0.01129528 | 0.176886 | 0.2836222 | -0.1065718 | 0.05083059 | 127.2232 |
| 3 | 137 | G0_V3 | 0.04373891 | 0.5702847 | 0.9265381 | -0.08687625 | 0.01688996 | 42.47811 |
| 4 | 7 | AC | -0.006841561 | -0.1759384 | -0.2721738 | -0.03047948 | 0.002777778 | 6.994088 |
| 4 | 7 | DQN_V2 | -0.05514632 | -0.8036521 | -1.086522 | -0.1274623 | 0.1047218 | 249.8587 |
| 4 | 7 | DQN_V3 | -0.110372 | -1.55305 | -2.061437 | -0.1110438 | 0.05033833 | 118.4951 |
| 4 | 7 | G0_V2 | -0.03058335 | -0.7487756 | -1.104801 | -0.06199062 | 0.05339266 | 130.8712 |
| 4 | 7 | G0_V3 | -0.05920326 | -1.439186 | -2.001679 | -0.05920326 | 0.02624059 | 63.98295 |
| 4 | 13 | AC | 0.02880791 | 0.9120075 | 1.452989 | -0.01658969 | 0.002777778 | 6.993434 |
| 4 | 13 | DQN_V2 | 0.08815549 | 1.263842 | 1.818456 | -0.03418123 | 0.09670639 | 251.9129 |
| 4 | 13 | DQN_V3 | 0.04608669 | 0.698141 | 0.9457949 | -0.08494186 | 0.04199796 | 105.7009 |
| 4 | 13 | G0_V2 | 0.05878795 | 1.494409 | 2.204336 | -0.01613081 | 0.04974208 | 128.3218 |
| 4 | 13 | G0_V3 | 0.03799382 | 0.9313178 | 1.313619 | -0.04580246 | 0.02238787 | 56.96277 |
| 4 | 21 | AC | 0.09275085 | 1.339716 | 1.979316 | -0.03802615 | 0.002777778 | 6.988785 |
| 4 | 21 | DQN_V2 | 0.02313097 | 0.3596385 | 0.4987428 | -0.05453309 | 0.08238014 | 209.4654 |
| 4 | 21 | DQN_V3 | -0.03776212 | -0.5053056 | -0.6854082 | -0.07112693 | 0.06166946 | 150.4168 |
| 4 | 21 | G0_V2 | 0.05834605 | 1.072015 | 1.423483 | -0.03689406 | 0.04257896 | 111.0112 |
| 4 | 21 | G0_V3 | 0.02666641 | 0.5500068 | 0.6808236 | -0.03757138 | 0.03202521 | 81.78792 |
| 4 | 37 | AC | -0.009564385 | -0.5833734 | -0.7119553 | -0.02832283 | 0.07730159 | 192.6206 |
| 4 | 37 | DQN_V2 | 0.04484737 | 0.6858039 | 0.9985667 | -0.06561363 | 0.1035386 | 262.4793 |
| 4 | 37 | DQN_V3 | 0.09730151 | 1.644785 | 2.206786 | -0.03514969 | 0.04920604 | 131.1324 |
| 4 | 37 | G0_V2 | 0.0209972 | 0.5912163 | 0.9098752 | -0.03549451 | 0.07803234 | 196.3248 |
| 4 | 37 | G0_V3 | 0.04487724 | 1.400021 | 2.007082 | -0.01791316 | 0.05602564 | 143.6844 |
| 4 | 42 | AC | -0.006841561 | -0.1759384 | -0.2721738 | -0.03047948 | 0.002777778 | 6.994088 |
| 4 | 42 | DQN_V2 | -0.0494728 | -0.8494779 | -1.20412 | -0.07915856 | 0.1084601 | 271.4425 |
| 4 | 42 | DQN_V3 | -0.01774641 | -0.2306207 | -0.3169141 | -0.05249806 | 0.05481516 | 137.5122 |
| 4 | 42 | G0_V2 | -0.02798728 | -0.722252 | -0.9920844 | -0.04217702 | 0.05561892 | 139.5882 |
| 4 | 42 | G0_V3 | -0.0115135 | -0.266525 | -0.3926657 | -0.03741554 | 0.02816155 | 70.71392 |
| 4 | 61 | AC | 0.00366694 | 0.5124427 | 0.2968857 | -0.005827514 | 0.01809524 | 45.75111 |
| 4 | 61 | DQN_V2 | -0.06848114 | -0.9993256 | -1.45398 | -0.09994524 | 0.09618232 | 229.6124 |
| 4 | 61 | DQN_V3 | 0.01128792 | 0.2254805 | 0.3561731 | -0.07007593 | 0.05170686 | 126.955 |
| 4 | 61 | G0_V2 | -0.03225524 | -0.931479 | -1.34959 | -0.04979786 | 0.05330985 | 130.9049 |
| 4 | 61 | G0_V3 | 0.008371352 | 0.3021357 | 0.4741961 | -0.03347962 | 0.0329566 | 82.38123 |
| 4 | 73 | AC | -0.008220201 | -0.2154898 | -0.3328741 | -0.03047948 | 0.004174603 | 10.46314 |
| 4 | 73 | DQN_V2 | 0.05110605 | 0.7266802 | 0.9270981 | -0.03905064 | 0.08911847 | 231.8118 |
| 4 | 73 | DQN_V3 | 0.1318205 | 1.582101 | 1.954819 | -0.05534601 | 0.01726115 | 44.47725 |
| 4 | 73 | G0_V2 | 0.02176723 | 0.5294062 | 0.732009 | -0.02782243 | 0.04657429 | 118.9612 |
| 4 | 73 | G0_V3 | 0.06060051 | 1.41695 | 1.996132 | -0.02200723 | 0.01071788 | 27.17609 |
| 4 | 89 | AC | 0.02026767 | 0.3675134 | 0.5171319 | -0.03802615 | 0.02539683 | 65.25057 |
| 4 | 89 | DQN_V2 | 0.0003704763 | 0.04111924 | 0.05353511 | -0.07443522 | 0.104358 | 258.8745 |
| 4 | 89 | DQN_V3 | -0.002554465 | 0.002438116 | 0.003113775 | -0.0854392 | 0.0349624 | 84.11561 |
| 4 | 89 | G0_V2 | 0.01292999 | 0.2876652 | 0.4133147 | -0.04364419 | 0.05899859 | 149.3282 |
| 4 | 89 | G0_V3 | 0.01034636 | 0.2312079 | 0.2849725 | -0.03958328 | 0.02805557 | 69.78001 |
| 4 | 101 | AC | 0.03948864 | 1.130727 | 1.756072 | -0.02279297 | 0.02246032 | 57.73046 |
| 4 | 101 | DQN_V2 | -0.009224505 | -0.07600976 | -0.1177871 | -0.07366854 | 0.06957328 | 172.4382 |
| 4 | 101 | DQN_V3 | 0.03075712 | 0.4207952 | 0.5378246 | -0.07198256 | 0.03974163 | 98.98235 |
| 4 | 101 | G0_V2 | 0.01641145 | 0.4022081 | 0.6306865 | -0.03996994 | 0.04379458 | 110.6575 |
| 4 | 101 | G0_V3 | 0.03591201 | 0.7474989 | 1.022192 | -0.03922574 | 0.03078351 | 78.18221 |
| 4 | 137 | AC | -0.0436816 | -0.4067503 | -0.6213154 | -0.09114428 | 0.002777778 | 6.979256 |
| 4 | 137 | DQN_V2 | -0.03013287 | -0.4205284 | -0.6546788 | -0.06271167 | 0.1007303 | 251.969 |
| 4 | 137 | DQN_V3 | -0.07932706 | -1.158303 | -1.458594 | -0.09988743 | 0.04637355 | 109.5676 |
| 4 | 137 | G0_V2 | -0.03596821 | -0.4700196 | -0.7051527 | -0.07602036 | 0.05143658 | 128.4467 |
| 4 | 137 | G0_V3 | -0.06022189 | -0.9346922 | -1.302676 | -0.06941409 | 0.02457566 | 59.62283 |

## Appendix B. Every paired delta and descriptive transmission ratio

DQN_V3 minus DQN_V2; abs_dd positive=worse.

| fold | seed | sharpe | abs_dd | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- |
| 0 | 7 | 0.3505265 | 0.0720822 | 0.0005154616 | 4.716289 |
| 0 | 13 | 0.7139991 | -0.01316513 | 0.004739278 | 8.711288 |
| 0 | 21 | -0.3754104 | -0.07132317 | -0.03258422 | -85.49853 |
| 0 | 37 | 0.00667542 | 0.1143852 | -0.009164223 | -21.75829 |
| 0 | 42 | 0.5733496 | -0.04093539 | -0.03478366 | -74.91747 |
| 0 | 61 | 0.2187411 | 0.09744317 | -0.02564423 | -63.84477 |
| 0 | 73 | 0.1698792 | -0.08289063 | -0.007404111 | -14.27748 |
| 0 | 89 | 1.777509 | -0.1615275 | -0.02621471 | -35.91563 |
| 0 | 101 | 0.4679576 | -0.01118859 | -0.01204188 | -35.40023 |
| 0 | 137 | 0.7520893 | 0.02593806 | -0.01766504 | -37.87138 |
| 1 | 7 | 0.6982491 | -0.003264152 | -0.07318084 | -189.5307 |
| 1 | 13 | -0.1083382 | -0.005515006 | -0.05315974 | -130.0704 |
| 1 | 21 | -0.5683061 | 0.02719995 | -0.0387868 | -99.90367 |
| 1 | 37 | 0.4257329 | -0.001774677 | -0.05890814 | -141.6593 |
| 1 | 42 | 0.01022558 | -0.005312896 | -0.03564337 | -86.29662 |
| 1 | 61 | -1.75754 | 0.03303688 | -0.05690605 | -151.654 |
| 1 | 73 | -0.5798787 | -0.005104373 | -0.01574257 | -41.5876 |
| 1 | 89 | -1.757808 | 0.06637809 | -0.04245281 | -118.1029 |
| 1 | 101 | 0.6611059 | -0.01570049 | -0.04915922 | -123.3319 |
| 1 | 137 | 0.8434417 | -0.03591736 | -0.02190459 | -49.94189 |
| 2 | 7 | 0.4383957 | 0.0125948 | -0.08185499 | -200.5749 |
| 2 | 13 | 0.6160518 | -0.04601689 | 0.01519293 | 44.97975 |
| 2 | 21 | 0.07604756 | 0.06080763 | -0.06633669 | -159.642 |
| 2 | 37 | 0.5357013 | -0.04153194 | -0.008143794 | -14.2093 |
| 2 | 42 | 0.2690546 | -0.05233234 | -0.0127781 | -32.97602 |
| 2 | 61 | 0.05948457 | -0.006427733 | -0.0111372 | -20.79113 |
| 2 | 73 | -0.291424 | -0.006892702 | -0.07746299 | -189.2646 |
| 2 | 89 | -0.3661292 | 0.0636654 | -0.03210527 | -89.01112 |
| 2 | 101 | -0.6848919 | -0.001196675 | -0.009094939 | -31.58852 |
| 2 | 137 | -1.254464 | 0.1353069 | -0.02245109 | -71.23954 |
| 3 | 7 | -0.04648921 | -0.01993229 | -0.04822581 | -129.6599 |
| 3 | 13 | 0.353062 | -0.02166882 | -0.02870023 | -75.84119 |
| 3 | 21 | -1.343315 | 0.03728904 | -0.05348247 | -146.614 |
| 3 | 37 | -2.477771 | 0.06400624 | -0.008311372 | -35.1344 |
| 3 | 42 | 0.02938035 | -0.01597846 | -0.01644835 | -43.39443 |
| 3 | 61 | 0.4096538 | -0.00775718 | -0.01894036 | -48.34198 |
| 3 | 73 | -0.171677 | 0.007869835 | -0.04755172 | -125.7757 |
| 3 | 89 | 0.8510919 | -0.03481651 | -0.062575 | -163.7694 |
| 3 | 101 | -0.1750596 | 0.01575249 | -0.01060475 | -28.97091 |
| 3 | 137 | 0.7650695 | -0.005763793 | -0.06836126 | -174.2329 |
| 4 | 7 | -0.749398 | -0.01641853 | -0.05438349 | -131.3636 |
| 4 | 13 | -0.5657011 | 0.05076064 | -0.05470843 | -146.2121 |
| 4 | 21 | -0.8649442 | 0.01659384 | -0.02071068 | -59.04861 |
| 4 | 37 | 0.958981 | -0.03046394 | -0.05433261 | -131.3469 |
| 4 | 42 | 0.6188572 | -0.0266605 | -0.0536449 | -133.9302 |
| 4 | 61 | 1.224806 | -0.02986931 | -0.04447546 | -102.6574 |
| 4 | 73 | 0.8554213 | 0.01629537 | -0.07185732 | -187.3345 |
| 4 | 89 | -0.03868112 | 0.01100398 | -0.06939564 | -174.7589 |
| 4 | 101 | 0.496805 | -0.001685979 | -0.02983165 | -73.45581 |
| 4 | 137 | -0.7377745 | 0.03717576 | -0.05435675 | -142.4013 |

G0_V3 minus G0_V2; abs_dd positive=worse.

| fold | seed | sharpe | abs_dd | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- |
| 0 | 7 | 0.5697038 | -0.03438561 | 0.0002577309 | 1.130463 |
| 0 | 13 | 0.369117 | 0.0008380307 | 0.00272537 | 7.118976 |
| 0 | 21 | -0.2220816 | 0.02282212 | -0.01573875 | -40.34691 |
| 0 | 37 | -0.3180642 | 0.06750449 | -0.004542585 | -11.68577 |
| 0 | 42 | 0.5196461 | -0.0178111 | -0.01739183 | -41.53475 |
| 0 | 61 | 0.08184816 | 0.07093611 | -0.01282211 | -32.52989 |
| 0 | 73 | 0.2493587 | -0.02555602 | -0.003385849 | -7.706592 |
| 0 | 89 | 0.9037818 | -0.05516 | -0.01215874 | -24.12621 |
| 0 | 101 | 0.2333433 | -0.000702912 | -0.006020939 | -16.32917 |
| 0 | 137 | 0.5976561 | 0.01491657 | -0.008017316 | -18.60427 |
| 1 | 7 | 0.3789178 | 0.002518324 | -0.03627296 | -89.59778 |
| 1 | 13 | -0.07565299 | 0.001125155 | -0.02657987 | -63.12893 |
| 1 | 21 | -0.4256428 | 0.009421966 | -0.01915531 | -48.63164 |
| 1 | 37 | 0.316066 | 0.003531808 | -0.025761 | -62.55077 |
| 1 | 42 | -0.006804826 | -0.0004928951 | -0.01694867 | -41.84504 |
| 1 | 61 | -1.114255 | 0.01609121 | -0.02573281 | -68.01896 |
| 1 | 73 | -0.4267727 | -0.008454661 | -0.008069695 | -20.50936 |
| 1 | 89 | -1.493408 | 0.02696952 | -0.01598324 | -45.37174 |
| 1 | 101 | 0.6662447 | -0.0130415 | -0.02457961 | -61.05946 |
| 1 | 137 | 0.6787267 | -0.01636876 | -0.01126975 | -26.74832 |
| 2 | 7 | 0.3991454 | -0.01298977 | -0.04029005 | -99.66392 |
| 2 | 13 | 0.4221411 | -0.0263065 | 0.008233916 | 22.42859 |
| 2 | 21 | -0.07717905 | 0.01424026 | -0.03197313 | -73.87863 |
| 2 | 37 | 0.3110356 | -0.02483667 | -0.004071898 | -8.411031 |
| 2 | 42 | 0.155484 | -0.02075184 | -0.006150006 | -15.55882 |
| 2 | 61 | 0.08341573 | -0.008089076 | -0.00682225 | -14.17547 |
| 2 | 73 | -0.2797048 | -0.001998827 | -0.03873149 | -93.9455 |
| 2 | 89 | -0.4106612 | 0.03345901 | -0.01605263 | -41.81366 |
| 2 | 101 | -0.6528945 | -7.906341e-05 | -0.004866193 | -14.59564 |
| 2 | 137 | -0.954029 | 0.08837005 | -0.01106618 | -30.66067 |
| 3 | 7 | -0.09468861 | -0.003855053 | -0.0238729 | -60.80814 |
| 3 | 13 | 0.152767 | -0.003482913 | -0.01435011 | -37.85584 |
| 3 | 21 | -0.862683 | 0.01877106 | -0.02674123 | -69.90762 |
| 3 | 37 | -3.853353 | 0.05205005 | -0.004155686 | -13.50101 |
| 3 | 42 | 0.0710521 | -0.006185985 | -0.007904174 | -20.48662 |
| 3 | 61 | 0.3460124 | -0.004266416 | -0.009790178 | -24.7008 |
| 3 | 73 | -0.1378273 | 0.009482297 | -0.02345586 | -60.8507 |
| 3 | 89 | 0.3630914 | -0.006923019 | -0.0309675 | -83.03878 |
| 3 | 101 | -0.2092978 | -0.009919929 | -0.003365307 | -9.074703 |
| 3 | 137 | 0.3933986 | -0.01969554 | -0.03394063 | -84.74506 |
| 4 | 7 | -0.6904105 | -0.002787359 | -0.02715206 | -66.8882 |
| 4 | 13 | -0.5630915 | 0.02967164 | -0.02735421 | -71.35904 |
| 4 | 21 | -0.5220079 | 0.0006773171 | -0.01055375 | -29.22327 |
| 4 | 37 | 0.8088051 | -0.01758135 | -0.0220067 | -52.64042 |
| 4 | 42 | 0.455727 | -0.004761484 | -0.02745737 | -68.87429 |
| 4 | 61 | 1.233615 | -0.01631824 | -0.02035325 | -48.52367 |
| 4 | 73 | 0.8875442 | -0.005815202 | -0.03585642 | -91.78515 |
| 4 | 89 | -0.05645727 | -0.004060902 | -0.03094303 | -79.5482 |
| 4 | 101 | 0.3452908 | -0.0007441967 | -0.01301106 | -32.47528 |
| 4 | 137 | -0.4646725 | -0.006606264 | -0.02686091 | -68.82388 |

Per-pair ratios; retain signed denominators, no clipping, no optimization. Extreme ratios with small denominator do not imply leverage or a recommended allocation.

| fold | seed | D_sharpe | G_sharpe | ratio_sharpe | D_turnover | G_turnover | ratio_turnover | D_transaction_cost | G_transaction_cost | ratio_transaction_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 7 | 0.3505265 | 0.5697038 | 1.62528 | 0.0005154616 | 0.0002577309 | 0.5000001 | 4.716289 | 1.130463 | 0.2396933 |
| 0 | 13 | 0.7139991 | 0.369117 | 0.5169713 | 0.004739278 | 0.00272537 | 0.5750602 | 8.711288 | 7.118976 | 0.8172128 |
| 0 | 21 | -0.3754104 | -0.2220816 | 0.5915701 | -0.03258422 | -0.01573875 | 0.4830176 | -85.49853 | -40.34691 | 0.4719017 |
| 0 | 37 | 0.00667542 | -0.3180642 | -47.64707 | -0.009164223 | -0.004542585 | 0.4956869 | -21.75829 | -11.68577 | 0.5370718 |
| 0 | 42 | 0.5733496 | 0.5196461 | 0.9063339 | -0.03478366 | -0.01739183 | 0.5 | -74.91747 | -41.53475 | 0.5544068 |
| 0 | 61 | 0.2187411 | 0.08184816 | 0.3741783 | -0.02564423 | -0.01282211 | 0.4999999 | -63.84477 | -32.52989 | 0.5095154 |
| 0 | 73 | 0.1698792 | 0.2493587 | 1.467858 | -0.007404111 | -0.003385849 | 0.4572931 | -14.27748 | -7.706592 | 0.5397724 |
| 0 | 89 | 1.777509 | 0.9037818 | 0.5084543 | -0.02621471 | -0.01215874 | 0.4638136 | -35.91563 | -24.12621 | 0.6717467 |
| 0 | 101 | 0.4679576 | 0.2333433 | 0.498642 | -0.01204188 | -0.006020939 | 0.5 | -35.40023 | -16.32917 | 0.4612729 |
| 0 | 137 | 0.7520893 | 0.5976561 | 0.7946611 | -0.01766504 | -0.008017316 | 0.453852 | -37.87138 | -18.60427 | 0.4912488 |
| 1 | 7 | 0.6982491 | 0.3789178 | 0.5426686 | -0.07318084 | -0.03627296 | 0.495662 | -189.5307 | -89.59778 | 0.4727349 |
| 1 | 13 | -0.1083382 | -0.07565299 | 0.6983038 | -0.05315974 | -0.02657987 | 0.5 | -130.0704 | -63.12893 | 0.4853444 |
| 1 | 21 | -0.5683061 | -0.4256428 | 0.7489676 | -0.0387868 | -0.01915531 | 0.4938614 | -99.90367 | -48.63164 | 0.4867853 |
| 1 | 37 | 0.4257329 | 0.316066 | 0.7424045 | -0.05890814 | -0.025761 | 0.437308 | -141.6593 | -62.55077 | 0.4415579 |
| 1 | 42 | 0.01022558 | -0.006804826 | -0.665471 | -0.03564337 | -0.01694867 | 0.4755069 | -86.29662 | -41.84504 | 0.4848978 |
| 1 | 61 | -1.75754 | -1.114255 | 0.6339852 | -0.05690605 | -0.02573281 | 0.4521982 | -151.654 | -68.01896 | 0.4485141 |
| 1 | 73 | -0.5798787 | -0.4267727 | 0.7359689 | -0.01574257 | -0.008069695 | 0.5126035 | -41.5876 | -20.50936 | 0.4931603 |
| 1 | 89 | -1.757808 | -1.493408 | 0.8495853 | -0.04245281 | -0.01598324 | 0.3764942 | -118.1029 | -45.37174 | 0.3841713 |
| 1 | 101 | 0.6611059 | 0.6662447 | 1.007773 | -0.04915922 | -0.02457961 | 0.5 | -123.3319 | -61.05946 | 0.4950823 |
| 1 | 137 | 0.8434417 | 0.6787267 | 0.8047109 | -0.02190459 | -0.01126975 | 0.5144928 | -49.94189 | -26.74832 | 0.5355889 |
| 2 | 7 | 0.4383957 | 0.3991454 | 0.9104684 | -0.08185499 | -0.04029005 | 0.4922124 | -200.5749 | -99.66392 | 0.4968912 |
| 2 | 13 | 0.6160518 | 0.4221411 | 0.6852363 | 0.01519293 | 0.008233916 | 0.541957 | 44.97975 | 22.42859 | 0.4986374 |
| 2 | 21 | 0.07604756 | -0.07717905 | -1.014879 | -0.06633669 | -0.03197313 | 0.4819825 | -159.642 | -73.87863 | 0.4627768 |
| 2 | 37 | 0.5357013 | 0.3110356 | 0.5806137 | -0.008143794 | -0.004071898 | 0.5000001 | -14.2093 | -8.411031 | 0.5919385 |
| 2 | 42 | 0.2690546 | 0.155484 | 0.5778903 | -0.0127781 | -0.006150006 | 0.4812926 | -32.97602 | -15.55882 | 0.4718223 |
| 2 | 61 | 0.05948457 | 0.08341573 | 1.402309 | -0.0111372 | -0.00682225 | 0.6125644 | -20.79113 | -14.17547 | 0.6818039 |
| 2 | 73 | -0.291424 | -0.2797048 | 0.9597866 | -0.07746299 | -0.03873149 | 0.5 | -189.2646 | -93.9455 | 0.4963713 |
| 2 | 89 | -0.3661292 | -0.4106612 | 1.121629 | -0.03210527 | -0.01605263 | 0.5 | -89.01112 | -41.81366 | 0.4697578 |
| 2 | 101 | -0.6848919 | -0.6528945 | 0.9532811 | -0.009094939 | -0.004866193 | 0.5350441 | -31.58852 | -14.59564 | 0.4620551 |
| 2 | 137 | -1.254464 | -0.954029 | 0.7605076 | -0.02245109 | -0.01106618 | 0.4929017 | -71.23954 | -30.66067 | 0.4303883 |
| 3 | 7 | -0.04648921 | -0.09468861 | 2.036787 | -0.04822581 | -0.0238729 | 0.4950234 | -129.6599 | -60.80814 | 0.4689819 |
| 3 | 13 | 0.353062 | 0.152767 | 0.4326918 | -0.02870023 | -0.01435011 | 0.5 | -75.84119 | -37.85584 | 0.4991462 |
| 3 | 21 | -1.343315 | -0.862683 | 0.6422047 | -0.05348247 | -0.02674123 | 0.5 | -146.614 | -69.90762 | 0.476814 |
| 3 | 37 | -2.477771 | -3.853353 | 1.555169 | -0.008311372 | -0.004155686 | 0.5 | -35.1344 | -13.50101 | 0.3842675 |
| 3 | 42 | 0.02938035 | 0.0710521 | 2.418355 | -0.01644835 | -0.007904174 | 0.4805451 | -43.39443 | -20.48662 | 0.4721026 |
| 3 | 61 | 0.4096538 | 0.3460124 | 0.8446459 | -0.01894036 | -0.009790178 | 0.5168951 | -48.34198 | -24.7008 | 0.5109596 |
| 3 | 73 | -0.171677 | -0.1378273 | 0.8028294 | -0.04755172 | -0.02345586 | 0.4932705 | -125.7757 | -60.8507 | 0.4838032 |
| 3 | 89 | 0.8510919 | 0.3630914 | 0.4266183 | -0.062575 | -0.0309675 | 0.4948861 | -163.7694 | -83.03878 | 0.507047 |
| 3 | 101 | -0.1750596 | -0.2092978 | 1.19558 | -0.01060475 | -0.003365307 | 0.3173397 | -28.97091 | -9.074703 | 0.313235 |
| 3 | 137 | 0.7650695 | 0.3933986 | 0.5141998 | -0.06836126 | -0.03394063 | 0.4964892 | -174.2329 | -84.74506 | 0.4863895 |
| 4 | 7 | -0.749398 | -0.6904105 | 0.9212868 | -0.05438349 | -0.02715206 | 0.4992703 | -131.3636 | -66.8882 | 0.5091835 |
| 4 | 13 | -0.5657011 | -0.5630915 | 0.995387 | -0.05470843 | -0.02735421 | 0.5 | -146.2121 | -71.35904 | 0.4880517 |
| 4 | 21 | -0.8649442 | -0.5220079 | 0.6035163 | -0.02071068 | -0.01055375 | 0.5095802 | -59.04861 | -29.22327 | 0.494902 |
| 4 | 37 | 0.958981 | 0.8088051 | 0.8434005 | -0.05433261 | -0.0220067 | 0.4050367 | -131.3469 | -52.64042 | 0.4007741 |
| 4 | 42 | 0.6188572 | 0.455727 | 0.7364009 | -0.0536449 | -0.02745737 | 0.5118356 | -133.9302 | -68.87429 | 0.5142551 |
| 4 | 61 | 1.224806 | 1.233615 | 1.007192 | -0.04447546 | -0.02035325 | 0.4576287 | -102.6574 | -48.52367 | 0.4726759 |
| 4 | 73 | 0.8554213 | 0.8875442 | 1.037552 | -0.07185732 | -0.03585642 | 0.4989946 | -187.3345 | -91.78515 | 0.4899532 |
| 4 | 89 | -0.03868112 | -0.05645727 | 1.459556 | -0.06939564 | -0.03094303 | 0.445893 | -174.7589 | -79.5482 | 0.4551883 |
| 4 | 101 | 0.496805 | 0.3452908 | 0.6950228 | -0.02983165 | -0.01301106 | 0.4361496 | -73.45581 | -32.47528 | 0.4421064 |
| 4 | 137 | -0.7377745 | -0.4646725 | 0.62983 | -0.05435675 | -0.02686091 | 0.4941597 | -142.4013 | -68.82388 | 0.4833093 |

## Appendix C. Source report hash inventory

| file | sha256 |
| --- | --- |
| FIT_REUSE_RETRY_MATRIX.json | df20f802c47d23e692c5fa8d82abfb32703939115ad78421ccc2a8cb860cad37 |
| SOURCE_RECEIPTS.json | 21b10d69e06281fdf6c8aab067fc48e5c65cdb97e2f8a0d0023ae6d98a6a4e41 |
| SUMMARY.json | 285286afa14e4b2e57ddb2a11fe4c9ce99202daeaf4ed91c7daf54ba82702589 |
| action_transitions_equal_seed_fold_mean.csv | 3066c1b38edbd259d575c126424d3f23cdaa62465cce4c813f1cfe775c63492a |
| action_transitions_per_seed.csv | 843e68c87798cf72eb044788f637abcf7c894a21abdf3a9858ae364d77f2a266 |
| action_transitions_pooled_within_fold.csv | 92fbead01125d4464edd03f9e55472b2864a75e33e1ba0bf443ccd20591fac72 |
| aggregate.csv | 442bb3deb35616a5ed86d3d97c66761cc7a022702ca63bc497462bb20d866c12 |
| classical_comparisons.csv | 6cbb4771d828f39e6f0a10f9c681e2bd43e9e2a354ec8c9a6f4556951b5954d1 |
| decision_mechanisms.csv | 7daeffdad7330783ee499bb84827399ffaf233087046c3d64c55590321feadc2 |
| economic_equal_fold_mean.csv | 64497a17884efdb5746a9350c184c1e667dc3bda6926e9363f0a45a41ff8c5dc |
| economic_per_fold.csv | c15fca7372bc6f3e01115d9c0f4d6af3579fc4662d7a08f19cc911b7465e1056 |
| economic_per_seed.csv | de1bf45a5e3b8df87dc616ed5ee8d677a3f7ab9e1d594271e47ef81d13a38390 |
| hold_equal_fold_mean.csv | e41b893076370d274014caa32c310d7a0a7050cb6789ef884e61488dad72d8b6 |
| hold_per_fold.csv | 05e95035903d976895ec470e71941a59dace18b03c23befdaf4ad4dfa07585c7 |
| hold_per_seed.csv | b935f6ebb4a6ad30f65f1660cebc419542b8c92eb205e8845a91eaf6edc27d8b |
| paired_DQN_V3_HOLD_ONLY_vs_DQN_V1.csv | 9aaacffcd40cf495cf516198edd48268ec16d225818a6062ac032920a19a18a3 |
| paired_DQN_V3_vs_DQN_V1.csv | b5b59fc7e37ee93d5f732aec96ed04b23b7fad838da199f6a3adb135de8aa57f |
| paired_DQN_V3_vs_DQN_V2.csv | 87f73d7c9730787ab7b167cc1865a63460af71f427edbfb73a77cdcd621364ba |
| paired_G0_V3_vs_G0_V1.csv | 9b585b1d5027e74019d4ba2fe6d6ce4a997091b6e2bf2d8246a2f762efed4cf1 |
| paired_G0_V3_vs_G0_V2.csv | 9ec9d4907b84173f07d02e268b5a4ed58bd747106d044c7d5e9cb6d72411ccd7 |
| per_fold.csv | f17fb1200e1ec2358fd03127084aec66fff8ff50eba3558fa3f805c4a77b9471 |
| per_run.csv | 87ecbf38cab1d647e2e7a57eca6c1c8c4797168178f53df16f2b67cccf50168e |
| v2_action_gap_diagnostics.csv | b8eaa36b8a3f6d0b6762d46e54e5a56d4948d51553d7a83d5fbe1ec057926550 |
| v2_v3_mechanism_equal_fold_mean.csv | 655f74c923dcc6047f2cc3f22065343f7cf1684704fc5001cfff93dc01e35c91 |
| v2_v3_mechanism_per_seed.csv | fabfeb9d04830f852a345fde025d691f61b4ffabc55e2939e46b6d11838fa5c9 |
