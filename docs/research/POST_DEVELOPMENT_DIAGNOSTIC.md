# Phase 5A — Post-development diagnostic audit

VERDICT=DIAGNOSTIC_COMPLETE_NO_CANDIDATE. Diagnostic-only analysis of saved Phase-5 artifacts; no training, new search, changed method, final candidate lock or 2025 access. ORIGINAL_RESEARCH_HEAD_SHA=40da5866d145765e2d21c0c2dbfde036a1bc9fff remains immutable.

## Frozen evidence verification

All registry completion receipts and their referenced artifact hashes verify. There are 160 complete prefix expert fits, 350 complete gate fits, 425 test runs (85/fold), five frozen selections and ten seeds. Four earlier technically interrupted expert attempts remain FAILED and preserved; they are not counted as complete fits. No unfinished registry artifact remains. The deterministic canonical report is artifacts/upgrade_v1/metagate/report_v2_deterministic/. All 21 CSV hashes from the repeat-report test and canonical table hashes verify. Details: diagnostic_5a_20260912/EVIDENCE_VERIFICATION.json. Source results are never overwritten.

The local diagnostic helper initially used an incorrect scaler filename; reading gate_scaler.json corrected the helper only. No research code or output changed. All new CSVs and 50 per-fold/seed alpha histograms are local ignored diagnostic artifacts.

## EXPERT_COMPLEMENTARITY_DIAGNOSIS

Classification: WEAK_COMPLEMENTARITY for useful adaptive allocation, despite real mechanical diversification. Mean matched expert return correlation is 0.0932. AC has better paired-median Sharpe in 2020; DQN in 2021-2024. DQN-minus-AC median paired Sharpe is -1.0168,+0.5173,+0.1889,+0.4993,+0.1592 by year. The better identity changes once, and neither expert is consistently competitive with strong classical alternatives.

A lagged 20-session AC-minus-DQN return signal has next-session relative-return correlation +0.0307,-0.0538,-0.0385,-0.0217,-0.0603 across folds (mean across seeds). This is a descriptive check, not a fitted feature or statistical discovery. It supports weak/unstable predictability, not a claim that all possible expert context is useless. Daily AC wins occur about 48.94% of observations; ex-post winner variability alone is not exploitable causal information.

## Expert and classical baseline reality check

Classification: WEAK_VS_CLASSICAL. Mean net return is -1.78% for DQN and -1.10% for AC versus +10.75% BuyHold, +2.68% RiskParity and +1.08% MinVariance. G0/G5 also have negative mean returns (-1.34%/-1.56%). DQN mean daily turnover is 9.88%, AC 0.90%; mean cost is $245.68 vs $22.57 per $10000 initial run. Fixed blending reduces turnover relative to DQN but cannot manufacture profitable expert information. EqualWeight/VolTarget have identical saved outcomes under this configuration; do not count them as independent corroborations.

Overall equal-fold means (10 seeds/stochastic model; one deterministic run/classical model). Return, DD and turnover are fractions; cost is USD. DD is the mean of run maximum drawdowns, not one stitched equity curve:

| model | total_return | sharpe | sortino | max_drawdown | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- | --- |
| AC | -0.0110355 | -0.0593655 | -0.193245 | -0.0849386 | 0.00895423 | 22.5675 |
| BuyHold | 0.107522 | 1.12003 | 1.54501 | -0.115388 | 0.00278224 | 7.014 |
| DQN | -0.0177707 | -0.0250344 | 0.00992802 | -0.104668 | 0.0987727 | 245.676 |
| EqualWeight | -0.00221021 | -0.0543965 | -0.17549 | -0.0467893 | 0.00278224 | 6.9971 |
| G0 | -0.0133702 | -0.10794 | -0.150557 | -0.0739144 | 0.0522079 | 130.271 |
| G1 | -0.0216285 | -0.294439 | -0.420873 | -0.0796979 | 0.075644 | 188.141 |
| G2 | -0.0148667 | -0.131245 | -0.185481 | -0.0748683 | 0.056223 | 140.167 |
| G3 | -0.0185126 | -0.142855 | -0.194903 | -0.0794639 | 0.0516986 | 127.839 |
| G4 | -0.0167202 | -0.124 | -0.156916 | -0.0770587 | 0.0491742 | 122.071 |
| G5 | -0.0156298 | -0.0935964 | -0.134478 | -0.0769579 | 0.047921 | 118.743 |
| MinVariance | 0.0108034 | 1.9408 | 3.42584 | -0.0106685 | 0.00640554 | 16.1626 |
| RiskParity | 0.0267699 | 0.626258 | 1.2081 | -0.0249932 | 0.0190965 | 48.2232 |
| VolTarget | -0.00221021 | -0.0543965 | -0.17549 | -0.0467893 | 0.00278224 | 6.9971 |

All requested overall and per-fold metrics, including classical methods:

| model | fold | total_return | sharpe | sortino | max_drawdown | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AC | 0 | 0.00316984 | 0.415181 | 0.449616 | -0.156571 | 0.00439277 | 11.3719 |
| AC | 1 | -0.0162521 | -0.2693 | -0.50187 | -0.0502863 | 0.0147408 | 37.2913 |
| AC | 2 | -0.067633 | -1.01959 | -1.80047 | -0.103218 | 0.00466135 | 11.4735 |
| AC | 3 | 0.0145545 | 0.306389 | 0.507302 | -0.0814012 | 0.00484443 | 12.0243 |
| AC | 4 | 0.0109833 | 0.270492 | 0.37919 | -0.0332168 | 0.0161317 | 40.6766 |
| BuyHold | 0 | 0.129971 | 0.639565 | 0.721465 | -0.245363 | 0.0027668 | 7.01064 |
| BuyHold | 1 | 0.188672 | 1.97945 | 2.79855 | -0.0359067 | 0.00277778 | 7.02264 |
| BuyHold | 2 | -0.11977 | -0.67469 | -1.07857 | -0.1658 | 0.00278884 | 6.98016 |
| BuyHold | 3 | 0.164627 | 1.76615 | 2.84561 | -0.0705384 | 0.0028 | 7.04266 |
| BuyHold | 4 | 0.174108 | 1.88969 | 2.438 | -0.059332 | 0.00277778 | 7.01392 |
| DQN | 0 | -0.0624565 | -0.301141 | -0.340812 | -0.173707 | 0.0850318 | 205.317 |
| DQN | 1 | -0.00405569 | -0.0459327 | -0.0899555 | -0.0668266 | 0.0989191 | 248.491 |
| DQN | 2 | -0.102891 | -0.916842 | -1.29186 | -0.140073 | 0.112698 | 269.771 |
| DQN | 3 | 0.0611858 | 0.817052 | 1.30039 | -0.0743774 | 0.104654 | 270.614 |
| DQN | 4 | 0.0193645 | 0.321692 | 0.471879 | -0.0683574 | 0.0925613 | 234.187 |
| EqualWeight | 0 | 0.0371754 | 0.725451 | 0.972076 | -0.0391599 | 0.0027668 | 7.0022 |
| EqualWeight | 1 | -0.00876119 | -0.255828 | -0.463232 | -0.0347542 | 0.00277778 | 6.98831 |
| EqualWeight | 2 | -0.0673642 | -1.46411 | -2.64999 | -0.0889045 | 0.00278884 | 6.99507 |
| EqualWeight | 3 | 0.0229952 | 0.557682 | 1.00595 | -0.0455762 | 0.0028 | 7.00537 |
| EqualWeight | 4 | 0.00490376 | 0.164821 | 0.257741 | -0.0255515 | 0.00277778 | 6.99457 |
| G0 | 0 | -0.0274384 | -0.242266 | -0.340783 | -0.120229 | 0.0441629 | 110.761 |
| G0 | 1 | -0.00953429 | -0.181625 | -0.242787 | -0.043497 | 0.0538406 | 134.281 |
| G0 | 2 | -0.0839298 | -1.18021 | -1.88628 | -0.110277 | 0.0582898 | 140.123 |
| G0 | 3 | 0.0379375 | 0.668048 | 1.10416 | -0.0606479 | 0.0542323 | 137.946 |
| G0 | 4 | 0.0161138 | 0.396355 | 0.612902 | -0.0349207 | 0.050514 | 128.246 |
| G1 | 0 | -0.00011977 | 0.0562861 | 0.0517359 | -0.102831 | 0.0606002 | 154.659 |
| G1 | 1 | -0.0284535 | -0.556083 | -0.794468 | -0.0522388 | 0.0818198 | 202.635 |
| G1 | 2 | -0.107355 | -1.39744 | -2.07134 | -0.133153 | 0.0803125 | 190.444 |
| G1 | 3 | 0.03155 | 0.497877 | 0.777037 | -0.0656297 | 0.0763335 | 192.679 |
| G1 | 4 | -0.00376425 | -0.0728309 | -0.0673323 | -0.0446371 | 0.0791538 | 200.286 |
| G2 | 0 | -0.0309596 | -0.257218 | -0.345453 | -0.125251 | 0.0478128 | 119.809 |
| G2 | 1 | -0.0100443 | -0.196494 | -0.264572 | -0.0437076 | 0.0571049 | 142.343 |
| G2 | 2 | -0.0833569 | -1.19006 | -1.91432 | -0.10998 | 0.0635588 | 152.873 |
| G2 | 3 | 0.035801 | 0.631878 | 1.04225 | -0.0613144 | 0.0589565 | 149.543 |
| G2 | 4 | 0.0142263 | 0.355673 | 0.554682 | -0.034089 | 0.0536822 | 136.266 |
| G3 | 0 | -0.0367915 | -0.229365 | -0.279046 | -0.140668 | 0.0438639 | 107.938 |
| G3 | 1 | -0.00979266 | -0.153775 | -0.218493 | -0.0431592 | 0.0475575 | 118.031 |
| G3 | 2 | -0.0845213 | -1.09729 | -1.68865 | -0.114712 | 0.0730896 | 175.623 |
| G3 | 3 | 0.0252526 | 0.432349 | 0.731688 | -0.0660735 | 0.0525091 | 132.219 |
| G3 | 4 | 0.01329 | 0.333804 | 0.479987 | -0.0327065 | 0.0414727 | 105.383 |
| G4 | 0 | -0.0390469 | -0.264343 | -0.335839 | -0.135517 | 0.0482939 | 120.176 |
| G4 | 1 | -0.011426 | -0.197111 | -0.281991 | -0.0437478 | 0.0522276 | 129.618 |
| G4 | 2 | -0.0779692 | -1.05235 | -1.61197 | -0.107425 | 0.0628041 | 151.016 |
| G4 | 3 | 0.0385291 | 0.684374 | 1.12186 | -0.066494 | 0.0435469 | 110.979 |
| G4 | 4 | 0.00631186 | 0.209435 | 0.32336 | -0.0321095 | 0.0389983 | 98.5668 |
| G5 | 0 | -0.0350792 | -0.214775 | -0.299778 | -0.13793 | 0.0465512 | 115.054 |
| G5 | 1 | -0.00881886 | -0.137602 | -0.19625 | -0.0433779 | 0.0502688 | 124.989 |
| G5 | 2 | -0.0788462 | -1.03771 | -1.61727 | -0.105611 | 0.0667122 | 160.505 |
| G5 | 3 | 0.0331144 | 0.600436 | 0.98303 | -0.0652508 | 0.038151 | 96.93 |
| G5 | 4 | 0.011481 | 0.321668 | 0.457883 | -0.0326208 | 0.037922 | 96.2381 |
| MinVariance | 0 | 0.00683146 | 0.320253 | 0.325937 | -0.026798 | 0.0108425 | 27.5407 |
| MinVariance | 1 | -0.00663703 | -1.13538 | -1.75694 | -0.00827245 | 0.00565039 | 14.1882 |
| MinVariance | 2 | -0.00510216 | -0.465742 | -0.817563 | -0.0151363 | 0.00591057 | 14.7684 |
| MinVariance | 3 | 0.0316872 | 5.91322 | 10.7447 | -0.00112646 | 0.00456473 | 11.4757 |
| MinVariance | 4 | 0.0272373 | 5.07165 | 8.63303 | -0.00200907 | 0.00505946 | 12.8398 |
| RiskParity | 0 | 0.0683188 | 1.4513 | 2.09266 | -0.0356706 | 0.0181679 | 47.3069 |
| RiskParity | 1 | -0.0137015 | -0.761704 | -1.20627 | -0.0229231 | 0.014262 | 35.596 |
| RiskParity | 2 | -0.028291 | -1.27265 | -2.14114 | -0.0433631 | 0.0251856 | 61.8499 |
| RiskParity | 3 | 0.0797178 | 2.66669 | 6.06815 | -0.0103353 | 0.0168803 | 42.5758 |
| RiskParity | 4 | 0.0278056 | 1.04765 | 1.22709 | -0.0126737 | 0.0209867 | 53.7875 |
| VolTarget | 0 | 0.0371754 | 0.725451 | 0.972076 | -0.0391599 | 0.0027668 | 7.0022 |
| VolTarget | 1 | -0.00876119 | -0.255828 | -0.463232 | -0.0347542 | 0.00277778 | 6.98831 |
| VolTarget | 2 | -0.0673642 | -1.46411 | -2.64999 | -0.0889045 | 0.00278884 | 6.99507 |
| VolTarget | 3 | 0.0229952 | 0.557682 | 1.00595 | -0.0455762 | 0.0028 | 7.00537 |
| VolTarget | 4 | 0.00490376 | 0.164821 | 0.257741 | -0.0255515 | 0.00277778 | 6.99457 |

## G0 robustness and shrinkage diagnosis

G0 has genuine variance diversification but is not an absolutely strong strategy. Across paired runs its Sharpe is on average 0.5832 below the hindsight-best expert and 0.4517 above the hindsight-worst. Averaging protects against choosing the wrong expert; it does not consistently beat the best expert or classical allocations. Mean daily variance reduction of the half/half arithmetic-return proxy versus the half-weighted average individual variances is 1.98546e-5.

The table and complementarity.csv report each fold/seed's covariance, correlation, half-AC and half-DQN daily net-return contributions, diversification and best/worst gaps. Contributions are an algebraic proxy: 0.5*r_AC + 0.5*r_DQN plus the observed G0 residual. They are not uniquely identifiable causal attribution of G0 PnL. Separate smoothing, holdings and nonlinear transaction costs mean G0 is not exactly the arithmetic mean of standalone ledgers; mean residual is 1.53409e-6/day. Covariance is population daily net-return covariance. Estimation error cannot be directly observed because the true optimal weight is unknown. Fixed 50/50 behaves as a plausible shrinkage anchor, but the artifacts do not prove error reduction or optimality.

| fold | seed | ac_half_mean | dqn_half_mean | net_ledger_residual | covariance | correlation | variance_reduction_vs_half_weighted_individual | g0_sharpe_vs_best | g0_sharpe_vs_worst | ac_better_daily |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 58.1 | 1.7667e-05 | -0.000109144 | 4.85646e-07 | -9.12925e-06 | -0.022308 | 5.57064e-05 | -0.955082 | 0.35651 | 0.493281 |
| 1 | 58.1 | -3.33547e-05 | -5.651e-06 | 2.76611e-06 | 1.60249e-06 | 0.140603 | 6.28171e-06 | -0.563361 | 0.515344 | 0.494841 |
| 2 | 58.1 | -0.00013566 | -0.000205462 | 3.85531e-07 | 1.18609e-06 | 0.124308 | 2.07486e-05 | -0.618395 | 0.1944 | 0.488845 |
| 3 | 58.1 | 2.88356e-05 | 0.000121519 | 1.74881e-07 | 3.38582e-06 | 0.195228 | 9.34959e-06 | -0.353174 | 0.56583 | 0.4936 |
| 4 | 58.1 | 2.28867e-05 | 3.95568e-05 | 3.85829e-06 | 5.84468e-08 | 0.0279344 | 7.18661e-06 | -0.426083 | 0.62661 | 0.476587 |

## G5 vs G0 per fold and causal context

Exactly two favorable folds: 2021 and 2022. Unfavorable: 2020, 2023, 2024. The success criterion uses median paired seed deltas, NOT differences of separately computed medians. Max DD delta below uses signed negative drawdown: positive means improved drawdown. Return and turnover units are fractions.

| comparison | fold | seed | sharpe | sortino | total_return | max_drawdown | turnover | transaction_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G5_vs_G0 | 0 | 51.5 | -0.0461154 | -0.076429 | -0.009283 | -0.00927826 | 0.00910984 | 24.207 |
| G5_vs_G0 | 1 | 51.5 | 0.0836331 | 0.132728 | 0.0029468 | 0.00176963 | -0.00803337 | -19.8829 |
| G5_vs_G0 | 2 | 51.5 | 0.171051 | 0.316013 | 0.0122649 | 0.00914955 | 0.0143319 | 35.5591 |
| G5_vs_G0 | 3 | 51.5 | -0.0162936 | -0.0970731 | -0.0104685 | -0.00357794 | -0.0197888 | -50.5351 |
| G5_vs_G0 | 4 | 51.5 | -0.13913 | -0.193275 | -0.00678069 | 0.00152942 | -0.0147398 | -37.2021 |

REGIME_COHERENCE=NO_CLEAR_REGIME_PATTERN. Saved causal context summaries (market variables are seed-independent; expert-context fields from seed42 are excluded below):

| fold | SPY_Volatility_20 | SPY_Momentum_20 | CBOE_VIX | DGS10_minus_DGS2 | credit_return20 | corr_SPY_TLT | downside_corr_SPY_TLT | beta_TLT_SPY | vol_ratio_TLT_SPY |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0164075 | 0.0173931 | 29.1844 | 0.498458 | 0.000327293 | -0.417768 | -0.296386 | -0.323771 | 0.784221 |
| 1 | 0.00779394 | 0.0202955 | 19.6997 | 1.18004 | 2.42728e-05 | -0.102765 | 0.0445827 | -0.133635 | 1.07201 |
| 2 | 0.0149322 | -0.0111335 | 25.5898 | -0.0286056 | -0.000572196 | -0.0176044 | -0.0251541 | -0.0241473 | 0.853652 |
| 3 | 0.00828102 | 0.0161826 | 16.9428 | -0.62392 | 0.000280539 | 0.137392 | 0.00181765 | 0.206241 | 1.33755 |
| 4 | 0.00749513 | 0.0215808 | 15.5686 | -0.168016 | 0.00030452 | 0.0942299 | -0.0957906 | 0.15509 | 1.25352 |

2021 has positive trend/low volatility; 2022 negative trend/high volatility. Both win, so a simple common trend/stress mechanism is unsupported. 2023-2024 have positive trend, low VIX, positive mean SPY-TLT correlation and high AC preference, while DQN is stronger. That is a plausible failure association, not a validated regime rule. Five folds cannot identify a reliable regime classifier; no new trading feature or retrospective selection was created.

## Alpha saturation

G5: lower bound14.83%, upper34.81%, interior50.35%, mean alpha0.5550. Boundary hit49.65% equals clipping/outward pressure49.65%, whereas |raw logit|>3 occurs only0.30%. Primary mechanical cause is repeated stateful increments followed by clipping, maintained by persistent preference, not generally extreme logits. G2 is stateless and never reaches a boundary in these saved outputs. Mean longest G5 upper streak61.34 sessions; maximum223. Lower maximum116. These counts use tolerance1e-8, matching report boundary tolerance. Switching frequency means |delta_alpha|>1e-10; preference crossings require strict change across0.5. Both differ from transaction turnover.

| model | fold | seed | mean | std | low | high | interior | mean_abs_delta | longest_lower | longest_upper | switch_frequency | preference_crossing | extreme_logit | clipped | outward_pressure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G2 | 2 | 58.1 | 0.516198 | 0.0571947 | 0 | 0 | 1 | 0.0108699 | 0 | 0 | 0.920507 | 0.0489412 | 0.0109858 | 0 | 0 |
| G3 | 2 | 58.1 | 0.520047 | 0.095401 | 0.161412 | 0.202451 | 0.636138 | 0.00308366 | 23.78 | 37.38 | 0.568728 | 0.00591626 | 0.00380952 | 0.363862 | 0.363862 |
| G4 | 2 | 58.1 | 0.547856 | 0.102315 | 0.128028 | 0.266728 | 0.605243 | 0.00326772 | 16.72 | 45.12 | 0.538954 | 0.0047 | 0.00325397 | 0.394757 | 0.394757 |
| G5 | 2 | 58.1 | 0.555004 | 0.0983399 | 0.148327 | 0.348131 | 0.503542 | 0.0029249 | 19.34 | 61.34 | 0.437723 | 0.00518859 | 0.00301587 | 0.496458 | 0.496458 |

G5 per-fold averages; all 50 seed rows retained in alpha.csv:

| fold | seed | mean | std | low | high | interior | mean_abs_delta | longest_lower | longest_upper | switch_frequency | preference_crossing | extreme_logit | clipped | outward_pressure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 58.1 | 0.486938 | 0.102411 | 0.300791 | 0.264032 | 0.435178 | 0.0034273 | 43.2 | 46 | 0.370356 | 0.00634921 | 0 | 0.564822 | 0.564822 |
| 1 | 58.1 | 0.546368 | 0.0891368 | 0.113492 | 0.233333 | 0.653175 | 0.00211763 | 16.1 | 38.5 | 0.585317 | 0.00398406 | 0.0150794 | 0.346825 | 0.346825 |
| 2 | 58.1 | 0.443022 | 0.12235 | 0.261355 | 0.147012 | 0.591633 | 0.00476432 | 30.3 | 29.3 | 0.528287 | 0.0092 | 0 | 0.408367 | 0.408367 |
| 3 | 58.1 | 0.65197 | 0.0992806 | 0.066 | 0.6308 | 0.3032 | 0.00274868 | 7.1 | 119.8 | 0.2364 | 0.00441767 | 0 | 0.6968 | 0.6968 |
| 4 | 58.1 | 0.646721 | 0.0785206 | 0 | 0.465476 | 0.534524 | 0.00156655 | 0 | 73.1 | 0.468254 | 0.00199203 | 0 | 0.465476 | 0.465476 |

2023/2024 mean alpha0.6520/0.6467 favors AC despite DQN superiority. Feature scaling excursions exist (rates17.18%, VIX10.84%, AC drawdown10.34% beyond absolute3 OOF standard units on average), but their association with boundaries is not uniformly positive. Extreme standardized features are not evidence of a broken scaler; no scale was refit. No single-feature or scaling-causality explanation is established.

## Boundary decision economic value

BOUNDARY_DECISIONS_MIXED, with adverse pooled evidence versus G0. Alpha at row i is paired with realized outcomes at row i+1; terminal decisions without a subsequent logged outcome are excluded. Rows use arriving targets and delayed exposure; asset smoothing means alpha is not an exact executed mixture. Next-row net return includes that row's new trade cost, so it is an association with subsequent economics, not isolated causal value of the original decision. No missing counterfactual is manufactured.

Net/turnover and G5-G0 differences below are observation-weighted conditional means across saved fold/seed rows (not independent observations). Sharpe contribution is sqrt(252)*sum(category next returns)/(full-run N*full-run return SD), averaged across runs; categories approximately sum to full-run Sharpe numerator except excluded first return. It is not a standalone disjoint-period strategy Sharpe. Drawdown contribution is the category sum of changes in the actual full-path running drawdown, averaged across runs; it does not decompose maximum drawdown causally.

| state | observations | net_mean | next_g5_g0 | turnover | annualized_sharpe_numerator_contribution | dd_change_contribution |
| --- | --- | --- | --- | --- | --- | --- |
| HIGH_BOUND | 4353 | -4.056e-05 | -8.31892e-06 | 0.0283442 | 0.0360505 | -0.0173065 |
| INTERIOR | 6318 | -3.32425e-05 | 6.37662e-06 | 0.0527069 | -0.0782908 | -0.0281814 |
| LOW_BOUND | 1859 | -0.000180677 | -5.40728e-05 | 0.0748229 | -0.0486255 | -0.00851355 |

Pooled next-return G5-G0 differences are -0.541 basis points/day at lower bound, -0.083 at upper, +0.064 interior. However upper-bound median paired conditional differences are positive in 2020-2022 and negative in 2023-2024; lower-bound signs also vary. Boundary economics depend on fold and occupancy. It is not defensible to claim every boundary action is harmful or useful. No retroactive retuning follows.

## G2 to G5 mechanism audit

G2: noisy expert context is consistent with 4/5 negative fold-median G2-G0 deltas and weak lagged relative-return correlations. G2 changes alpha on92.05% of rows with mean |delta|0.01087; mean turnover5.62% exceeds G0 5.22%. Aggregate Sharpe delta -0.02331, CI[-0.08552,0.01787].

G3: stateful switching control reduces mean |delta| to0.00308, preference crossings from4.89% to0.59%, turnover to5.17%, but introduces36.39% boundary occupancy. G3-G2 Sharpe -0.01161, CI[-0.09932,0.10443]. Three positive fold medians coexist with two late-fold losses. State persistence/lag is plausible; the switching penalty itself cannot be called over-restrictive because step size, recurrence and penalty change together. No isolated penalty-only counterfactual exists.

G4: market/risk context provides the most coherent incremental pattern: all five fold-median G4-G3 Sharpe deltas positive; aggregate +0.01885, CI[-0.09787,0.11571]. Turnover falls to4.92%, but uncertainty includes zero. This is supportive mechanism evidence, not confirmation.

G5: relation context gives aggregate +0.03040 vs G4, CI[-0.03081,0.11085], but only two positive fold medians. It further reduces turnover to4.79% and increases upper-bound persistence; weak aggregate uplift is the supported conclusion. Feature-added comparisons refit gates; they do not isolate a causal coefficient effect.

| comparison | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| G2_vs_G0 | -0.00562127 | 0.00442135 | -0.00178864 | -0.0256965 | -0.0350219 |
| G3_vs_G2 | 0.0346384 | 0.0338143 | 0.133081 | -0.204601 | -0.0199169 |
| G4_vs_G3 | 0.00391771 | 0.0163868 | 0.0302978 | 0.180555 | 0.0143989 |
| G5_vs_G0 | -0.0461154 | 0.0836331 | 0.171051 | -0.0162936 | -0.13913 |
| G5_vs_G4 | 0.0544128 | -0.00598404 | -0.054376 | -0.0488321 | 0.0201714 |

## Feature influence and stability

M0 coefficients are on OOF-standardized features; fold0 uses M1 and only existing absolute local-logit sensitivities are available. M1 signs and signed cross-fold consistency are NOT identifiable from those saved diagnostics. No gradients or model forward passes were newly computed. Do not combine M0 coefficient signs with nonnegative M1 sensitivities.

Descriptive labels below are post-development: STABLE_SIGNAL means coefficient sign agreement>=80% of M0 runs and>=75% of fold-mean signs, not proven predictive alpha. UNSTABLE means sign agreement<60%; others CONTEXT_DEPENDENT. M1 is labeled CONTEXT_DEPENDENT because only one fold and unsigned local sensitivities are available. No feature is labeled LIKELY_REDUNDANT without a redundancy experiment; near-constant SPY-SH correlation alone is insufficient. INTERCEPT is retained separately from features. All models' individual standardized coefficients/sensitivities are in influence.csv; aggregate classifications in feature_stability.csv.

| model | kind | feature | mean | mean_abs | std | positive_fraction | fold_sign_agreement | classification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G4 | M0_coefficient | AC_drawdown20 | -0.0653655 | 0.0797895 | 0.0654976 | 0.125 | 1 | STABLE_SIGNAL |
| G4 | M0_coefficient | AC_return20 | -0.00408041 | 0.0766463 | 0.0924496 | 0.475 | 0.5 | UNSTABLE |
| G4 | M0_coefficient | AC_sharpe20 | 0.045003 | 0.0819838 | 0.0806498 | 0.775 | 0.75 | CONTEXT_DEPENDENT |
| G4 | M0_coefficient | AC_turnover20 | -0.0187738 | 0.0819772 | 0.0949497 | 0.45 | 1 | UNSTABLE |
| G4 | M0_coefficient | CBOE_VIX | -0.0684477 | 0.0784582 | 0.0539342 | 0.15 | 1 | STABLE_SIGNAL |
| G4 | M0_coefficient | DGS10_minus_DGS2 | -0.0460558 | 0.0833909 | 0.0881819 | 0.325 | 1 | CONTEXT_DEPENDENT |
| G4 | M0_coefficient | DQN_drawdown20 | -0.0597636 | 0.0681962 | 0.0518602 | 0.075 | 1 | STABLE_SIGNAL |
| G4 | M0_coefficient | DQN_return20 | 0.0647762 | 0.0707106 | 0.0595236 | 0.775 | 1 | CONTEXT_DEPENDENT |
| G4 | M0_coefficient | DQN_sharpe20 | 0.0524452 | 0.0814272 | 0.0785202 | 0.75 | 1 | CONTEXT_DEPENDENT |
| G4 | M0_coefficient | DQN_turnover20 | -0.040418 | 0.0781522 | 0.083146 | 0.4 | 1 | CONTEXT_DEPENDENT |
| G4 | M0_coefficient | INTERCEPT | 0.0789134 | 0.093324 | 0.0670923 | 0.85 | 1 | STABLE_SIGNAL |
| G4 | M0_coefficient | SPY_Momentum_20 | -0.0118316 | 0.0659624 | 0.080403 | 0.425 | 0.75 | UNSTABLE |
| G4 | M0_coefficient | SPY_Volatility_20 | -0.0625775 | 0.0738122 | 0.0534697 | 0.125 | 1 | STABLE_SIGNAL |
| G4 | M0_coefficient | USD_change20 | -0.0154102 | 0.0648541 | 0.0791949 | 0.55 | 0.5 | UNSTABLE |
| G4 | M0_coefficient | VIX_change20 | 0.036025 | 0.069926 | 0.0824579 | 0.675 | 1 | CONTEXT_DEPENDENT |
| G4 | M0_coefficient | credit_return20 | -0.019426 | 0.0551643 | 0.0676469 | 0.425 | 0.75 | UNSTABLE |
| G4 | M1_abs_logit_sensitivity | AC_drawdown20 | 0.0414583 | 0.0414583 | 0.0297977 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | AC_return20 | 0.0401658 | 0.0401658 | 0.0283145 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | AC_sharpe20 | 0.0214783 | 0.0214783 | 0.012624 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | AC_turnover20 | 0.0354097 | 0.0354097 | 0.0310971 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | CBOE_VIX | 0.0406331 | 0.0406331 | 0.0264919 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | DGS10_minus_DGS2 | 0.0482726 | 0.0482726 | 0.0471748 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | DQN_drawdown20 | 0.0382233 | 0.0382233 | 0.0222873 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | DQN_return20 | 0.0324279 | 0.0324279 | 0.0304506 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | DQN_sharpe20 | 0.0363986 | 0.0363986 | 0.0250944 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | DQN_turnover20 | 0.063604 | 0.063604 | 0.049882 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | SPY_Momentum_20 | 0.0286892 | 0.0286892 | 0.0273155 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | SPY_Volatility_20 | 0.0317105 | 0.0317105 | 0.0241112 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | USD_change20 | 0.0456257 | 0.0456257 | 0.0202671 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | VIX_change20 | 0.0329727 | 0.0329727 | 0.0173684 | nan | nan | CONTEXT_DEPENDENT |
| G4 | M1_abs_logit_sensitivity | credit_return20 | 0.0251794 | 0.0251794 | 0.0218624 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | AC_drawdown20 | -0.042523 | 0.0704974 | 0.0693976 | 0.225 | 1 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | AC_return20 | -0.00405074 | 0.081591 | 0.0963411 | 0.55 | 0.5 | UNSTABLE |
| G5 | M0_coefficient | AC_sharpe20 | 0.0375867 | 0.0719121 | 0.0744907 | 0.75 | 0.75 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | AC_turnover20 | -0.013573 | 0.0761739 | 0.0900351 | 0.5 | 0.75 | UNSTABLE |
| G5 | M0_coefficient | CBOE_VIX | -0.0544414 | 0.0687437 | 0.0543634 | 0.125 | 1 | STABLE_SIGNAL |
| G5 | M0_coefficient | DGS10_minus_DGS2 | -0.0613954 | 0.0801131 | 0.0716133 | 0.2 | 1 | STABLE_SIGNAL |
| G5 | M0_coefficient | DQN_drawdown20 | -0.0484353 | 0.0581975 | 0.0496566 | 0.075 | 1 | STABLE_SIGNAL |
| G5 | M0_coefficient | DQN_return20 | 0.0680632 | 0.0705113 | 0.0566142 | 0.825 | 1 | STABLE_SIGNAL |
| G5 | M0_coefficient | DQN_sharpe20 | 0.0744571 | 0.0861347 | 0.0615559 | 0.85 | 1 | STABLE_SIGNAL |
| G5 | M0_coefficient | DQN_turnover20 | -0.0414123 | 0.0684633 | 0.0720638 | 0.375 | 1 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | INTERCEPT | 0.0817998 | 0.0915934 | 0.0595576 | 0.875 | 1 | STABLE_SIGNAL |
| G5 | M0_coefficient | SPY_Momentum_20 | -0.0111519 | 0.0633072 | 0.0760077 | 0.35 | 0.75 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | SPY_Volatility_20 | -0.048276 | 0.0651285 | 0.0542705 | 0.15 | 1 | STABLE_SIGNAL |
| G5 | M0_coefficient | USD_change20 | -0.0261439 | 0.0615185 | 0.0718858 | 0.375 | 0.5 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | VIX_change20 | 0.0272975 | 0.0645691 | 0.0755895 | 0.65 | 1 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | beta_TLT_SPY | -0.0425632 | 0.0606612 | 0.060598 | 0.25 | 1 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | corr_SPY_SH | 0.0125982 | 0.0548734 | 0.0651782 | 0.625 | 0.75 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | corr_SPY_TLT | 0.0145752 | 0.0410269 | 0.0480447 | 0.65 | 1 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | corr_SPY_TLT_change | -0.0482544 | 0.090484 | 0.10074 | 0.225 | 1 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | credit_return20 | 0.00319243 | 0.0453655 | 0.0616336 | 0.6 | 0.5 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | downside_corr_SPY_TLT | 0.0266044 | 0.058912 | 0.068824 | 0.7 | 1 | CONTEXT_DEPENDENT |
| G5 | M0_coefficient | hedge_effectiveness_TLT | -0.052196 | 0.0564323 | 0.0393312 | 0.05 | 1 | STABLE_SIGNAL |
| G5 | M0_coefficient | vol_ratio_TLT_SPY | 0.0629758 | 0.0758874 | 0.062357 | 0.85 | 1 | STABLE_SIGNAL |
| G5 | M1_abs_logit_sensitivity | AC_drawdown20 | 0.0295499 | 0.0295499 | 0.0240772 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | AC_return20 | 0.0338008 | 0.0338008 | 0.0224738 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | AC_sharpe20 | 0.0310147 | 0.0310147 | 0.0180693 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | AC_turnover20 | 0.0447583 | 0.0447583 | 0.0243683 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | CBOE_VIX | 0.0392276 | 0.0392276 | 0.0258127 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | DGS10_minus_DGS2 | 0.0561572 | 0.0561572 | 0.0512624 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | DQN_drawdown20 | 0.0322894 | 0.0322894 | 0.0317336 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | DQN_return20 | 0.0287979 | 0.0287979 | 0.0181816 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | DQN_sharpe20 | 0.0291884 | 0.0291884 | 0.0179836 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | DQN_turnover20 | 0.0482651 | 0.0482651 | 0.0368298 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | SPY_Momentum_20 | 0.0299685 | 0.0299685 | 0.0178079 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | SPY_Volatility_20 | 0.0201454 | 0.0201454 | 0.0133227 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | USD_change20 | 0.0385588 | 0.0385588 | 0.0342618 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | VIX_change20 | 0.0308924 | 0.0308924 | 0.0309972 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | beta_TLT_SPY | 0.0207907 | 0.0207907 | 0.0130441 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | corr_SPY_SH | 0.0257406 | 0.0257406 | 0.0212065 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | corr_SPY_TLT | 0.0281879 | 0.0281879 | 0.029394 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | corr_SPY_TLT_change | 0.0434118 | 0.0434118 | 0.0369434 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | credit_return20 | 0.0158127 | 0.0158127 | 0.00873015 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | downside_corr_SPY_TLT | 0.023236 | 0.023236 | 0.0129463 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | hedge_effectiveness_TLT | 0.0211461 | 0.0211461 | 0.0218237 | nan | nan | CONTEXT_DEPENDENT |
| G5 | M1_abs_logit_sensitivity | vol_ratio_TLT_SPY | 0.0289425 | 0.0289425 | 0.021537 | nan | nan | CONTEXT_DEPENDENT |

For G5 M0, larger influences include SPY-TLT correlation change (mean abs0.0905, negative77.5%), DQN Sharpe (0.0861, positive85%), rates slope (0.0801, negative80%) and volatility ratio (0.0759, positive85%). AC return and AC turnover signs are unstable. Hedge effectiveness is negative95%, DQN drawdown negative92.5%, VIX negative87.5%. Stable sign does not establish economic usefulness: positive DQN-performance coefficient increases AC alpha, which can reflect the portfolio objective/correlated regressors rather than expert-selection intuition.

Fold0 M1 largest saved sensitivities: rates0.0562, DQN turnover0.0483, AC turnover0.0448, correlation change0.0434, VIX0.0392. Magnitudes are local-logit derivatives, not comparable causal contributions or validated ranking across architectures.

## Relation context specifically

Mean per-run associations below use saved standardized contexts. Correlations can cancel across folds and are serially dependent; no significance test or causal claim. corr_next_g5_g4 aligns context i with realized net difference i+1, with the same cost-attribution caveat as boundary analysis.

| feature | fold | seed | scaled_abs_gt3 | corr_alpha | corr_delta | corr_turnover | corr_bound | corr_next_g5_g4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beta_TLT_SPY | 2 | 58.1 | 0.0902032 | -0.18203 | 0.0410662 | 0.0195599 | -0.10025 | 0.00943536 |
| corr_SPY_SH | 2 | 58.1 | 0.000793651 | 0.221275 | -0.0529894 | -0.0762336 | 0.0172212 | 0.0052057 |
| corr_SPY_TLT | 2 | 58.1 | 0.0805645 | -0.178068 | 0.0767093 | 0.0623204 | -0.0258558 | 0.00833533 |
| corr_SPY_TLT_change | 2 | 58.1 | 0 | -0.0348758 | -0.122552 | 0.0242662 | 0.11689 | 0.00706205 |
| downside_corr_SPY_TLT | 2 | 58.1 | 0 | -0.176733 | 0.0875077 | 0.0666757 | -0.0388469 | 0.00495739 |
| hedge_effectiveness_TLT | 2 | 58.1 | 0 | 0.0736162 | -0.08471 | -0.00182676 | 0.0991817 | -0.00115227 |
| vol_ratio_TLT_SPY | 2 | 58.1 | 0 | 0.087219 | 0.00481812 | -0.0178213 | -0.0370666 | 0.00350563 |

Correlation change and hedge-effectiveness magnitude have mean boundary correlations+0.117/+0.099. Relation features' correlations with next G5-G4 benefit are near zero (approximately -0.001 to+0.009 on average). Their association with alpha/turnover is stronger than with incremental realized benefit. There is usage and a plausible context-to-persistence mechanism, but no coherent robust incremental advantage is demonstrated.

## G5 versus historical adaptive G1

G1 mean alpha0.4922, within-run SD0.2167, mean |delta|0.05233 and boundary hits76.27%; turnover7.56%, cost$188.14. G5 SD0.09834, |delta|0.002925, turnover4.79%, cost$118.74. Reduced churn and the portfolio-trained gate are the most plausible removal of G1's reactive score-weighting failure. G2-G5 share expert streams, so this cannot be attributed to stronger experts. Paired Sharpe G5-G1 +0.20084, CI[0.03501,0.41391], four favorable folds. Strong development-relative evidence against a weak adaptive comparator does not prove superiority over fixed G0. No isolated attribution assigns the gain solely to market or relation inputs.

## Primary bottleneck and contribution

PRIMARY_BOTTLENECK=MULTIPLE_INTERACTING_LIMITATIONS: weak net expert performance versus classical allocations, DQN cost/turnover, weak predictable expert spread, and stateful preference persistence. A gate-only fix cannot guarantee classical competitiveness. Objective misalignment remains a hypothesis: the trained net-log/downside/cost objective differs from Sharpe selection, but these artifacts do not isolate that cause. Sample limitation (five market folds) remains substantial.

CURRENT_CONTRIBUTION_ASSESSMENT=INTERESTING_NEGATIVE_RESULT. The current G5 is not robustly superior to fixed50/50. The useful evidence is the failure decomposition, stable accounting/provenance, improvement over reactive historical adaptive weighting and limits of added relation context. This does not support a positive SOTA method claim.

## Generation 2 recommendation — not implemented

ONE PRIMARY: expert-quality-first, train-time target-change regularization for the DQN expert, evaluated with the fixed G0 blend and unchanged classical comparators. This tests the observed high-turnover expert limitation directly. It is distinct from adding transaction costs or execution smoothing, which already exist: any proposed new generation must isolate a training-objective delta for target persistence, preregister it, and demonstrate a net quality improvement rather than merely lower activity. No coefficient, model or training is selected here.

ONE FALLBACK: a mean-reverting residual MetaGate anchored at0.5, replacing the persistent integrator with bounded deviations that decay toward the anchor. This directly tests long boundary streaks and shrinkage; merely writing alpha=0.5+delta is not a new method without a real recurrence/regularization change. This fallback is conditional on adequate expert quality; fixed50/50 is not a strong classical benchmark by itself. Neither direction is authorized for implementation by this diagnosis.

RESEARCH_VALIDITY_NOTE: Phase-5 outer tests2020-2024 have now been inspected and used to propose changes. Generation2 must be labeled POST-PHASE5 METHOD DEVELOPMENT; results on those dates are not independent confirmation or untouched evidence. 2025 remains the only untouched final lockbox. No access is authorized now; a future generation needs explicit scope, preregistration and a reviewable validation protocol.

## Artifacts and next gate

Diagnostic CSVs include all per-fold/seed complementarity, alpha streaks, boundary economics, features, relation associations and paired deltas. Fifty alpha histograms are at artifacts/upgrade_v1/metagate/diagnostic_5a_20260912/alpha_fold{k}_seed{s}.png. This document and the CSV definitions above should be read together; no causal attribution, new strategy backtest or final lock is implied.

FINAL_CANDIDATE_STATUS=NO_CANDIDATE. FINAL_LOCKBOX_2025=CLOSED. strategy_metric_access_count=0. NEXT_GO_NO_GO=NO_GO_FOR_LOCKBOX; only a separately authorized Generation2 design/preregistration review is recommended. No push.
