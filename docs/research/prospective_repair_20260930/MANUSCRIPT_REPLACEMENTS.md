# Specific manuscript replacements

Locations refer to body indices in
`docs/research/manuscript_audit_20260929/MANUSCRIPT_EXTRACT.txt`, not Word page numbers.
The original DOCX is preserved. Insert completed numeric values only from the new
CORE48 summary; do not move them into historical Table2.

| Location | Required change |
|---|---|
| Abstract, body5 | Remove the claim that the historical360 sessions form untouched out-of-sample confirmation. Identify the results as descriptive historical evidence, with unrecovered checkpoint and options availability provenance. If discussing the new experiment, name CORE48 and its exclusions explicitly. |
| Methodology, body37 | Replace AC softmax/convex template mixture language with categorical template-index sampling and deterministic argmax evaluation. Eight templates are ordered SPY/SH/TLT. Keep source-inferred historical X54/62 separate from new X48,state(30,52). |
| Feature construction, body41 | Acknowledge historical train-plus-validation scaler fit. Describe train-only scaling only for the repaired experiment. Remove claims of verified daily options availability; quote time is not delivery time. |
| Accounting, body43–47 | Distinguish historical gross-minus-cost score conventions from multiplicative wealth; new metrics use canonical net equity returns. Define turnover as mean L1 target-weight change, MDD with initial capital, and Sortino denominator as std of negative daily returns. |
| Experts, body49 | Separate online-TD AC from categorical PPO in the old options branch. CORE48 uses20 full episodes per expert, no teacher, and validation-Sharpe checkpoint selection; it does not reproduce historical100/120-episode training. Original SAC evidence is report-only. |
| Meta, body53–56 | Give outer beta20-prior-observation window,T1,clip[0,.15],warmup beta.15, and final asset delta.05. State MDD helper convention; separate internal stress hedge coefficients. No CORE48 options beta performance is reported. |
| Setup, body63–69 | State new splits, actual source snapshots/retrieval-vintage and modeled23:00 availability/23:30 decision/next-close execution. Report actual CPU/software/seeds and completed runtime separately from original UNKNOWN hardware/splits. |
| Table2, body70–71 | Keep historical values as single-run descriptive results with provenance limitations. Do not fill SAC/options or the30 blocked historical rows with new CORE48 numbers. New aggregate table must have a separate title, label and feature/protocol description. |
| Results, body81 | Do not attribute a statistically established options benefit to the tiny historical Meta-versus-fixed difference. New paired contrast is HistoricalAdaptiveCore minus Fixed50_50, not Meta+Options. |
| Conclusion, body111,113–117 | Replace unqualified robustness/superiority/no-lookahead claims with the limits of this evidence: one previously inspected market period, five training seeds, fixed training budget, missing options release provenance, and no untouched confirmation. |

Suggested replacement prose:

**Abstract evidence qualification.** “The historical evaluation covers360 aligned
sessions from28 July2021 to29 December2022, a period used during method development.
These single-run results are descriptive: original training lineage is incomplete
and historical options availability has not been verified. A separate repaired
CORE48 experiment evaluates newly trained policies using an explicitly specified
timing protocol; it excludes options and does not retrospectively validate Table2.”

**Action definition.** “Both experts select one of eight discrete portfolio templates.
The actor-critic samples a categorical action during training and uses the highest-logit
template at evaluation. Logits parameterize action probabilities, not a continuous
convex combination of template weights. Portfolio smoothing is applied subsequently.”

**Repaired setup.** “CORE48 uses48 trailing technical features from authentic saved
SPY,SH and TLT responses, plus four account fields and a30-session history.
StandardScaler is fitted only on1198 training observations ending31 December2019.
Validation covers2 January2020–27 July2021; the360-session evaluation through
29 December2022 is exploratory. Five independent training seeds(11,22,33,44,55)
each train DQN,online-TD AC and discrete SAC for20 full episodes. Checkpoints are
selected by validation Sharpe, and the complete selection manifest is locked before
evaluation. Fixed/adaptive core ensembles use each seed's own DQN/AC checkpoints.”

**Timing limitation.** “Daily bar availability at23:00 New York time is a declared
simulation assumption, not recovered vendor delivery evidence. A23:30 decision
uses the completed session's trailing state and is executed at the following observed
session's closing-price event. The previous holdings earn the incoming price interval;
the new target earns subsequent intervals. Source snapshots contain retrieval-vintage
adjustments, and precise historical intraday fills and revisions remain unverified.”

**New table caption.** “CORE48 prospective implementation, exploratory retrospective
evaluation on360 shared sessions: mean±sample standard deviation(ddof=1) over five
training seeds, initial capital$10000, proportional turnover cost0.10%, common risky
cap0.70 and per-asset delta0.08. Options/VIX/macro/credit features are excluded. This
table is distinct from the historical six-model Table2.”

**Uncertainty.** “Paired differences compare HistoricalAdaptiveCore with fixed50/50
on matching seed/date observations. The moving-block bootstrap uses20-session blocks,
2000 replicates and random seed11, sharing each date resample across policies and
training seeds. Intervals are conditional on one market history and fitted policies;
they do not correct prior development-period selection or treat seeds as independent
market histories. No options-superiority or untouched out-of-sample claim is made.”

**Conclusion qualification.** “The repair provides traceable data, train-only
normalization, saved seed-specific checkpoints and consistent accounting under stated
timing assumptions. It does not recover missing historical provenance. Options-inclusive
causal retraining and a genuinely untouched confirmation remain outstanding.”


Completed CORE48 table for a separate new results section:

| Model | Final wealth USD | Sharpe | Sortino | MDD fraction | Mean L1 risky-weight turnover |
|---|---:|---:|---:|---:|---:|
| DQN | 8925.50 ± 523.40 | -0.91068 ± 0.45844 | -1.32154 ± 0.67384 | -0.16109 ± 0.03225 | 0.12260 ± 0.02091 |
| AC_TD | 9214.89 ± 365.05 | -1.03637 ± 0.21967 | -1.28649 ± 0.60375 | -0.10949 ± 0.05833 | 0.01519 ± 0.02508 |
| SAC | 9434.44 ± 793.51 | -0.66337 ± 1.10246 | -0.74867 ± 1.33812 | -0.11245 ± 0.04042 | 0.10851 ± 0.00923 |
| Fixed50_50 | 9095.57 ± 437.23 | -1.01882 ± 0.41423 | -1.53376 ± 0.64666 | -0.12401 ± 0.04201 | 0.06483 ± 0.00777 |
| HistoricalAdaptiveCore | 8826.37 ± 736.05 | -1.27330 ± 0.61101 | -1.89084 ± 0.89307 | -0.15028 ± 0.07391 | 0.07644 ± 0.01286 |

| Metric: AdaptiveCore minus Fixed | Mean paired difference | Paired 95% interval |
|---|---:|---:|
| final_wealth | -269.20273 | [-437.2851, -131.08008] |
| sharpe | -0.25448263 | [-0.48386086, -0.093389251] |
| sortino | -0.35707544 | [-0.68090791, -0.1292923] |
| max_drawdown | -0.026267333 | [-0.037611604, -0.0066929996] |
| turnover | 0.011609589 | [0.0052654888, 0.017625422] |

These are exploratory core-only results, not Meta+Options evidence.


**New results paragraph.** "In the separate exploratory CORE48 experiment, fixed
50/50 finished at USD 9,095.57 +/- 437.23 and the adaptive core at USD 8,826.37 +/-
736.05 across five training seeds (sample standard deviations). The paired mean
wealth difference was -269.20 USD, with a conditional moving-block bootstrap 95%
interval of [-437.29, -131.08]. All five model families had mean final wealth below
the initial USD 10,000. Thus this experiment does not support an adaptive-core
advantage; it neither estimates an options benefit nor validates historical Table 2."
