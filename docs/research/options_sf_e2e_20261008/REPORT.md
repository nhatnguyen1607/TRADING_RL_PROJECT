# Private-account self-financing end-to-end evaluation ? 2026-10-08

**NO_CANDIDATE / INDEPENDENT_TEST_BLOCKED; technical PASS_WITH_LIMITATIONS.** Completed chronological re-query of all25 locked checkpoints over both2020 development folds and seeds11,22,33,44,55. Each expert, branch and comparator runs a private self-financing book. Actions, proposals, scores and beta are generated anew. No old action/target/beta log is an input to rollout. No expert retraining, new beta grid, Word/Table2 edit, push or2025 access.

Branch `research/options-self-financing-e2e-20261008`, parent `831b782aedac02264c027206c18e855a34ce1c58`. Protocol/source lock and execution commit `ceef8aabf2d70bce809f04e7af5a83f44e03072f`; LOCK/OPEN receipts bind source/config/input hashes before results. Later reporting/verifier additions do not change locked policy code. Final handoff SHA is supplied separately to avoid a self-referential commit field.

## Precisely what ran

(a) Published October8 accounting control, artifacts/options_self_financing_20261008: frozen beta/targets, re-accounted using self-financing cash/units. (b) THIS study: frozen CHECKPOINTS, fresh private-account feedback, fresh proposals/branch histories/score/beta, self-financing execution at every step. Neither is training under the new ledger. The original fitted weights, scaler, features, eight templates and25 checkpoint hashes remain unchanged. SAC is re-queried and logged as a private expert/control, but does not enter the four-expert ensembles.

At cutoff d, mark known cash and units at closeP[d], form four account fractions, append them to the original30-row scaled state, query the expert, smooth its template. Fixed and Options combine their two new expert proposals50/50 and smooth using their OWN books. Meta/Positive use only branch ledger observations completed before the decision, through d, excluding the not-yet-observed interval toP[d+1]. All orders are finalized before P[d+1] is read. Then the ledger marks drifted pretrade holdings at P[d+1], sizes post-fee target positions, deducts actual buy/sell fees and updates cash/units. Cash plus marked units equals equity with no injection. Terminal order cancellation retains units/cash; no free terminal rebalance.

The four account channels are fractions, not equity dollars. There is no invented price drift between a close execution and the later same-session23:30 decision. It would leak to build decision state from the next execution close. PROTOCOL.md and tests explicitly enforce this ordering. Quote fields retain inherited prior-session assumed availability; no new vendor delivery/revision evidence exists.

PositiveEvidence15 keeps the exact score formula, tanh positive mapping, cap0.15, window20, min-history5 and one-interval admission rule. Its fee forecast is the exact self-financing sizing cost **at decision-known prices held constant**, compared at the same outer account for beta b and0. This is a zero-price-move forecast, not an oracle of the future fill. Predicted and actual costs are logged separately and need not agree. Actual execution always uses the next close. No beta coefficient or threshold was fitted.

## End-to-end results

Each fold resets10000 USD:2020-01-02..06-30 has125 sessions;2020-07-01..12-31 has128. Average fold metrics equally within each seed, then mean+/-sampleSD(ddof1) across5 seeds:

| model              | final_wealth        | sharpe              | sortino             | max_drawdown         | turnover            | transaction_cost   |
|:-------------------|:--------------------|:--------------------|:--------------------|:---------------------|:--------------------|:-------------------|
| Fixed50_50         | 10463.45 +/- 195.99 | 1.11084 +/- 0.42353 | 1.40565 +/- 0.48066 | -0.05873 +/- 0.01700 | 0.04452 +/- 0.00907 | 57.07 +/- 11.58    |
| MetaCap0.15        | 10498.91 +/- 159.65 | 1.24439 +/- 0.29958 | 1.56558 +/- 0.37875 | -0.05595 +/- 0.01639 | 0.04233 +/- 0.00736 | 54.41 +/- 9.42     |
| Constant15         | 10491.57 +/- 180.95 | 1.23379 +/- 0.32856 | 1.55450 +/- 0.41514 | -0.05530 +/- 0.01658 | 0.04040 +/- 0.00664 | 51.87 +/- 8.47     |
| OptionsEnsemble    | 10601.06 +/- 300.99 | 1.29923 +/- 0.48635 | 1.78361 +/- 0.83289 | -0.05345 +/- 0.01834 | 0.04923 +/- 0.00467 | 63.86 +/- 6.20     |
| PositiveEvidence15 | 10494.55 +/- 174.55 | 1.22281 +/- 0.30777 | 1.54360 +/- 0.33920 | -0.05669 +/- 0.01661 | 0.04338 +/- 0.00807 | 55.70 +/- 10.34    |

These are averages of fold metrics, not a continuous annual portfolio. Turnover is mean daily traded notional/pretrade equity, both buy/sell legs; fee0.001. Sharpe uses zero rf and dailySD(ddof0); inherited Sortino uses SD of negative observations, not conventional downside RMS. MDD includes initial capital. Zero cash interest and retrieval-vintage adjusted prices remain unchanged; units are adjusted-price simulation units, not literal historical dividend/share accounting. No spread/impact realism is added.

All10 expert/comparator rows are in PER_FOLD_SEED.csv, PER_SEED.csv, SUMMARY.csv. Checkpoints were selected using2020?2021 validation: these folds are already-seen development, not OOF, not independent testing. Five training seeds are not five independent market histories.

## Unchanged cost gate, using the new incumbent

The original candidate.select function is called directly without modification. Each fold seed-mean wealth>Fixed, Sharpe>=Fixed and signed MDD>=Fixed passes. The cost conjunction still requires equal-fold/seed mean dollars<=Fixed AND<=MetaCap0.15, tolerance1e-12. Fresh end-to-end costs are55.695893 for PositiveEvidence15,57.073116 for Fixed and54.407186 for Meta. Candidate is cheaper than Fixed by1.377223 USD but more expensive than the fresh incumbent by1.288707 USD. Therefore **NO_CANDIDATE**, and selection stops.

Candidate mean wealth advantage versus Fixed is31.104204 USD and Sharpe advantage0.111964. It trails fresh Meta by4.359526 USD and0.021585 Sharpe. Old USD ceilings from the frozen-path run are NOT used. COST_GATE.json records the exact booleans. Positive point estimates or conditional CIs do not waive the failed cost constraint. No further grid or training was launched after seeing this result.

Paired candidate differences by seed (equal-fold metric differences):

| comparator   |   seed |   final_wealth |     sharpe |   max_drawdown |     turnover |   transaction_cost |
|:-------------|-------:|---------------:|-----------:|---------------:|-------------:|-------------------:|
| Constant15   |     11 |       -6.13809 |  0.0178472 |   -0.000395211 |  0.00204448  |          2.61047   |
| Constant15   |     22 |       29.2253  |  0.0211324 |   -0.00165912  |  0.00273172  |          3.47657   |
| Constant15   |     33 |       31.5816  |  0.0187445 |   -0.00154204  |  0.00445528  |          5.86851   |
| Constant15   |     44 |      -75.2925  | -0.149279  |   -0.00224795  |  0.00456972  |          5.75      |
| Constant15   |     55 |       35.5441  |  0.0366148 |   -0.00110507  |  0.00112002  |          1.41859   |
| Fixed50_50   |     11 |       62.3137  |  0.120353  |    2.18723e-05 | -0.00140367  |         -1.64318   |
| Fixed50_50   |     22 |       48.3716  |  0.165186  |    0.00856228  | -0.00202785  |         -2.37857   |
| Fixed50_50   |     33 |       54.6919  |  0.280103  |    0.00194845  | -0.00286854  |         -3.57207   |
| Fixed50_50   |     44 |       -1.16959 |  0.0189765 |   -1.05819e-05 | -5.15786e-05 |         -0.0888318 |
| Fixed50_50   |     55 |       -8.68658 | -0.024797  |   -0.000362638 |  0.000654633 |          0.796541  |
| MetaCap0.15  |     11 |      -15.9849  | -0.0369229 |   -0.000358707 |  6.92042e-05 |         -0.0267729 |
| MetaCap0.15  |     22 |       20.4817  |  0.0403145 |   -0.000123757 | -0.000228872 |         -0.335628  |
| MetaCap0.15  |     33 |      -10.2665  | -0.0342661 |   -0.000130675 |  0.000960944 |          1.19106   |
| MetaCap0.15  |     44 |      -69.8293  | -0.14647   |   -0.00224795  |  0.00429536  |          5.42114   |
| MetaCap0.15  |     55 |       53.8014  |  0.0694185 |   -0.000845608 |  0.000171035 |          0.193742  |

## Daily comparison (b) minus (a)

There are **0 changed actions in6325 expert decisions**, including0/1265 for seed44. All were actually re-queried, not copied. Account inputs are bit-identical after float32 conversion in6057/6325 rows; maximum remaining difference5.96e-8 (one float32 unit near these values). The private books end each nonterminal close at their own target fractions. Different wealth/fees therefore generally do not change these four fractional state inputs. This is an observed equivalence of expert ACTIONS in this run, not proof that arbitrary policies or alternative account schemas are equivalent.

New self-financing branch net returns/turnovers DO change score inputs relative to the original gate histories that generated(a). Excluding cancelled terminal decisions, Meta beta changes on341/1255 rows, maximum absolute change0.00218642; Positive beta changes on483/1255, maximum0.00145228. Their target instructions change on343 and491 rows respectively because smoothing also depends on the preceding book. Fixed,Constant15,Options have no meaningful nonterminal target or cost changes versus(a); their equality is an outcome, not reused input.

Target-change threshold1e-12 and cost-change threshold1e-9 are numerical reporting tolerances only, not selection parameters. Repeated cost/equity differences can persist on days with unchanged beta because the accumulated holdings/wealth path differs. DAILY_POLICY_DIFF.csv contains every old/new beta, target, executed-weight distance, turnover, fee and equity; DAILY_ACTION_DIFF.csv contains all old/new expert actions/account fractions. CHANGED_ACTIONS.csv is intentionally header-only because none changed.

Beware beta naming: old Fixed/Options log beta0.5 meant INTERNAL expert blending, not outer options share. Comparison normalizes outer roles to0/1; Constant15 to0.15. For the actual adaptive gates, stored old beta is used directly. Terminal planned targets versus cancelled old targets can differ even when neither trades; terminal rows are flagged and excluded from decision-change counts.

Per-seed equal-fold differences versus frozen replay, averaged across seeds:

| model              |   final_wealth |       sharpe |     turnover |   transaction_cost |
|:-------------------|---------------:|-------------:|-------------:|-------------------:|
| Fixed50_50         |   -1.81899e-13 | -5.86614e-15 | -8.32667e-18 |       -9.23706e-15 |
| MetaCap0.15        |    0.0279295   |  1.38275e-05 | -9.73889e-07 |       -0.00137916  |
| Constant15         |   -2.18279e-12 | -7.83262e-15 | -1.66533e-17 |       -1.98952e-14 |
| OptionsEnsemble    |    9.09495e-13 |  7.46113e-15 | -3.46945e-18 |       -4.26326e-15 |
| PositiveEvidence15 |    0.006284    | -2.66898e-05 | -1.41385e-07 |       -9.49079e-05 |

## Seed44 audit

All five experts retain their original actions in both folds. The following shows real nonterminal beta/target changes and cumulative accounting differences against(a):

|   fold | model              |   beta_changed |   max_abs_beta_delta |   planned_target_changed |   total_cost_delta |   terminal_wealth_delta |
|-------:|:-------------------|---------------:|---------------------:|-------------------------:|-------------------:|------------------------:|
|      0 | Constant15         |              0 |          0           |                        0 |        6.09484e-15 |             0           |
|      0 | Fixed50_50         |              0 |          0           |                        0 |        8.25967e-15 |            -1.81899e-12 |
|      0 | MetaCap0.15        |             13 |          0.00208012  |                       13 |       -0.00442538  |             0.185597    |
|      0 | OptionsEnsemble    |              0 |          0           |                        0 |       -3.12491e-14 |             1.81899e-12 |
|      0 | PositiveEvidence15 |             33 |          0.000983738 |                       33 |       -0.00509722  |            -0.119221    |
|      1 | Constant15         |              0 |          0           |                        0 |       -4.60361e-14 |            -7.27596e-12 |
|      1 | Fixed50_50         |              0 |          0           |                        0 |        5.56655e-14 |             7.27596e-12 |
|      1 | MetaCap0.15        |              4 |          0.00105295  |                        4 |       -0.00416865  |             0.0109838   |
|      1 | OptionsEnsemble    |              0 |          0           |                        0 |       -1.97394e-14 |            -7.27596e-12 |
|      1 | PositiveEvidence15 |             66 |          0.0013331   |                       68 |        0.00376847  |             0.036418    |

PositiveEvidence15 changes beta33 times in fold0 and66 in fold1; terminal wealth changes-0.1192208 and+0.0364180 USD versus(a). Its seed44 equal-fold wealth changes-0.0414014 USD, not a large improvement hidden by the aggregate. Meta seed44 gains0.1855970/0.0109838 USD in the two folds.

First seed44 Positive beta change: cutoff2020-01-08, execution2020-01-09, beta about0.017699->0.018155. The recomputed score gap is positive; the branch scores are approximately1.049433/1.292694. The gate's decision-price fee forecast differs from the next-close realized fee; this is logged, not treated as an accounting error. SEED44_POLICY_DIFF.csv, SEED44_ACTION_DIFF.csv and SEED44_CHANGE_SUMMARY.csv retain all values.

End-to-end seed44 outcomes:

|   fold | model              |   final_wealth |   sharpe |   max_drawdown |   turnover |   transaction_cost |
|-------:|:-------------------|---------------:|---------:|---------------:|-----------:|-------------------:|
|      0 | Fixed50_50         |        10672.6 |  1.51875 |     -0.0560737 |  0.0455222 |            57.8538 |
|      0 | MetaCap0.15        |        10726   |  1.58518 |     -0.0543039 |  0.0415189 |            52.8015 |
|      0 | Constant15         |        10736.6 |  1.58944 |     -0.0543039 |  0.0410067 |            52.1912 |
|      0 | OptionsEnsemble    |        11041.8 |  1.58172 |     -0.0591941 |  0.0526233 |            67.6639 |
|      0 | PositiveEvidence15 |        10632.5 |  1.44388 |     -0.0567265 |  0.0453605 |            57.5362 |
|      1 | Fixed50_50         |        10298.7 |  1.13399 |     -0.0583745 |  0.0518894 |            67.5226 |
|      1 | MetaCap0.15        |        10382.6 |  1.39845 |     -0.0556695 |  0.0471989 |            61.555  |
|      1 | Constant15         |        10383   |  1.3998  |     -0.0556695 |  0.0471623 |            61.5076 |
|      1 | OptionsEnsemble    |        10828.2 |  2.21294 |     -0.0442996 |  0.0503168 |            66.4452 |
|      1 | PositiveEvidence15 |        10336.5 |  1.24681 |     -0.0577428 |  0.051948  |            67.6625 |

Seed44 Positive underperforms Fixed in wealth/Sharpe in fold0 and outperforms it in fold1; neither per-seed story replaces the locked five-seed aggregate acceptance rule.

## Conditional paired uncertainty

| comparator   | metric           |      delta |      ci_low |    ci_high |
|:-------------|:-----------------|-----------:|------------:|-----------:|
| Fixed50_50   | final_wealth     | 31.1042    |   8.14146   | 64.0104    |
| Fixed50_50   | sharpe           |  0.111964  |   0.0484205 |  0.215041  |
| Fixed50_50   | transaction_cost | -1.37722   |  -2.0572    | -0.756588  |
| MetaCap0.15  | final_wealth     | -4.35953   | -42.3919    | 33.6704    |
| MetaCap0.15  | sharpe           | -0.0215852 |  -0.103483  |  0.0440246 |
| MetaCap0.15  | transaction_cost |  1.28871   |   0.012527  |  2.85892   |
| Constant15   | final_wealth     |  2.98409   | -39.184     | 52.0501    |
| Constant15   | sharpe           | -0.010988  |  -0.131178  |  0.106123  |
| Constant15   | transaction_cost |  3.82483   |   2.65075   |  5.2323    |

CI.csv retains ALL block lengths10/20/40,2000 draws each,RNG11,95% percentile intervals. Each draw shares date indices across policies and all seeds within a fold. These conditional fixed-policy/path intervals do not rerun expert states or gate decisions at block joins and do not correct reused-model-selection bias. No independent superiority claim; no significance-based retuning. Paired fold/seed values are in PAIRED.csv and PAIRED_PER_SEED.csv.

## Verification, runtime and limits

63 tests PASS (previous57 plus6 new), including adversarial future close/feature mutations that cannot alter current plans or raw scores, quote availability rejection, past score windows, warmup/caps, cost preview, private account state, smoothing, seed determinism and ledger conservation. Twenty full rollout passes (each fold/seed twice) yield exactly matching frames,100 expert-checkpoint inference passes,100 saved logs. An independent verifier rechecks cash/unit continuity, every trade/fee, account-state fractions, templates, branch proposals, lagged scores, new fee forecasts/beta, summaries and the gate from the saved logs. All100 pass.

Runtime: end-to-end experiment including duplicate inference, hashes/bootstrap 92.583 s; independent saved-log verification 34.108 s;63-test command 41.426 s. CPU inference; no GPU or training required. Original373 historical hashes, all25 selected checkpoint hashes and1865 protected prior entries remain unchanged. INPUT/CHECKPOINT/LOG/OUTPUT manifests and receipts are delivered; logs live under artifacts/options_sf_e2e_20261008/logs and are not embedded in the Git branch. Preserve local artifacts alongside the commit.

Run RERUN.ps1 with a fresh -Output namespace; the test, rollout and verifier commands were actually executed. Wrapper syntax is separately checked. No old decisions are read until the ROLLOUTS_FINISHED_BEFORE_OLD_LOG_ANALYSIS receipt is written; prior hash checks do not feed old decisions into inference.

Step5 (new-ledger-consistent TRAINING) was not invoked. These experts retain their old training reward/ledger history. A future retraining study would need its own preregistration, pilot/runtime estimate and25 fresh fits; none is implied by this result. Gate failure ends this selection run. No2025, Word edit, push, external data acquisition or historical artifact replacement. Vendor delivery/revision remain UNKNOWN; the explicit options availability assumption is not historical PIT certification.

Suggested manuscript statement: ?Frozen experts were re-queried with private self-financing account feedback and the overlay was recomputed causally. The positive-evidence overlay still failed the incumbent-cost guard on reused2020 development folds; no independently confirmed improvement or new-ledger retraining result is claimed.? Keep Table2 historical and separate.
