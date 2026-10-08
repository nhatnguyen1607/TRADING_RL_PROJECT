# Meta+Options evidence-gate study ? 2026-10-08

**NO_CANDIDATE; INDEPENDENT_TEST_BLOCKED; technical PASS_WITH_LIMITATIONS.** Exactly one registered gate was run; no parameter expansion, expert retraining, 2021?2022 candidate search, independent-test claim, Word/Table2 edit or push. The candidate improves mean wealth and Sharpe versus Fixed on both reused development folds but fails the preserved incumbent-cost ceiling. Stop selection; do not relax that ceiling after outcomes.

Branch `research/options-evidence-gate-20261008`, parent `20ebc5d9ddcac65edf0f54641f85747b29a29221`. Diagnostic lock/execution commit `fbf64bd4802b1be471ae9ce0ce4187842a2f7687`; candidate preregistration/execution commit `b1ef6a16fe4a30c0e95db4c6b95d6be667c46954`. CANDIDATE_LOCK.json binds spec, code, checkpoint/data lineage and diagnostic inputs before OPEN. Final documentation commit is reported in the handoff; no self-referential commit hash is embedded.

## Scope and comparators

Same25 fitted checkpoints, seeds11/22/33/44/55;2020 H1/H2 folds125/128 sessions, separately reset to10000 USD. No training. Original scaler fits1198 train rows ending2019-12-31, but checkpoint selection used2020?2021: these are **retrospective reused development, not OOF**. Every comparison shares the same panel, timeline, execution/fee ledger and bounded allocations. Metrics below are equal averages of the two fold metrics within each seed, followed by mean and sampleSD(ddof1) across five seeds. They are NOT metrics of one continuously invested annual portfolio. Five seeds are not five independent market histories.

| model              | final_wealth        | sharpe               | sortino              | max_drawdown         | turnover            | transaction_cost   |
|:-------------------|:--------------------|:---------------------|:---------------------|:---------------------|:--------------------|:-------------------|
| Fixed50_50         | 10466.31 +/- 196.99 | 1.11764 +/- 0.42559  | 1.41481 +/- 0.48401  | -0.05867 +/- 0.01699 | 0.04238 +/- 0.00986 | 54.32 +/- 12.61    |
| OptionsEnsemble    | 10603.03 +/- 300.80 | 1.30373 +/- 0.48602  | 1.79026 +/- 0.83396  | -0.05339 +/- 0.01831 | 0.04775 +/- 0.00451 | 61.96 +/- 6.05     |
| MetaCap0.15        | 10500.45 +/- 159.90 | 1.24819 +/- 0.30014  | 1.57082 +/- 0.37995  | -0.05592 +/- 0.01638 | 0.04115 +/- 0.00755 | 52.90 +/- 9.66     |
| Constant15         | 10493.17 +/- 181.44 | 1.23762 +/- 0.32946  | 1.55972 +/- 0.41686  | -0.05527 +/- 0.01656 | 0.03920 +/- 0.00702 | 50.33 +/- 8.97     |
| PositiveEvidence15 | 10496.76 +/- 175.57 | 1.22811 +/- 0.30978  | 1.55072 +/- 0.34249  | -0.05665 +/- 0.01659 | 0.04173 +/- 0.00875 | 53.57 +/- 11.23    |
| Cash               | 10000.00 +/- 0.00   | 0.00000 +/- 0.00000  | 0.00000 +/- 0.00000  | 0.00000 +/- 0.00000  | 0.00000 +/- 0.00000 | 0.00 +/- 0.00      |
| StaticSPY70        | 10519.06 +/- 0.00   | 1.09517 +/- 0.00000  | 1.38970 +/- 0.00000  | -0.15602 +/- 0.00000 | 0.00553 +/- 0.00000 | 7.03 +/- 0.00      |
| StaticSH70         | 9246.95 +/- 0.00    | -1.15206 +/- 0.00000 | -2.08737 +/- 0.00000 | -0.18490 +/- 0.00000 | 0.00553 +/- 0.00000 | 6.97 +/- 0.00      |
| StaticTLT70        | 10526.09 +/- 0.00   | 0.33933 +/- 0.00000  | 0.43040 +/- 0.00000  | -0.08836 +/- 0.00000 | 0.00553 +/- 0.00000 | 7.02 +/- 0.00      |
| StaticEqual70      | 10184.45 +/- 0.00   | 0.36569 +/- 0.00000  | 0.44442 +/- 0.00000  | -0.03103 +/- 0.00000 | 0.00553 +/- 0.00000 | 7.00 +/- 0.00      |

Turnover is mean daily L1 target change; drawdown signed. `sortino` is the inherited negative-observation-SD ratio, not conventional downside-RMS. PER_FOLD_SEED/PER_SEED/SUMMARY also provide separately named sortino_target_rms. Cash ratios0 are implementation conventions. Static70 targets ramp from cash under delta0.05 and cap0.70; they are constant-target simulations, not frictionless buy-and-hold.100% risky baselines are infeasible here. Static SD0 reflects determinism, not certainty. DQN/AC/SAC and both options experts are retained in full CSVs.

## Candidate decision, without changed thresholds

PositiveEvidence15 admits a bounded positive score advantage only when its one-interval past-gross benefit proxy exceeds incremental smoothed-order fee; neutral/negative evidence gets beta0. CANDIDATE_SPEC.md contains every coefficient, warmup, criterion and stop rule. No architecture/feature/training/accounting changes. It remains offline logged-proposal replay.

Wealth10496.760010 versus Fixed10466.312827; Sharpe1.228109 versus1.117642. Each fold passes mean wealth, Sharpe and drawdown guards. Dollar cost53.565262 <=Fixed54.319898 but >incumbent52.895581 by0.669681. Therefore the locked conjunction fails. Relative to incumbent it also loses3.694654 USD wealth and0.020082 Sharpe on average. Only3/5 equal-fold seed wealth differences versus Fixed are positive; seeds44/55 lose. No best-seed reporting.

Candidate beta is0 on774/1255 nonterminal decisions; positive on481, mean0.0448983.106 positive-score proposals fail the cost/benefit hurdle.24 delta-limited decisions, no risky-cap binding. Local fee awareness does not guarantee lower aggregate cost than incumbent; switching/path effects remain. The result is a negative eligibility result, not a claim that it loses mean wealth/Sharpe versus Fixed.

|   seed |   final_wealth |     sharpe |   max_drawdown |   transaction_cost |
|-------:|---------------:|-----------:|---------------:|-------------------:|
|     11 |       60.4732  |  0.116694  |   -9.79664e-06 |          0.0149789 |
|     22 |       47.742   |  0.164012  |    0.00854563  |         -1.77742   |
|     33 |       54.5005  |  0.279473  |    0.0019442   |         -3.38408   |
|     44 |       -1.69249 |  0.0174739 |   -3.65326e-05 |          0.447686  |
|     55 |       -8.78731 | -0.025316  |   -0.000359859 |          0.925652  |

Old cap study unchanged: cap0.30 cost168.54 USD versus Fixed170.75 and incumbent166.57; it was rejected for cost above incumbent, not above Fixed. Cap0.50 cost179.53 likewise fails. Previous v2 H5/H20 already failed its own Fixed-cost rule. For this new candidate both inherited ceilings were explicitly locked before outputs, with no later relaxation.

## What explains the coordination gap

Old beta cap condition is gap>=log(.15/.85)=-1.7346010554, NOT gap>0. On1265 development seed-days,921 hit cap (72.8063%);330 capped days have nonpositive score advantage.591 have positive score advantage;670 have positive mean net advantage in the prior score window (different concepts). Mean beta0.118651. Includes terminal logged beta; trading counts exclude cancelled terminal orders.

Only13 old Meta decisions hit the delta limiter; outer risky capacity binds0 times. Options exceeds Meta wealth in4/5 equal-fold seed means here, not all5 as in the historical360-session diagnostic. The historical all5 finding must not be copied to this period.

Relative to Options, average Meta-minus-Options wealth is -102.577123 USD. Exact additive log-growth decomposition: proposal selection -0.009715, smoothing -0.00005354, fee +0.000831. Conversion using each pair's wealth-gap/log-gap factor allocates -111.098195, -0.549901, +9.070973 USD respectively. This is an explicitly chosen arithmetic allocation, not a causal counterfactual decomposition. ATTRIBUTION_BY_FOLD_SEED.csv and daily artifact retain exact values. The blend toward Fixed dominates this measured gap; lower cost offsets part of it. It does not prove that more options exposure generalizes better.

Old Meta beats constant15 by7.287700 USD and0.010567 Sharpe, while costing2.562686 USD more. Its mean log-gap terms versus constant are +0.001025 selection, -0.00005322 smoothing, -0.000247 cost. All three block-length conditional CIs for this wealth/Sharpe difference cross zero. Thus the positive-evidence criticism is real, but neutral clipping alone is not demonstrated to explain total underperformance. Do not claim constant allocation is proven superior.

Conditional fee attributable to changing beta, holding today's proposals and the actual prior outer target fixed, averages2.016361 USD per fold-seed (signed). This is a local same-book comparison, not the cumulative cost of a separate frozen-beta policy. See BETA_COST_DAILY.csv and BETA_COST_BY_FOLD_SEED.csv. Target-versus-executed L1 includes separately flagged terminal cancellations; those are not delta/risky-cap binding events.

## Account state is part of the evaluated policy

The original ensemble is offline logged-proposal replay: experts observe private account weights, each private book smooths its target, branches blend those executed proposals, outer gate blends again, then its own book smooths/accounts. No logits mixture. Forty interleaved private-input replays match those offline ensemble logs numerically.

Concrete checkpoint example: seed11 DQN, cutoff2020-01-17, execution2020-01-21. Private account `[cash=.65,SPY=.15,SH=.05,TLT=.15]` selects action0/cash, smoothed risky `[.10,0,.10]`. Supplying outer account approximately `[.4675,.20625,.10625,.22]` to the same checkpoint/market features selects action3/TLT, smoothed private proposal `[.10,0,.20]`. Exact float32 input/vector values and action provenance are in ACCOUNT_EXAMPLE.json and ACCOUNT_TRACE.csv. This is a real fitted-policy counterexample to equivalence.

Feedback controls change only the four expert account INPUT channels. Private expert and branch shadow books still generate smoothed proposals/scores; this is not a fully single-book replacement. No feedback architecture is selected from these results:

| model                    | final_wealth        | sharpe              | transaction_cost   |
|:-------------------------|:--------------------|:--------------------|:-------------------|
| Feedback_Fixed50_50      | 10427.25 +/- 227.64 | 1.01756 +/- 0.52929 | 55.14 +/- 11.76    |
| Feedback_OptionsEnsemble | 10591.21 +/- 259.90 | 1.30713 +/- 0.46287 | 60.28 +/- 5.81     |
| Feedback_MetaCap0.15     | 10478.58 +/- 181.98 | 1.19625 +/- 0.34863 | 53.81 +/- 8.80     |
| Feedback_Constant15      | 10473.50 +/- 198.18 | 1.18395 +/- 0.38280 | 51.13 +/- 8.22     |

Compared with their matching offline modes, mean wealth changes -39.066945,-11.820042,-21.874607,-19.668038 USD respectively. ACCOUNT_ACTION_CHANGES.csv in the diagnostic artifacts records every fold/seed/expert changed-action count after independent checkpoint re-query.

## Conditional uncertainty

| metric           |     delta |     ci_low |    ci_high |   block_length |
|:-----------------|----------:|-----------:|-----------:|---------------:|
| final_wealth     | 30.4472   |  1.17306   | 63.5598    |             10 |
| sharpe           |  0.110467 |  0.0283618 |  0.221031  |             10 |
| transaction_cost | -0.754635 | -1.43116   |  0.0757572 |             10 |
| final_wealth     | 30.4472   |  7.29604   | 63.3821    |             20 |
| sharpe           |  0.110467 |  0.0468255 |  0.213323  |             20 |
| transaction_cost | -0.754635 | -1.38308   |  0.188527  |             20 |
| final_wealth     | 30.4472   | 15.8261    | 60.1231    |             40 |
| sharpe           |  0.110467 |  0.0603471 |  0.170863  |             40 |
| transaction_cost | -0.754635 | -1.41918   |  0.190715  |             40 |

Moving contiguous noncircular blocks10/20/40,2000 draws each,RNG11, percentile95%. Same sampled days across all policies/seeds within each fold; equal seed/fold weights. Both candidate wealth and Sharpe conditional intervals versus Fixed are positive, but these are fitted-policy/reused-history intervals with no selection correction, no retraining and no state regeneration at block joins. They do not establish independent superiority or override the failed cost guard. Full diagnostic/candidate comparisons, including Options/constant/incumbent, are retained; no selective interval reporting.

## Accounting and data limits

Fees use previous executed TARGET weights, not drifted pretrade holdings. At the same logged wealth, replacing only the turnover calculation with drifted holdings implies mean fee57.080247 versus54.319898 for Fixed,54.413498 versus52.895581 for old Meta, and16.882292 versus6.999032 for StaticEqual70 (terminal cancelled rows excluded). These are local diagnostic proxies, not newly simulated self-financing portfolio outcomes. Do not advertise the canonical ledger as full share-level accounting. No ledger was silently changed to favor the candidate.

CONFIG_AND_ACCOUNTING_AUDIT.md specifies exact action/feature order, state shape, rewards/teacher0, TD versus categorical PPO, actual PPO entropy0.001 versus constructor attribute0.002, checkpoint selection, adjusted prices/dividends, zero cash/rf and nonstandard Sortino. Historical unrecovered settings remain UNKNOWN. New protocols cannot certify historical Table2.

INDEPENDENT_TEST_AUDIT.md rechecks unchanged raw quote coverage through2023-12-29, bounded experiment derivative through2022-12-29,13 missing/10 extra dates and a timestamped eligible-past carry example.2024 already participated in development;2025 stays CLOSED. Vendor delivery/revision and entitlement remain UNKNOWN. Assumed prior-session availability is not historical point-in-time certification. No external source was obtained. A separate reviewer document was unavailable; this audit addresses the objections in the supplied task.

## Reproduction and evidence

RERUN.ps1 uses new output namespaces and the original locked checkpoint/data/diagnostic inputs; it runs software tests, diagnostic/re-query verification, derived tables and the one registered candidate. No optimization search or training. Source/input hashes, freeze-before-open receipts, runtime and environment are delivered beside the reports and in artifacts/options_evidence_20261008/. See VERIFICATION.md for final replay/preservation counts and measured runtimes, and OUTPUT_MANIFEST.json for output hashes.

Files for the manuscript: MANUSCRIPT_NOTES.md supplies bounded replacement wording. Keep Table2 historical; if adding these findings, use a separate exploratory-development table. No current result supports a claim of independently confirmed superiority.
