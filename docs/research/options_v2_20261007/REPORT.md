# Meta+Options v2 completed study - 2026-10-07

**NO_CANDIDATE; INDEPENDENT_TEST_BLOCKED; technical PASS_WITH_LIMITATIONS.** Both preregistered horizons were rejected. No additional search, expert retraining, future strategy evaluation, Word editing or push was performed. The original cap study's decision remains unchanged. The goal of demonstrating higher net wealth without lower Sharpe has NOT been established.

## Development results

One new cost-preview gate; two registered configurations H=5/H=20. Original 25 expert checkpoints retained, 5 seeds, two separately reset 2020 half-year folds with 125 and 128 sessions (253 common execution dates). Each fold begins at USD 10,000. Within each seed, average each metric equally across the two folds, then report the mean and sample SD (ddof=1) across five seeds:

| model           | final_wealth      | sharpe            | max_drawdown       | turnover          | transaction_cost   |
|:----------------|:------------------|:------------------|:-------------------|:------------------|:-------------------|
| Fixed50_50      | 10466.31 ± 196.99 | 1.11764 ± 0.42559 | -0.05867 ± 0.01699 | 0.04238 ± 0.00986 | 54.32 ± 12.61      |
| MetaCap0.15     | 10500.45 ± 159.90 | 1.24819 ± 0.30014 | -0.05592 ± 0.01638 | 0.04115 ± 0.00755 | 52.90 ± 9.66       |
| OptionsEnsemble | 10603.03 ± 300.80 | 1.30373 ± 0.48602 | -0.05339 ± 0.01831 | 0.04775 ± 0.00451 | 61.96 ± 6.05       |
| V2_H5           | 10458.71 ± 318.35 | 0.93388 ± 0.58844 | -0.06137 ± 0.01633 | 0.05029 ± 0.00865 | 64.91 ± 11.25      |
| V2_H20          | 10467.62 ± 319.38 | 0.94287 ± 0.58292 | -0.06148 ± 0.01613 | 0.05216 ± 0.00849 | 67.39 ± 11.03      |

These are descriptive averages of fold metrics, NOT terminal wealth, Sharpe or drawdown reconstructed from a continuous annual portfolio. PER_FOLD_SEED.csv, PER_FOLD_SUMMARY.csv and PER_SEED_EQUAL_FOLD.csv retain every value including the constituent experts/SAC. All comparisons share exactly the same panel, execution dates, seed-matched checkpoints and canonical accounting. Risk-free return is0; Sharpe uses the inherited sqrt(252)*mean/std definition. No seed is an independent market history.

Detailed candidate-minus-Fixed fold means:

|   fold | model   |   wealth_delta |   sharpe_delta |   drawdown_delta |   cost_delta |   turnover_delta |
|-------:|:--------|---------------:|---------------:|-----------------:|-------------:|-----------------:|
|      0 | V2_H5   |      21.981927 |      -0.175636 |        -0.002998 |    14.828927 |         0.010939 |
|      0 | V2_H20  |      38.344638 |      -0.154022 |        -0.003064 |    16.383938 |         0.012095 |
|      1 | V2_H5   |     -37.184184 |      -0.191889 |        -0.002402 |     6.360123 |         0.004880 |
|      1 | V2_H20  |     -35.733492 |      -0.195517 |        -0.002563 |     9.747385 |         0.007469 |

Both candidates improve wealth in fold 0 but reduce Sharpe and worsen drawdown. In fold 1 both wealth and Sharpe decline and drawdown worsens. Both exceed the new protocol's Fixed cost guard. SELECTION.json therefore records null selected_horizon / NO_CANDIDATE. H=20's positive equal-fold wealth difference of USD 1.31 is a point estimate, not acceptance or evidence of superiority. The cost reference Fixed was explicitly locked for this NEW study; it does not retroactively alter the old cap 0.15 cost reference.

## Uncertainty

| model   | metric       |     delta |      ci_low |    ci_high |
|:--------|:-------------|----------:|------------:|-----------:|
| V2_H5   | final_wealth | -7.601129 | -208.409867 | 211.834828 |
| V2_H5   | sharpe       | -0.183763 |   -0.713062 |   0.240609 |
| V2_H20  | final_wealth |  1.305573 | -198.296305 | 225.531597 |
| V2_H20  | sharpe       | -0.174769 |   -0.680481 |   0.250528 |

Paired moving-block percentile95% intervals: block length 20,2000 draws,RNG 11. Same sampled dates for both policies and all seeds within each fold; equal-fold/equal-seed aggregation. PAIRED_BOOTSTRAP.csv includes all six registered comparisons against Fixed, cap 0.15 and Options Ensemble, with wealth, Sharpe, Sortino, drawdown, turnover, cost and return metrics. PAIRED_FOLD_SEED.csv and PAIRED_PER_SEED.csv provide the raw paired contrasts.

Intervals are conditional on fixed policies and reused development, without expert/gate selection correction or dynamic-state reconstruction at block joins. Neither wealth nor Sharpe interval versus Fixed establishes superiority. Do not interpret these as independent confirmation or use the intervals to reopen the failed selection.

## What was learned

The old cap 0.30 is cheaper than Fixed yet dearer than cap 0.15 in the aggregate; it correctly failed the old incumbent-based cost constraint. DIAGNOSTIC.md and 1800 daily diagnostic rows show that Options' aggregate advantage was not an every-day advantage. The historical mean options weight was only about 0.12-0.14, cap hits were frequent, and mixing dominated the accounting gap; smoothing and local gate switching fees were smaller. No winning hindsight allocation was selected from 2021-2022.

The new gate evaluates expected benefit from prior gross returns and the exact fee of its own smoothed order. Its fractional fee predictions match execution exactly. Nevertheless, mean beta was about 0.452/0.454, with 13.4/12.2 beta changes and 11.5/12.7 delta-blocked rows per fold-seed for H=5/H=20. Mean signed conditional gate-change fee contributions were USD 2.085/3.878; total cost was USD 64.914/67.386 versus Fixed54.320. Local cost awareness is not a guarantee of lower cumulative fees or good return forecasts. The measured outcomes reject these particular configurations; they do not prove every cost-aware coordination mechanism fails. No new mechanism or grid was tried afterward.

## Information and independence limits

The gate's historical return inputs exclude the current execution row; candidate target and fee previews use decision-known branch signals/holdings, not future prices. The unchanged options protocol uses prior-session quotes and explicit assumed completion/availability times. Actual vendor delivery/revision evidence remains UNKNOWN. Train-only scaler, feature order, templates and timing are inherited and hashed.

The 2020 folds are retrospective reused development: experts were trained through 2019, but checkpoint selection had used validation through 2021-07-27. They are NOT clean OOF expert validation and not evidence that those selected checkpoints were historically available in 2020. Historical diagnostics also informed method design. There is no independent result in this delivery.

The repository's option quote source ends2023-12-29. Existing2024 Yahoo price coverage is252 sessions per asset, but2024 already appeared in broader development and no post2023 raw options are present. Ten parquet derivative footers were inspected; none supplies a new vendor extension. See INDEPENDENT_TEST_AUDIT.md, POST2023_AUDIT.json and PARQUET_METADATA_AUDIT.json. The audit lists exact additional files, columns, timing, license and unused-period evidence required.2025 remains closed. Since no candidate passed, new data alone would not promote this rejected method.

## Tests, replay, preservation and lineage

- 38 tests PASS, including six v2 tests for warmup, fee-dependent choices, smoothed fee preview, state nonmutation, past-only window, prefix invariance under future data changes, seed/cap/accounting/terminal behavior and eligibility/fallback. Existing tests cover train-only scaling, quote availability, calendar, builder and causal score contracts.
- 100 neural expert passes (two deterministic passes for each of 25 checkpoints in each of 2 folds) match;40 gate passes match.100 saved logs round-trip with full-precision JSON weights.
- A separate verifier reconstructs all 100 ledgers from saved expert action indices and the frozen coordination rules, comparing all weights, gross/net returns, equity, costs, dates and seed/fold identities. REPLAY_RECEIPT.json reports PASS. Summary SD/metrics agree with replayed ledgers.
- All 1290 protected files from prior strict/cap studies and CORE48 retain SHA256; the original373 historical files match their baseline hashes separately. No historical table/result is overwritten. Old cap decisions remain fixed. The prior DOCX path was absent; no Word file was opened/edited, and its current checksum is UNKNOWN rather than falsely certified.

Execution source commit fa3295e40007cb604ecb1f39da4c5f9f6ce4bb12; action-replay verifier commit5f846a8195b7c410b69fb635706337c58764b0da; both descend from handoff4561c3a904189607c6daee99be8e2ed1991a17cb. PREREGISTRATION.json contains lock time/config/protected/source hashes; OPEN_RECEIPT.json records later opening. CHECKPOINT_LINEAGE.csv maps all 25 unique checkpoint hashes to both folds; CHECKPOINT_CONFIG_LINEAGE.json links feature/scaler/split/network/action config. There is no fitted neural gate checkpoint: the analytic rule and registered H are defined by locked code/config, and no H was promoted.

## Runtime and rerun

| stage                    |   seconds |
|:-------------------------|----------:|
| PREPARATION_RECEIPT.json |    24.498 |
| TEST_RECEIPT.json        |    59.665 |
| COMPLETE.json            |   428.408 |
| REPLAY_RECEIPT.json      |    33.320 |

Main replay plus all six bootstrap comparisons took428.41 seconds (7.14 minutes); independent action replay took33.32 seconds. Some stages overlapped, so summing stage times is not total wall time. No expert-training runtime is implied. A preliminary six-test smoke run preceded the final38-test receipt; it is not an additional set of distinct tests.

Run `./docs/research/options_v2_20261007/RERUN.ps1` from a clean checkout with frozen local data/checkpoints present. It creates a fresh namespace, refuses overwrite, checks registered hashes, runs software tests, development replay/bootstrap and independent action replay. It has no independent-test mode and never opens2025. Full100 trade logs live under `artifacts/options_v2_20261007/logs/`; manifests, metrics and receipts are archived beside this report.

MANUSCRIPT_NOTES.md provides qualified negative-ablation wording and explicitly preserves Table2. No manuscript superiority claim is supported. Remaining blockers are in BLOCKED_EXPERIMENTS.csv. Stop parameter selection as preregistered.
