# Frozen-expert options cap study - 2026-10-05

**PASS_WITH_LIMITATIONS; NEGATIVE_SELECTION_RESULT; NO_INDEPENDENT_HOLDOUT.** Completed diagnosis and preregistered validation replay for seeds 11,22,33,44,55. Retain cap 0.15. No expert training, no candidate-cap 2021-2022 evaluation, no 2023 strategy evaluation, no 2025 lockbox access, no Word modification, no push. Historical Table2 and CORE48 remain unchanged.

The higher caps increased validation mean wealth and net Sharpe but both violated the locked cost guard. This is a negative selection result under the complete rule, not a claim that their wealth/Sharpe were worse. No threshold was relaxed and no extra configuration was tried. The goal of a confirmed wealth improvement without Sharpe deterioration remains unproven.

## Validation results (395 common sessions)

Mean - sample SD (ddof=1), equal weight for each of five seeds. Wealth and cost in USD; turnover is mean daily L1 weight change; drawdown is signed. All experts use the same selected checkpoints and 2020-01-02-2021-07-27 validation. **Validation previously selected expert checkpoints and is reused here.**

| model           | final_wealth      | sharpe            | max_drawdown       | turnover          | transaction_cost   |
|:----------------|:------------------|:------------------|:-------------------|:------------------|:-------------------|
| Fixed 50_50      | 11539.66 ± 687.54 | 1.26753 ± 0.40067 | -0.06813 ± 0.02100 | 0.04030 ± 0.01185 | 170.75 ± 48.16     |
| OptionsEnsemble | 11941.12 ± 772.35 | 1.42085 ± 0.39578 | -0.06806 ± 0.02491 | 0.04596 ± 0.00650 | 200.58 ± 33.03     |
| MetaCap0.15     | 11627.46 ± 616.24 | 1.37455 ± 0.30048 | -0.06526 ± 0.01994 | 0.03905 ± 0.00960 | 166.57 ± 39.41     |
| MetaCap0.30     | 11711.32 ± 543.37 | 1.46445 ± 0.21842 | -0.06383 ± 0.02065 | 0.03925 ± 0.00764 | 168.54 ± 31.97     |
| MetaCap0.50     | 11807.28 ± 457.65 | 1.53514 ± 0.19947 | -0.06286 ± 0.02277 | 0.04147 ± 0.00564 | 179.53 ± 24.55     |

Cap0.30 costs USD 1.97439 more than incumbent on average; cap 0.50 costs USD 12.96222 more. Both pass the other mean-level guards but fail cost<=incumbent. Validation eligibility is recorded in VALIDATION_ELIGIBILITY.csv; selection is0.15 in SELECTION.json. Full ten-model (including five constituent experts/SAC) per-seed metrics, Sortino and net return are in VALIDATION_PER_SEED.csv and SUMMARY_MEAN_STD.csv. PAIRED_SEED_DIFFERENCES.csv contains all five paired seed contrasts for each of the five registered comparisons. No best-seed reporting.

Selected/incumbent cap 0.15 minus Fixed 50/50, paired-day bootstrap:

| metric            |     delta |     ci_low |    ci_high |
|:------------------|----------:|-----------:|-----------:|
| total_return      |  0.008780 |  -0.001008 |   0.019704 |
| final_wealth      | 87.795857 | -10.075343 | 197.036890 |
| annualized_return |  0.005386 |  -0.000392 |   0.012055 |
| sharpe            |  0.107019 |   0.026013 |   0.201126 |
| sortino           |  0.134171 |   0.031278 |   0.269775 |
| max_drawdown      |  0.002869 |   0.000432 |   0.009519 |
| turnover          | -0.001256 |  -0.002300 |  -0.000097 |
| transaction_cost  | -4.180284 |  -8.473072 |   0.470054 |

Moving contiguous blocks length 20;2000 draws; RNG 11;95% percentile intervals. Within each draw every seed and both policies use the same date indices; aggregate seed differences with equal weight. Policies/checkpoints/selection remain fixed; no retraining, no state simulation at block joins, no checkpoint/cap selection correction. These are descriptive conditional intervals on reused validation, not independent confirmation. Even a Sharpe interval excluding zero does not remove selection bias. Five seeds are not five independent market histories. All cap/comparator intervals, including drawdown/turnover/cost, are retained in PAIRED_DAY_BOOTSTRAP.csv.

## Diagnosis and holdout audit

Historical 360-session replay confirms OptionsEnsemble 9383.53, Fixed 8882.84, Meta 8918.68 USD means, Options>Meta in all five seeds. Meta improves mean wealth by 35.84 USD versus Fixed but mean Sharpe falls 0.028393. Daily beta/cap/constraint and exact accounting attribution are in DIAGNOSTIC.md. Mixing toward Fixed is the dominant negative log-growth term relative to Options; smoothing is much smaller; outer risky cap never binds. This does not identify a universally superior cap.

2023 has250 aligned price/quote sessions and 972,162 quote rows, without extra/missing dates. The supplemental QA covers actual execution2023-01-03-2023-12-29, decisions2022-12-30-2023-12-28 and state context from 2022-11-16. All 51 features finite, maximum quote age4<=7 days. Nonetheless `artifacts/upgrade_v1/metagate/configs/fold4_selection.json` records 2023 validation for G2-G5: independence fails. No 2023 policy metrics were computed. Vendor delivery/revision timestamps remain UNKNOWN; inherited prior-session assumed availability is not historical PIT certification.

## Verification, lineage and preservation

- 30 original/new cap software tests PASS, plus2 adversarial timing tests PASS; the adversarial fixture explicitly detects an inclusive-current-row score mutant instead of hiding it at the clipping cap. See TEST_OUTPUT.txt and ADVERSARIAL_TEST_OUTPUT.txt.
- 25 historical checkpoint replays and 40 historical trade-log replays PASS.25 selected-epoch validation metrics match saved training histories exactly within numerical tolerance.
- 50 neural validation passes (two deterministic passes per checkpoint) agree.50 independent action/coordination ledger replays agree exactly with saved numeric ledgers; canonical JSON weight exports round-trip in float64. Same seed/calendar,3 assets,8 templates,risky cap 0.70,delta 0.05,0.10% fee and past quote availability checked.
- Original CSV exports retain NumPy display precision for vector columns; preserved unchanged. Use `artifacts/options_cap_validation_20261005/canonical_validation/` and CANONICAL_TRADE_MANIFEST.csv for full-precision weight replay. Ledger numeric columns in both exports are full precision and match exactly. No scientific rule changed for this serialization supplement.
- 1112 protected source experiment/CORE48 artifacts retain their hashes; original373 baseline files also match their original freeze manifest. PROTECTED_HASHES.json and PREREGISTRATION.json list exact SHA256 values; no replacement of historical numbers.

Code lineage: handoff3ef9c21ade79f4060c33f3fe6050c78e666decb2 - preregistration/executed replay68a93c4bf96a7c2f8e0cc1cc12c75a0db759cf8c - canonical replay verifier762d8e17128f4c1c2c089fc81bf4030149dd8d21. Subsequent additions only supply supplemental data QA/tests/reports; registered cap study source and inputs remain hash-identical. LOCK_RECEIPT.json binds preregistration hash and opening time. FROZEN_PROTOCOL_MANIFEST.json points to unchanged feature order, scalers, splits, action/network/optimizer settings and all 25 selected checkpoint hashes. No pilot or training was needed in this phase.

## Measured runtime

| stage                         |   seconds |
|:------------------------------|----------:|
| DIAGNOSTIC_RECEIPT.json       |    61.918 |
| VALIDATION_RECEIPT.json       |   433.308 |
| FINAL_VERIFICATION.json       |    18.343 |
| HOLDOUT_AUDIT.json            |    22.428 |
| 2023_EXECUTION_QA.json        |    21.857 |
| TEST_RECEIPT.json             |    83.665 |
| ADVERSARIAL_TEST_RECEIPT.json |     3.794 |

These are measured elapsed times per stage; some stages overlapped, so their sum is not end-to-end wall time. Validation replay plus all five bootstrap comparisons took433.31s (7.22min). A preliminary29-test smoke run before the final additional case took84.773s and is separate from the30-test receipt above. No retraining runtime is claimed. ENVIRONMENT.json records current CPU/software environment.

## Reproduction and remaining limits

Run `./docs/research/options_cap_validation_20261005/RERUN.ps1` from a clean checkout with original frozen local inputs/checkpoints present. It creates a fresh output namespace, refuses overwrite, checks input hashes, runs tests, historical replay,2023 data-only QA, reused-validation replay/bootstrap and canonical action-log verification. It neither downloads data nor trains. All raw experiment output is under `artifacts/options_cap_validation_20261005/`; archived summaries/manifests are beside this report. 2023 QA supplemental module does not change selection logic.

BLOCKED_EXPERIMENTS.csv identifies actual blockers: unused independent period/provenance and authenticated vendor delivery/revision history. Missing old-paper checkpoints do not block these fresh replays. Do not expand the cap grid after this result, reinterpret2021-2022 as untouched, or substitute2025. MANUSCRIPT_NOTES.md supplies qualified sentences and a separate supplementary-table scope; no Word file edited.
