# Fresh self-financing training and evaluation — started2026-10-10, resumed2026-10-11

**NO_CANDIDATE / INDEPENDENT_TEST_BLOCKED. Technical PASS_WITH_LIMITATIONS.** All25 NEW expert fits completed20 epochs each (500 epochs,584000 training transitions), selected solely by validation. All eight requested comparator rows ran with matching seeds, dates, self-financing books and fees. No beta grid, historical checkpoint substitution, Word/Table2 edit, push or2025 evaluation.

Branch research/options-self-financing-train-20261010; parent8d88fbe116c8a6b826a8aac69b838ed9470c5845. Policy/config source commit17c69b8; launch receipt commit a1f80d7. Later verifier/reporting commits do not change any CONFIG_LOCK source hashes. Final handoff SHA is supplied separately. See EXECUTION_LINEAGE.json, CONFIG_LOCK.json and REGISTRY_LOCK.json.

## Part A: prior re-query versus frozen-target replay

PART_A_FOLD_SEED.csv preserves unrounded deltas by fold/seed. Nonterminal Meta beta changes341 at1e-12,298 at1e-6,21 at1e-3; Positive483/381/13. Max absolute beta changes0.00218642361445498 and0.0014522813074666577; pooled medians including zeros are0. Actual nonterminal target/execution changes343 and491; cancelled terminal proposals are separated from terminal holdings drift.

Equal-fold/seed mean cost changes are-0.0013791633840299401 USD (Meta) and-0.000094907871747969971 USD (Positive). Average absolute daily-difference totals are0.024557986024128901 and0.012752091546609159 USD: signs cancel, and small beta changes act on branch differences with smoothing. Hence old/new mean costs round to the same54.41 and55.70, despite true changes. Wealth changes+0.0279295155993168 and+0.0062840015227266111 USD. Individual fold costs need not match cents; see PART_A.md. No old-log policy-input bug was found and no old run was overwritten.

## What changed in this experiment

The25 old checkpoints remain immutable. THIS experiment initializes all25 experts afresh. Training, validation and inference use cash/units and drifted execution-price holdings. Target fractions refer to post-fee equity; fees equal0.001 times actual risky buy/sell notional. Cash plus marked units equals equity. State uses decision-known close/account, proposals and scores precede reading next close; terminal orders are cancelled. Delta0.05 is measured from decision-known allocation, not an oracle of the next fill's drifted weights. All comparators use risky target cap0.70 and the same smoothing/ledger; cancelled terminal holdings may drift above target caps. CURRENT_APPLIED_CONFIG.json records the actual SelfFinancingEnv, state shapes, modules and optimizer settings. The copied, unchanged APPLIED_CONFIG.json is only the ORIGINAL architecture reference, not the current environment/Git receipt.

Train1198 rows2015-03-31–2019-12-31, L30 and1168 transitions/episode; validation395 sessions2020-01-02–2021-07-27. A NEW train-only scaler was fit in the new namespace; its parameters equal the original train-only scaler but lineage differs. Features48/51 plus four account fractions; states30x52/30x55, three assets SPY/SH/TLT and eight fixed templates. GRU64, original AdamW/network/algorithm settings,20 epochs,teacher0. AC online TD and options categorical PPO are separate. Selected checkpoint maximizes net validation Sharpe, earliest exact tie. Optimizer selected-epoch state is saved; RESUME carries final epoch20 replay/RNG, not selected-epoch replay.

Fixed50/50 is predefined. Meta cap0.15 and PositiveEvidence15 formula/admission rule are unchanged. Gate fee forecast holds decision-known prices constant; realized fees use next observed close. Registry was locked after all25 fits and before evaluation opening. Complete history, selection/hash checks, deterministic replay and full-validation checkpoint replay are saved.

## Two2020 folds — already-seen development

125 and128 sessions, each resets10000 USD. Average the two fold metrics within seed, then mean +/- sample SD(ddof1) over five seeds; this is not a continuous annual portfolio.

| model              | final_wealth        | sharpe              | sortino             | max_drawdown         | turnover            | transaction_cost   |
|:-------------------|:--------------------|:--------------------|:--------------------|:---------------------|:--------------------|:-------------------|
| DQN                | 10347.24 +/- 152.88 | 0.49409 +/- 0.66204 | 0.82681 +/- 0.66970 | -0.05557 +/- 0.01684 | 0.08127 +/- 0.01856 | 104.59 +/- 23.99   |
| AC                 | 10279.98 +/- 271.90 | 1.00305 +/- 0.59723 | 1.21799 +/- 0.75036 | -0.06417 +/- 0.03585 | 0.02461 +/- 0.00696 | 31.24 +/- 8.66     |
| SAC                | 10381.09 +/- 209.94 | 0.51724 +/- 0.40470 | 0.74184 +/- 0.61538 | -0.08338 +/- 0.03083 | 0.07368 +/- 0.01205 | 94.93 +/- 16.37    |
| Fixed50_50         | 10335.13 +/- 176.92 | 0.92403 +/- 0.52208 | 1.31156 +/- 0.62771 | -0.04622 +/- 0.01339 | 0.04627 +/- 0.00747 | 59.34 +/- 9.50     |
| OptionsEnsemble    | 10593.74 +/- 309.17 | 1.32979 +/- 0.45704 | 1.84889 +/- 0.76146 | -0.04210 +/- 0.01602 | 0.04692 +/- 0.00429 | 60.95 +/- 5.03     |
| MetaCap0.15        | 10386.71 +/- 163.12 | 1.08228 +/- 0.44792 | 1.53658 +/- 0.55734 | -0.04403 +/- 0.01308 | 0.04305 +/- 0.00687 | 55.33 +/- 8.77     |
| Constant15         | 10380.51 +/- 177.25 | 1.06190 +/- 0.48709 | 1.50734 +/- 0.62545 | -0.04408 +/- 0.01295 | 0.04176 +/- 0.00607 | 53.66 +/- 7.70     |
| PositiveEvidence15 | 10358.99 +/- 157.84 | 1.00584 +/- 0.49718 | 1.43597 +/- 0.61670 | -0.04494 +/- 0.01384 | 0.04539 +/- 0.00679 | 58.27 +/- 8.66     |

## 2021–2022 — already-seen exploratory window

Common360 sessions2021-07-28–2022-12-29. This separately preregistered descriptive evaluation cannot override a failed development gate and is not independent confirmation.

| model              | final_wealth       | sharpe               | sortino              | max_drawdown         | turnover            | transaction_cost   |
|:-------------------|:-------------------|:---------------------|:---------------------|:---------------------|:--------------------|:-------------------|
| DQN                | 9024.12 +/- 473.92 | -0.88827 +/- 0.44921 | -1.26833 +/- 0.66673 | -0.14095 +/- 0.03901 | 0.09460 +/- 0.01347 | 324.43 +/- 50.33   |
| AC                 | 9025.17 +/- 448.00 | -1.06577 +/- 0.53657 | -1.55786 +/- 0.81481 | -0.14678 +/- 0.04110 | 0.02697 +/- 0.01538 | 92.12 +/- 50.95    |
| SAC                | 9199.60 +/- 894.58 | -0.68245 +/- 0.82879 | -0.98195 +/- 1.20934 | -0.13438 +/- 0.05491 | 0.09181 +/- 0.00829 | 318.77 +/- 29.46   |
| Fixed50_50         | 9059.95 +/- 423.84 | -1.07083 +/- 0.52640 | -1.59779 +/- 0.81923 | -0.13811 +/- 0.03143 | 0.05326 +/- 0.00609 | 183.33 +/- 21.61   |
| OptionsEnsemble    | 9222.06 +/- 260.52 | -0.88036 +/- 0.37770 | -1.25605 +/- 0.45704 | -0.11138 +/- 0.02724 | 0.04946 +/- 0.00828 | 172.05 +/- 28.64   |
| MetaCap0.15        | 9061.71 +/- 386.91 | -1.08782 +/- 0.49805 | -1.60729 +/- 0.76636 | -0.13488 +/- 0.02989 | 0.04889 +/- 0.00584 | 168.40 +/- 20.76   |
| Constant15         | 9106.11 +/- 400.63 | -1.04192 +/- 0.50416 | -1.54690 +/- 0.77494 | -0.13084 +/- 0.02941 | 0.04734 +/- 0.00501 | 163.41 +/- 17.83   |
| PositiveEvidence15 | 9010.43 +/- 383.37 | -1.13111 +/- 0.49027 | -1.68150 +/- 0.77229 | -0.14052 +/- 0.03058 | 0.05240 +/- 0.00653 | 179.89 +/- 23.16   |

## Unchanged cost gate and paired comparisons

The exact original candidate.select function tests PositiveEvidence15 on the two2020 folds: each fold seed-mean candidate wealth>Fixed, Sharpe>=Fixed and signed MDD>=Fixed; equal-fold/seed mean dollars<=Fixed AND<=MetaCap0.15, tolerance1e-12. MetaCap0.15 remains the incumbent, not a substitute candidate promoted after viewing results. No old USD ceiling is used. Fresh costs: Positive 58.268526650027184, Fixed 59.342457815100303, Meta 55.331689489145923, Constant15 53.655738169058694. Gate receipt:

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

Paired mean differences (per-seed values in PAIRED_COMPARISONS.csv):

| group                 | model              | comparator   |   final_wealth |     sharpe |     sortino |   max_drawdown |     turnover |   transaction_cost |
|:----------------------|:-------------------|:-------------|---------------:|-----------:|------------:|---------------:|-------------:|-------------------:|
| development           | MetaCap0.15        | Constant15   |        6.1987  |  0.0203789 |  0.0292406  |    4.91232e-05 |  0.0012914   |            1.67595 |
| development           | MetaCap0.15        | Fixed50_50   |       51.5783  |  0.158247  |  0.225023   |    0.00219534  | -0.0032188   |           -4.01077 |
| development           | PositiveEvidence15 | Constant15   |      -21.5204  | -0.056057  | -0.0713727  |   -0.000859794 |  0.00363269  |            4.61279 |
| development           | PositiveEvidence15 | Fixed50_50   |       23.8592  |  0.0818111 |  0.12441    |    0.00128643  | -0.000877506 |           -1.07393 |
| development           | PositiveEvidence15 | MetaCap0.15  |      -27.7191  | -0.0764359 | -0.100613   |   -0.000908918 |  0.00234129  |            2.93684 |
| exploratory_2021_2022 | MetaCap0.15        | Constant15   |      -44.4056  | -0.0458979 | -0.0603854  |   -0.004045    |  0.00155245  |            4.99496 |
| exploratory_2021_2022 | MetaCap0.15        | Fixed50_50   |        1.75387 | -0.0169902 | -0.00950425 |    0.00322347  | -0.00436582  |          -14.9317  |
| exploratory_2021_2022 | PositiveEvidence15 | Constant15   |      -95.6823  | -0.0891892 | -0.134591   |   -0.00967651  |  0.0050629   |           16.4795  |
| exploratory_2021_2022 | PositiveEvidence15 | Fixed50_50   |      -49.5228  | -0.0602815 | -0.0837101  |   -0.00240803  | -0.000855371 |           -3.44723 |
| exploratory_2021_2022 | PositiveEvidence15 | MetaCap0.15  |      -51.2767  | -0.0432913 | -0.0742059  |   -0.00563151  |  0.00351045  |           11.4845  |

PAIRED_CI.csv supplies95% shared-day paired moving-block intervals, block lengths10/20/40,2000 repetitions, RNG seed11. Every comparator and training seed uses the same sampled dates within each fold. The bootstrap resamples realized return/cost series; it does not retrain or re-query policy feedback on synthetic paths. It conditions on selected policies and reused histories and does not correct model/period selection. Five seeds are not five independent histories. Point improvements or conditional intervals do not waive the gate or establish independent superiority. No further grid is opened.

## Verification and runtime

66 tests PASS, plus3 final narrow tests after matching account arithmetic. Tests cover numeric drifted-fee examples, self-financing invariants, train/validation/inference parity, resume equivalence for all five algorithms, causal prefix/quote availability, scaler/splits, calendar, actions, smoothing and beta. Full new-run saved verification PASS: 150 logs; two identical checkpoint-inference passes and direct environment parity for expert books. All25 selected checkpoints replay their395-session validation metrics. Selected/final optimizer update counts, replay lengths, sampled training windows, RNG and resume identities were checked. See CHECKPOINT_AUDIT.csv, RESUME_STATE_CHECKS.csv, VALIDATION_REPLAY_CHECKS.csv, REPLAY_RECEIPT.csv and SAVED_LOG_CHECKS.csv.

Original373-file preservation receipt: {"matched": 373, "original_sha": "40da5866d145765e2d21c0c2dbfde036a1bc9fff"}. All25 old checkpoints and 2028 protected paths match their original hashes, including CORE48 and prior experiments. New artifacts live only under artifacts/options_sf_train_20261010 and this report namespace.

Pilot: five algorithms x one epoch plus validation, seed11, never production checkpoints. Pilot first-epoch serial estimate2.6725 hours for25 fits was approximate (buffer growth/concurrency overhead excluded). The original dispatcher was interrupted without a completion receipt; its exact wall duration and total all-attempt dispatch duration are UNKNOWN. On2026-10-11,23 complete fits were retained; SAC44 resumed after epoch17 and SAC55 after epoch11. Completed RESUMED dispatcher wall time 861.395s; summed per-fit recorded wall times 21043.297s overlap and exclude abandoned partial epochs/startup hash checks, so are not total wall time. Evaluation 157.716s; saved verification 62.968s. Exact pilot details and environment are in RUNTIME.json, PILOT_RECEIPT.json and ENVIRONMENT.json. CPU, one Torch thread/fit, initially three concurrent fits and two on resume.

## Limits and manuscript use

Vendor delivery/revision remains UNKNOWN. Prior-session completion/eligibility and quote age<=7 days are declared assumptions, not historical PIT certification. Adjusted-price simulation units, no separate dividends/cash interest/spread/impact, and retrieval-vintage prices remain limitations. Turnover is mean daily risky buy/sell notional/pretrade equity; cost is total dollars; Sharpe uses dailySD(ddof0), inherited Sortino negative-observation SD, MDD includes initial capital. Neither2020 nor2021–2022 is independent.

Keep historical Table2. A separate exploratory table may report these eight fresh-training rows with the above caveats; do not attribute them to old checkpoints or historical Meta+Options. MANUSCRIPT_NOTES.md gives wording boundaries. No Word edit was performed. RERUN.ps1 creates a fresh namespace; use sf_train_dispatch on the existing namespace only for explicit same-lock resume.
