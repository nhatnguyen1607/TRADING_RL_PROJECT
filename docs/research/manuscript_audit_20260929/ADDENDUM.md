# Calendar cross-check and final evidence notes

This addendum follows REPORT.md without replacing its generated results.

## Calendar and missingness

`calendar/CALENDAR_AUDIT.csv` compares the five surviving Table 2 logs with
observed SPY session dates from a separately frozen Yahoo response. All five match
exactly: 360 sessions, 2021-07-28 through 2022-12-29, no missing, extra, duplicate
or weekend dates. SAC remains UNKNOWN. This is an observed-market calendar, not
a separately authenticated exchange calendar. Only timestamps are used; newer
prices never enter historical PnL.

For 2015–2022, each HYG/LQD/EMB/TLT CSV and the daily options feature file has
73 dates absent from that SPY calendar, including holidays. The SPY options-derived
price cache has 13 missing SPY sessions and 10 extra dates. Local fallback files
therefore cannot silently substitute for the original input calendar. The daily
options CSV has 569 missing cells in this interval. These are descriptive file
checks, not proof of the exact panel consumed by historical training. Unparseable
date counts cover the entire raw file; other counts cover 2015–2022.

Reproduce into a new directory:

```powershell
python -m scripts.audit_manuscript_calendar --output artifacts/manuscript_calendar_recheck
```

## Source-reference clarification

For the Execution/accounting row in LEAKAGE_AUDIT.csv, use
`envs/trading_env.py:533` (MultiAssetTradingEnv.step), specifically price returns
at537, old-weight return at539, rebalance/cost at541–546, equity-ratio return at553.
The generated search reference points to the first step declaration in that file,
which belongs to the single-asset environment. The timing conclusion is unchanged.

The gross-minus-cost versus multiplicative-equity discrepancy belongs to the
offline ensemble scripts, not every expert environment: multi-asset experts return
the equity ratio at553. HISTORICAL_METRICS preserves each log's own fields.

## Timing and execution identity

Audit implementation/pilot commit: 347bf85a473dd95a62c82618eb4313de3dc2701e.
The branch began at 9d0b7fa3de3c6a315cba2fef351f272af29eeeb8; AUDIT_IDENTITY records
the later implementation actually executed, not a new historical identity.

TRAIN-only seed 11 pilot: 916 steps per model, one episode each. DQN 10.4155 seconds;
AC 10.8496 seconds. Linear extrapolation: approximately 35.44 minutes for this pair
at 100 epochs, or 177.21 minutes for five such pairs. These are capacity estimates
for the measured causal adapter/prefix only, not for the six-model experiment.
Options PPO/SAC/teacher work, larger splits and validation remain unmeasured.
These engineering fits do not constitute a completed paper seed.

Python Anaconda, Torch 2.9.1+cpu, one thread, no CUDA in this interpreter. Original
virtualenv passed 21 tests but lacked a Parquet engine: first audit stopped before
training, preserved at artifacts/manuscript_audit_20260929/partial_report. Anaconda
has pyarrow 19.0.0 and completed the pilot and 21 checks. No package was installed.

## Completion boundary

Audit documents and rerun commands exist. Historical recombination, paired
diagnostic, feature/config export and causal software probes are verified.
Five-seed Table 2 is BLOCKED_NOT_RUN. MULTISEED_RESULTS contains 30 explicit UNKNOWN
records. Original checkpoint/scaler/input identity and options receipt/release
vintages remain missing. Preserve these limits in any revised manuscript.
