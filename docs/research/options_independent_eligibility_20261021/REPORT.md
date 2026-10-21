# MetaCap0.15 independent-evaluation eligibility â€” 2026-10-21

**PIT: ASSUMED_AVAILABILITY. Actual vendor point-in-time availability: UNKNOWN.**
**INDEPENDENT_TEST: BLOCKED. No eligible interval established in this repository.**

Audit starts from clean commit `35645e2391785e8fc0331c0876d43f2bc876851c`, on
`audit/options-independent-eligibility-20261021`. Classification:
EXISTS_AND_VERIFIED eligibility audit, with provenance limitations. No policy
execution, training, optimization, gate change, downloads or terms acceptance.
MetaCap0.15 remains the incumbent. Word/Table2 and historical results are unchanged.

## Source and transformation lineage

The raw source is `data/external/spy_eod_total.csv`, SHA256
`245841a96854a037ff640266768e9046ae5bc0d28472859461d47ee93024ee7e`.
The hash-bound full-file audit records 7,796,703 rows, 2,261 quote dates,
2015-01-02â€“2023-12-29. This audit rehashes the source, reuses the complete
clock/schema audit, and reads only compact frozen intermediates for alignment;
it does not reprint or reparse millions of quotes.
Evidence: `artifacts/upgrade_v1/data_provenance/OPTIONS_SOURCE_AUDIT.json`,
`docs/research/manuscript_audit_20260929/OPTIONS_CLOCK_EVIDENCE.json:6`.

`QUOTE_UNIXTIME`, `QUOTE_READTIME`, `QUOTE_DATE` and `QUOTE_TIME_HOURS` agree
with 16:00 America/New_York across the prior full-file check. The timezone is
inferred and checked, not vendor-certified. SPY identity is inferred from the
file; explicit underlying ticker is absent in the audited schema. Vendor,
original acquisition receipt, exact source/Kaggle URL, license/entitlement,
release/delivery, historical batch completion and revisions remain UNKNOWN.
Neither 16:00 nor local creation/mtime proves delivery before a decision.

Historical path: `scripts/build_options_features.py:152` reads the raw chain
plus local TLT/HYG/LQD/EMB files and writes `data/external/options_features_daily.csv`.
The old chunk means/sum construction is at lines67â€“78; those artifacts are
preserved, not regenerated. `utils/data_loader.py:293` loads this feature CSV;
line327 performs a date-left-join and unbounded forward fill. Same-day matching
has no release-time test. Extra quote days can enter legacy rolling statistics
before the equity join. The exact historical execution lineage remains partly
UNKNOWN; current source behavior is not a reconstructed old run receipt.
`SPY_price_from_options.csv` is a derivative cache, not original Yahoo OHLC.

Repaired MetaCap0.15 lineage: `training/repair/data.py:103` builds chunk-invariant
volume sums/counts and IV means, retaining min/max quote clocks. Missing genuine
receipts leave `available_at` NaT (lines157â€“175). The separate assumed protocol
in `training/repair/options_assumed.py:52` filters to the SPY calendar BEFORE
rolling Z20, assumes quote-day completion23:00 NY and next-SPY-session00:00
eligibility, then joins backward against decision23:30 NY (lines56â€“76). Quotes
must be strictly from earlier sessions and at most seven calendar days old.
Execution is the following observed close, whose precise historical wall clock
is UNKNOWN. No assumption becomes a vendor receipt.

Frozen derivatives are `artifacts/options_assumed_20261003/strict_run/quote_daily.parquet`,
`panel.parquet`, `TIMELINE.csv`, `SOURCES.json` and `MANIFEST.json`. The latter's
2026-10-03 build timestamp is local preparation only. The self-financing training
namespace copies this frozen panel/timeline (`training/repair/options_sf_train.py:53`);
the 25 checkpoint identities are checked against the saved registry. Short
interest and unsupported credit composites are excluded from the repaired
three-feature options branch.

Equity identity comes from the saved Yahoo SPY/SH/TLT receipts, retrieval
2026-09-10 08:37:12.580672 / 08:37:14.071107 / 08:37:14.809328 UTC respectively.
`SOURCES.json` records exact raw hashes/paths and OHLC adjustment by AdjClose/Close.
These are retrieval-vintage prices, not historical revision archives. The mixed
2015â€“2025 response payloads are NOT reopened or hashed in this audit. Their
recorded hashes are labeled as such. Calendar checks use the previously frozen
pre-2025 panel and hash-bound coverage QA, not a new Yahoo request.

## Exact calendar discrepancies

`CALENDAR_DIFF.csv` has one row per date, source/snapshot/hash, code references,
saved quote used on that date and on the next decision, actual repaired handling,
legacy code semantics and cause. The frozen common panel covers2015-03-31 through
2022-12-29; within this interval it reproduces exactly all23 discrepancies in the
original2015-01-02â€“2022-12-29 audit. All23 dates lie inside the common interval.
This is a saved Yahoo observed-session comparison, not an independently
authenticated exchange holiday calendar.

Missing13: **2016-04-18, 2017-09-27, 2019-03-01, 2019-05-24, 2019-06-07,
2019-09-30, 2020-06-18, 2020-11-27, 2020-12-24, 2022-05-11, 2022-06-17,
2022-06-24, 2022-12-16.**

Extra10: **2018-12-05, 2022-01-17, 2022-02-21, 2022-04-15, 2022-05-30,
2022-06-20, 2022-07-04, 2022-09-05, 2022-11-24, 2022-12-26.**

Missing quotes trigger backward carry of eligible earlier observations; prices
or quotes are never fabricated. Extra dates are excluded before rolling and
have no equity decision. At a missing session, the normal strictly-prior rule
already excludes its same-day quote; the absence can also extend carry at the
following decision. The saved timeline explicitly demonstrates both dates.
**Cause is UNKNOWN for every discrepancy.** Recognizable holiday dates are not
proof of why a vendor row exists or is absent. There is no date-specific receipt
showing these differences were all caused by a Yahoo re-download.

## Period usage and independent eligibility

`PERIOD_USAGE.csv` distinguishes expert training, validation, rule selection,
development evaluation and data-only QA. It also enumerates all five saved
Panel A fold-selection manifests rather than attributing their results to the
options strategy.

| Interval | Existing use | Independent test status |
|---|---|---|
| 2015â€“2019 | Frozen experts trained; scaler fit; later gate fit/2019 validation | BLOCKED: training/development |
| 2020â€“2021-07-27 | Expert checkpoint and cap selection validation | BLOCKED: selection |
| Two2020 folds | Repeated coordination/SF/no-trade/evidence/gate development | BLOCKED: repeatedly seen |
| 2021-07-28â€“2022-12-29 | Historical360-session table/blend inspection and later exploratory evaluation | BLOCKED: already used |
| 2023-01-03â€“2023-12-29 | Panel A fold4 validation selection; options/equity metadata QA | BLOCKED: selection exposure |
| 2024-01-02â€“2024-12-31 | Broader Panel A development evaluation; equity QA | BLOCKED: seen and no SPY-chain extension |
| 2025 | Closed, not opened or hashed | Excluded; no eligibility claim |
| After2025 | No suitable repository options/equity package established | BLOCKED: missing package and access/provenance evidence |

2023 is NOT blocked by missing quotes: prior hash-bound QA establishes250 matching
options/equity sessions and valid assumed-availability state context, maximum
quote age4days (`options_cap_validation_20261005/2023_EXECUTION_QA.json`). Direct
selection evidence is `artifacts/upgrade_v1/metagate/configs/fold4_selection.json:11`,
including candidate-run mappings. This is broader-project Panel A selection,
not proof that MetaCap0.15 itself was evaluated in2023; it nevertheless defeats
an untouched-period claim. No new strategy result for2023 was computed here.
2024 has252 aligned equity sessions in the saved QA, but no repository raw SPY
quotes after2023. Auxiliary date-only ETF CSV coverage through2024-08-19 is not
a SPY options chain. Expirations after2023 do not extend quote observation coverage.

The exact historical Table2 TRAIN/validation boundaries and execution commit are
partly UNKNOWN (`manuscript_audit_20260929/RUN_LINEAGE.csv`); the repaired splits
must not be retroactively assigned to that run. This uncertainty does not erase
the documented historical360-session result or later selection exposure.

## Preservation, checks and rerun

`evidence_complete/PROTECTED_BEFORE_AFTER.csv` records expected, before and after SHA256
for every permitted protected path, including373 historical identities and25
frozen experts. Conservatively excluded protected paths are listed in
`evidence_complete/CLOSED_EXCLUSIONS.csv`; mixed-year data payload exclusions appear
in `PROVENANCE_MATRIX.csv` as RECORDED_ONLY_NOT_READ, with recorded hashes only: no claim of fresh
verification for those exclusions. No lockbox content is opened even for hashing.
`evidence_complete/AUDIT_RECEIPT.json` records exact PASS/FAIL counts, runtime, source SHA
and zero training/policy calls. `evidence_complete/TEST_RESULTS.csv` lists the checks.
`RERUN.ps1` writes a fresh audit directory and never overwrites historical outputs.

## Decision and next step

Stop at **ASSUMED_AVAILABILITY / INDEPENDENT_TEST_BLOCKED**. This audit supplies
no evidence of independent superiority over Fixed50/50 and changes no cost gate.
The next authorized step is provenance/eligibility review of the package in
`DATA_REQUEST.md`, not another development test. In particular, supply the exact
vendor/product or Kaggle owner/slug/version for `spy_eod_total.csv`; no exact
dataset URL is recoverable locally. Supply authenticated batch delivery and
revision receipts, licensing, synchronized equity and an access/selection audit
for a genuinely unused period before a separately authorized one-time evaluation.


Audit implementation note: the first read-only attempt completed its before-hash inventory, then stopped because the documentation copy does not contain quote_daily.parquet. The source path was corrected to the authoritative artifacts/options_assumed_20261003/strict_run namespace. The partial evidence/ directory is preserved; a second attempt then caught the first-panel-session warmup boundary. The check was corrected to verify that pre-panel quote membership/lag, and latest-eligible-quote equality on every interior session. The second partial directory evidence_verified/ is preserved. Only evidence_complete/ is the completed audit. No scientific rule or source data changed.


## Final audit receipt

Completed audit: **14 PASS / 0 FAIL**, plus **6 PASS / 0 FAIL** narrow safety tests. Two initial audit implementation attempts stopped before completion (incorrect documentation-copy path, then warmup-boundary assertion); their partial receipts are preserved and are not successful audits. Complete audit runtime: **40.268192 seconds**; unit-test bodies0.004 seconds. Editing and the two partial attempts are excluded; their total active wall time was not recorded.

All **4,111 manifest entries / 4,095 unique normalized paths** match before/after, including373 historical identities and25 frozen expert checkpoints. The one conservatively skipped protected entry is lockbox controller source; no lockbox payload was hashed. Mixed-year Yahoo payloads and full Panel A payloads were also not reopened: their provenance hashes are recorded metadata only. Source URL search inspected448 small source/document/metadata files and found no exact Kaggle/source URL for the raw SPY CSV (SOURCE_URL_SEARCH.json); this is scoped negative evidence, not a claim about datasets outside the repository.

The receipt records the starting Git SHA plus exact AUDIT.py SHA256; the final commit contains source and outputs. Root CSVs are byte-identical copies of evidence_complete outputs. Historical train/validation UNKNOWN values remain explicit in the report and old RUN_LINEAGE.csv rather than being filled with repaired split dates.
