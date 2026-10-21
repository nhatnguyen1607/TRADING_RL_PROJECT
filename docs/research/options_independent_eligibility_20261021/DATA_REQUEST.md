# Data package required before an independent MetaCap0.15 test

This is a request for provenance and sealed data, not authorization to download,
accept terms, train, tune, or evaluate. MetaCap0.15 and the cost gate remain fixed.

## Identify the existing source first

Provide the original source of **`spy_eod_total.csv`**, SHA256
`245841a96854a037ff640266768e9046ae5bc0d28472859461d47ee93024ee7e`.
Its repository identity is SPY EOD options, 7,796,703 rows and 2,261 quote dates,
2015-01-02 through 2023-12-29. The actual vendor/product and Kaggle dataset slug
are **UNKNOWN**. We cannot truthfully supply an exact Kaggle URL from this schema.
Do not identify a vendor merely because its column names resemble this file.

If obtained from Kaggle, supply the exact `owner/dataset-slug`, dataset page URL,
version number, download/API receipt and UTC acquisition time, original archive
filename and SHA256, uploader/source attribution, upstream vendor/product URL,
dataset card and license/academic-use terms. Kaggle upload/update/download time
is not historical quote delivery. Supply the underlying vendor release receipts
or explicitly retain that field as UNKNOWN. A current re-upload is insufficient
to reconstruct historical revision vintages.

If directly acquired, supply the product name/URL, vendor identity, redacted
order/entitlement receipt, original download timestamp and research/publication
rights, including redistribution limits. Do not send credentials or payment data.

## Required content and clocks

- SPY contract identity: explicit underlying, expiration, strike, call/put or
  linked call/put records, contract identifier; original `QUOTE_UNIXTIME`,
  `QUOTE_READTIME`, `QUOTE_DATE`, `QUOTE_TIME_HOURS`, timezone and DST convention.
- `C_VOLUME`, `P_VOLUME`, `C_IV`, `P_IV`, `STRIKE_DISTANCE_PCT` or authenticated
  inputs for that field; units, missing-value markers, duplicates and batch
  completeness flags. These support the existing three options features;
  no new feature is requested. Preserve raw quotes rather than synthesize OHLC.
- For every batch: `published_at`, `delivered_at`/receipt, completion time,
  timezone, file/hash and session/contract linkage. Supply revision ID,
  `revision_available_at`, corrected-record history and original vintages.
  Earliest feature availability must include every contributing rolling-window
  batch. The clock 16:00 and filesystem mtime are not release evidence.
- Vendor explanations or correction receipts for **each date in CALENDAR_DIFF.csv**:
  13 SPY sessions without quotes, 10 quote dates outside the saved SPY calendar.
  Without such evidence their causes remain UNKNOWN.
- Synchronized authentic SPY/SH/TLT daily OHLCV, adjusted close/factors,
  corporate actions, session calendar, timezone, observation and publication
  times, retrieval receipt, revision/vintage metadata and SHA256. Repository
  equity provenance points to Yahoo chart endpoints such as
  `https://query1.finance.yahoo.com/v8/finance/chart/SPY` (SH/TLT analogues).
  These URLs identify the existing feed; this audit did not query them.
  Preserve the actual saved request parameters in the receipt. A current Yahoo
  retrieval does not establish the prices available historically.

## Coverage and independence requirements

2020 and 2021–2022 are repeatedly used development data; 2023 was used in
broader-project validation/selection; 2024 was evaluated in broader development
and lacks a repository SPY-chain extension. 2025 remains closed and excluded.

Potential package for **eligibility review only**: 2026-01-01 through the last
completed session on or before 2026-10-21, **only if** an access/selection audit
can establish the period was not used for this project's model or rule decisions.
Do not send policy performance or open its outcomes for selection. Reserve at
least 90 initial valid equity sessions and 20 eligible options sessions as
warmup, without 2025. Final evaluation dates and sample count require metadata
review and a prospective protocol lock; this short interval may be underpowered.
If no untouched retrospective interval can be established, collect a future
interval after a new dated evaluation lock, with its duration/end date declared
in advance. No fallback to a seen interval is authorized.

Supply an access log/declaration covering people, dates, data versions, viewed
market/policy outcomes and decisions influenced by them. Freeze the exact
MetaCap0.15 code, 25-checkpoint registry, scaler, accounting, comparators,
calendar, cost/performance criteria and one-opening procedure before evaluating.
Data delivery enables review only; it does not automatically establish PIT or
independence. No claim of superiority over Fixed50/50 is currently supported by
an independent test.
