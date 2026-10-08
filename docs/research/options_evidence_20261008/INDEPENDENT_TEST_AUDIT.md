# Independent-test audit

**INDEPENDENT_TEST_BLOCKED.** The raw options file SHA256 remains `245841a96854a037ff640266768e9046ae5bc0d28472859461d47ee93024ee7e`, identical to the prior full 7.8-million-row clock audit. That audit establishes quote coverage ending2023-12-29, not delivery. The derivative used by the five-seed run, strict_run/quote_daily.parquet, is deliberately bounded at2022-12-29; it must not be mistaken for complete raw coverage. No new data filenames were found relative to the previous41-file inventory. This is a repository-scoped conclusion.

2023 was validation in `artifacts/upgrade_v1/metagate/configs/fold4_selection.json:11`;2024 was development test in the same file:4 and `docs/research/METAGATE_DEVELOPMENT_RESULTS.md:11`. Neither is renamed untouched. No2023/2024 strategy metrics were opened or computed in this study.2025 remains CLOSED: no lockbox panel/outcomes loaded. Existing hashes and metadata do not create new independent observations. No outside acquisition was attempted.

Quote timestamps identify market observations. Session labels are not delivery times. Aggregate built_at/file creation/mtime/retrieval timestamps identify processing or retrieval vintage, not when a vendor originally released a usable batch. Vendor delivery, panel finalization/revision history and usage entitlement are still UNKNOWN. Yahoo adjusted prices are retrieval-vintage too. Same availability assumptions apply to all new comparators; this is not historical PIT certification.

## Missing and extra dates

Original SPY-calendar comparison through2022-12-29, preserved in CALENDAR_AUDIT.json:

- Missing quote sessions (13):2016-04-18,2017-09-27,2019-03-01,2019-05-24,2019-06-07,2019-09-30,2020-06-18,2020-11-27,2020-12-24,2022-05-11,2022-06-17,2022-06-24,2022-12-16.
- Quote dates outside SPY calendar (10):2018-12-05,2022-01-17,2022-02-21,2022-04-15,2022-05-30,2022-06-20,2022-07-04,2022-09-05,2022-11-24,2022-12-26.

No recovered vendor receipt explains these anomalies. Some extra dates coincide with market holidays, but a calendar coincidence does not establish why a vendor supplied a record. Exclude extras before rolling20 statistics. Missing quotes receive backward eligible carry, maximum7 calendar days; no fake quote/price. Market prices are never forward-filled across absent asset sessions. Current folds retain125 and128 common execution sessions.

## Dated eligibility example (UTC)

See CARRY_EXAMPLE.csv for original clock fields. Quote2020-06-17 observed20:00Z; assumed aggregate completion2020-06-18 03:00Z (23:00 New York); assumed eligibility2020-06-18 04:00Z (next SPY session00:00 New York). Decision session2020-06-19 occurs2020-06-20 03:30Z. Its latest **eligible** quote is still June17, because June18 is absent. The June19 quote, though observedJune19 20:00Z and assumed completeJune20 03:00Z, becomes eligible only on next SPY sessionJune22 04:00Z under the registered previous-session policy. Thus it is deliberately excluded from the June19 decision. June19 decision executesJune22 close; June22 decision usesJune19 quote and executesJune23 close. No quote from after the relevant cutoff is carried backward. Quote age atJune19 decision is2 calendar days. The extra conservative eligibility lag is an assumption, not inferred vendor latency.

## Minimum package required before an independent evaluation

For a genuinely unused period after2023 excluding the prohibited2025 lockbox:

1. SPY/SH/TLT original price files: symbol, session_date, timezone, OHLCV, adjusted_close/adjustment factors and corporate actions; observation and release timestamps, source/vendor/URL, retrieval receipt, vintage/revision identifiers, SHA256. No synthetic OHLC from option-underlying_last.
2. SPY chains: contract identity, quote/session/Unix timestamp with timezone, expiry, strike, C/P volumes, C/P IV, strike-distance-percent (current builder inputs); explicit missing conventions, duplicate/completeness records, original quote clocks. Supply warmup: at least20 eligible option sessions and30 finite feature sessions; preferably90 earlier market sessions for technical lookbacks, or a contiguous frozen-history extension.
3. Authenticated delivery/completion/revision receipts linked to files/sessions/contracts; actual available_at before decision. Without these, only a separately labeled assumed-availability experiment is possible, not certified PIT.
4. License/entitlement and permitted research/publication/redistribution scope.
5. Dated access/selection audit showing the proposed outcomes have not influenced choice. Lock code/checkpoints/scaler/gate, calendar/splits, sample size and acceptance/CI protocol before opening returns. User decision is required before proceeding to a new dataset; this study does not authorize hidden evaluation or further tuning.

INDEPENDENT_AUDIT_RECEIPT.json binds references and current inventory. A separate reviewer document was not attached/found; the task's listed objections were addressed, but this is not a claim to have reviewed an unavailable report.
