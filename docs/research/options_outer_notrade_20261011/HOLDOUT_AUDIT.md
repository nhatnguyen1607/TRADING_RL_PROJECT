# Metadata-only independent-period audit — 2026-10-14

INDEPENDENT_TEST_BLOCKED. No strategy outcomes after2020 were opened for candidate selection. No2025 data or lockbox was parsed.

The data filename inventory still contains the same41 paths as options_v2_20261007/POST2023_AUDIT.json (including .gitkeep). No new vendor extension/receipt is evident. The source hash is checked against the protected history. Prior metadata audit records the raw spy_eod_total.csv quote coverage ending2023-12-29; expiration dates after2023 are not observation coverage. SPY_price_from_options.csv and options_features_daily.csv are derivatives, not new authentic market/vendor feeds. Prior ten parquet-footer audit did not find a post2023 extension. This study reuses those hashed coverage receipts rather than reprinting/scanning millions of quote rows.

Evidence: docs/research/options_v2_20261007/INDEPENDENT_TEST_AUDIT.md, POST2023_AUDIT.json, PARQUET_METADATA_AUDIT.json; docs/research/options_cap_validation_20261005/HOLDOUT_AUDIT.md; artifacts/upgrade_v1/metagate/configs/fold4_selection.json.2023 was model-selection validation;2024 appears in broader development, despite252 price sessions per asset. Neither is an untouched holdout. No new evidence of vendor delivery, revision or research license was found in the scoped existing receipts/inventory. UNKNOWN is retained, not inferred from file creation or quote dates.

| item | existing meaning | minimum additional evidence |
|---|---|---|
| Quote timestamp | QUOTE_UNIXTIME/QUOTE_DATE with original timezone; observation only | Original SPY chain: contract ID, expiry, strike, C/P volume, C/P IV, STRIKE_DISTANCE_PCT, missing semantics, duplicate IDs and daily completeness |
| Vendor availability | Not established by quote clock or filename | Authenticated delivery/release times with timezone, batch/file IDs and hashes; panel/batch completion; revision/vintage history and retrieval receipts |
| Rights | UNKNOWN | Vendor entitlement/license permitting research/publication and stating redistribution restrictions |
| Price/calendar | Existing adjusted Yahoo retrieval vintage;2023/2024 previously studied | Authentic SPY/SH/TLT OHLCV, adjusted close/factors and corporate actions, observation/available/revision timestamps, exchange sessions/holidays; no fabricated prices |
| Coverage | Raw options known only through2023; no unused extension identified | A declared genuinely unused non2025 interval, preferably a complete calendar year; at least20 eligible options sessions and30 feature rows of prior context (prefer90 raw-price warmup sessions); explicit missing/extra-session list, past-only join and<=7-day quote-age rule |
| Independence | Existing2020–2024 development exposure prevents untouched claim | Dated access/selection audit, unopened outcomes, frozen code/checkpoint/config/acceptance criteria before any evaluation |

These are prerequisites, not a claim that supplying a file establishes independence or statistical power. If this candidate fails its gate, stop its selection; new data do not authorize a replacement parameter search.
