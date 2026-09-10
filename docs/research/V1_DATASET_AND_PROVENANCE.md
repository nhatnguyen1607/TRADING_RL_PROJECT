# V1 dataset and provenance freeze — Phase 4

Date: 2026-09-10. Verdict: `V1_PRIMARY_DATA_READY_OPTIONS_LIMITED`.
`PRIMARY_DATA_VERDICT=READY`; research state remains `EVALUATION_READY`.
No MetaGate, model training, paper performance comparison or 2025 strategy evaluation was run in this phase.

## Identities and scope

- ORIGINAL_RESEARCH_HEAD_SHA=`40da5866d145765e2d21c0c2dbfde036a1bc9fff`.
- UPGRADE_BRANCH_START_SHA=`196f9a13ab261c741ce55a1047855554943184e7`.
- Phase 4 starting HEAD=`43712ba483231107de1eef4d5b5f0052e9d858de`; starting worktree was clean on `research/adaptive-meta-upgrade-v1`.
- Acquisition commit=`5a32cff065bc6a44e611faa9b341a580aeffd815`.
- Panel/guard/test implementation commit=`2e9f6c4aa9e35e1e6d3726b59da49dc8e81b650f`.
- The documentation commit is the commit containing this file; its full identity is recorded in the local `PHASE4_FINAL_RECEIPT.json` below.

The original identity, main branch, frozen historical files and Phase 3 proxy snapshot remain separate. `HISTORICAL_PRESERVATION.json` verifies 373 historical manifest entries unchanged; only the explicitly authorized governance files `.gitignore` and `docs/research/DECISION_LOG.md` are excluded from that comparison. No push occurred.

## Inspect-before-inventing classification

| Capability | Classification | Exact delta |
|---|---|---|
| Technical features, causal alignment, train-only scaler, relation statistics and folds | EXISTS_AND_VERIFIED | Reuse `training/v1/data.py`, `relations.py`, `folds.py`; feed authentic adjusted inputs and actual SPY sessions. |
| Local data manifest / immutable writing | EXISTS_BUT_PARTIAL | Reuse `local_data.sha256/write_once`; replace primary proxy eligibility with a separate authentic snapshot. |
| External source retrieval | NEW_AND_JUSTIFIED | Explicit user-approved Yahoo/CBOE/FRED/Fed allowlist, preserved HTTP bytes, explicit dates and receipts. |
| Final lockbox and authenticated panel loader | NEW_AND_JUSTIFIED | Hash-checked active panel, default development slice, environment/metric/fitting guards. |
| Options chains and old feature builder | EXISTS_BUT_PARTIAL | Audit all existing raw rows; no duplicate options implementation and no approval with missing provenance. |
| Trainable MetaGate | DEFERRED_OR_REJECTED | Deferred to the next phase; this phase only clears the primary data gate. |

## Active immutable evidence paths

All paths below are repository-relative. Raw inputs and generated artifacts are local and Git-ignored; downloader, loaders, tests and this documentation are committed.

| Evidence | Path |
|---|---|
| Raw approved snapshot | `data/v1_external_raw/phase4_2015_2025_attempt2/` |
| Active pointer | `artifacts/upgrade_v1/data_manifest/ACTIVE_DATASET.json` |
| Panel A | `data/v1_processed/authoritative_20260910/panel_a_core.parquet` |
| Provenance directory (P) | `artifacts/upgrade_v1/data_provenance/authoritative_20260910/` |
| Manifests directory (M) | `artifacts/upgrade_v1/data_manifest/authoritative_20260910/` |
| Folds directory (F) | `artifacts/upgrade_v1/folds/authoritative_20260910/` |

P contains `DOWNLOAD_RECEIPT.csv/json`, `DATA_QUALITY_RECEIPT.json`, `COLUMN_CONTRACT.csv`, `COMMON_COVERAGE.md`, `HISTORICAL_VS_V1_DATA_COMPARISON.md`, `HISTORICAL_PRESERVATION.json` and final `PHASE4_FINAL_RECEIPT.json`. M contains `PANEL_A_CORE_MANIFEST.csv/md` and `PANEL_B_OPTIONS_MANIFEST.csv/md`. F contains `development_fold_plan.csv` and `options_fold_plan.csv`.

Panel A SHA256: `6272bdfa13104f898262abdcbe6851adc5b1b58007071304f99452dc3c06fcea`.

Panel A manifest CSV SHA256: `a45c9a6ebec55a0dc6e171c6b1fe9e9b7658fad7287c3bb20a9b367f7ffc7538`.

**Superseded candidate:** the initial root `data/v1_processed/panel_a_core.parquet` used a next-observation-session lag for USD, before the H.10 weekly publication issue was identified. It and its root manifests/receipts/folds are preserved, but are not approved. Sidecars `PHASE4_CANDIDATE_SUPERSESSION.json` and `panel_a_core.parquet.superseded.json` identify the replacement. `load_panel` rejects that candidate; `load_active_panel` verifies both active panel and manifest hashes. Use the versioned paths above, not the older root candidate's READY labels.

## Sources, dates and raw hashes

Explicit request bounds are **2015-01-01 inclusive, 2026-01-01 exclusive**. No current-date cutoff or provider substitution. Requests version 2.32.3 was used directly; yfinance defaults were not used. Every receipt preserves request parameters, retrieval UTC, URL, HTTP status/ETag/Last-Modified where returned, byte length, schema, raw and requested coverage and SHA256. Failed sandbox attempt 1 receipts are retained separately; attempt 2 succeeded against the same approved providers.

| Series | Provider / purpose | Requested-window rows | First / last observation | Raw SHA256 |
|---|---|---:|---|---|
| SPY | Yahoo; tradable | 2766 | 2015-01-02 / 2025-12-31 | `223e9cb8c6b0a249a7d0f02614ff040c14cf98672e3629fd7cf33e762d77a780` |
| SH | Yahoo; tradable | 2766 | same | `aadee27aaff9d5fec260670dedad9f06f6ee07e6c322c7c7c224933d563c34eb` |
| TLT | Yahoo; tradable | 2766 | same | `f5321668ad44ff7a863abdc0cb0dcdca3b82eba2eea189363a23efdcb53ef86f` |
| HYG | Yahoo; credit context | 2766 | same | `651b0199b45f375d7b73e1fac79fd016a7c104ee702bfb05cab2d40054a8db2a` |
| LQD | Yahoo; credit context | 2766 | same | `40de7cf12ce1dab1d0948cb3afd27176a95639dfde170e1795ac0b503a7d1f0d` |
| EMB | Yahoo; credit context | 2766 | same | `27018f70b5231b204d38c183172a1fa64602bc3ace1dddd20f18293a93a309d3` |
| VIX | Official CBOE; volatility | 2793 | same | `f0ad5e46d3acaf713d419e2c4ac32f1c2f98d64779d1d07108cd8666cc99e1f7` |
| DGS2 | FRED; two-year Treasury yield | 2869, including missing releases | same | `61edc71fce8934dbc85901720d28463159c86d2c1eb3ab7c4a439b715ee861e0` |
| DGS10 | FRED; ten-year Treasury yield | 2869, including missing releases | same | `c6859a35c3fd817c9b882f6098726d9485b569b065855350ead9240d1203ccc5` |
| DTWEXBGS | FRED; nominal Broad U.S. Dollar Index, **not DXY** | 2869, including missing releases | same | `7daa240ad66bf9ece84e9bf2dcb491e1d26c7c3b7927c1d120b9fd552fd47ad9` |

Yahoo raw bodies are `yahoo/<symbol>/response.json`; CBOE is `cboe/VIX/response.csv`; FRED is `fred/<series>/response.csv`. Each has its own receipt. Yahoo chart URL is `https://query1.finance.yahoo.com/v8/finance/chart/<symbol>` with period1=1420070400, period2=1767225600, interval=1d, events=div,splits,capitalGains, includeAdjustedClose=true, includePrePost=false.

Official [CBOE VIX history](https://www.cboe.com/tradable_products/vix/vix_historical_data) supplies `https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv`. The response contains history outside the requested interval; its exact full bytes are preserved, while processed observations are strictly bounded. Yahoo metadata can also refer to the retrieval date; that metadata is not a feature.

FRED URLs use `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<series>&cosd=2015-01-01&coed=2025-12-31`. Series definitions: [DGS2](https://fred.stlouisfed.org/series/DGS2), [DGS10](https://fred.stlouisfed.org/series/DGS10), [DTWEXBGS](https://fred.stlouisfed.org/series/DTWEXBGS). Yield spread is derived as aligned DGS10 minus aligned DGS2 in percentage points; no redundant spread download.

## Adjustment and corporate actions

The exact provider-returned OHLC, adjusted Close, Volume, dividend, split and capital-gain fields remain unchanged in raw HTTP bodies and are separately retained as audit columns. “Raw” here means provider-returned; it does not assert that Yahoo's historical quotes are unadjusted for every past split.

Research factor = AdjClose / Close. Research Open/High/Low/Close = corresponding provider field times that factor; Volume is unchanged. `Close_SPY`, `Close_SH`, `Close_TLT` all use adjusted Close for the same next-session-close total-return approximation. Credit returns use the same adjustment convention. No asset mixes raw-close returns with another asset's adjusted-close returns. This retains the Phase 3 delayed execution/canonical ledger; it is not a share/corporate-action cashflow simulator.

All ETF prices and factors pass finite/positive checks, nonnegative volume, OHLC inequalities, monotonic unique dates and exact SPY session alignment. Actions in the requested snapshot: SPY 44 dividends/0 splits; SH 24/2; TLT 132/0; HYG 132/0; LQD 132/0; EMB 133/0. Full dates/amounts/ratios are in P/DATA_QUALITY_RECEIPT.json. Development-only adjusted-price discontinuity screen (absolute daily move >25%) flags no observations; this is a threshold screen, not proof against all vendor errors. No manual corrections and no 2025 return diagnostics.

## Availability and missing values

The causal contract remains information available after close t -> frozen target -> execution at close t+1 -> exposure afterward. Technical and relation features use only adjusted bars through t. Yahoo timestamps are interpreted in exchange time, normalized to observed session dates. Date-only context timestamps are **modeled**, not claimed verified historical ingestion times.

- HYG/LQD/EMB returns, CBOE VIX and DGS2/DGS10: usable one actual SPY session after observation; a non-session observation is handled conservatively after the next SPY session plus lag.
- **DTWEXBGS exception:** H.10 releases daily observations for the previous business week on Monday at 16:15 Eastern, or the following business day for federal holidays. Model that weekly publication date, then add one actual SPY session strictly after publication. Retain the latest observation in each modeled release. This avoids mistaking daily observation frequency for daily availability. The [Federal Reserve H.10 policy](https://www.federalreserve.gov/releases/h10/default.htm) was captured as `fed/H10_POLICY/response.html`, SHA256 `6acbad52399db2831b3abafe7ac0b5fd547ac6b0cd0442c35f4e30279c883a92`.
- Only backward as-of joins against already available releases; maximum carry seven calendar days from modeled availability. FRED missing markers are absent observations, never zeros. No bfill, future interpolation or execution-price filling.
- Carry age is measured from usable release time, not observation date; H.10 observation age is intentionally longer because it is released weekly. Holiday scheduling uses pandas USFederalHolidayCalendar, with explicit limitations for unmodeled exceptional historical release delays.
- `COLUMN_CONTRACT.csv` records every column's source, transformation, lag, fill policy, maximum staleness and group. Raw/audit and availability columns are not automatically model features; use the 63 selected `feature_cols` in panel metadata.

On the 2766 SPY sessions, all ETF price inputs and VIX have no missing values. DGS2 and DGS10 each have 20 missing observations (0.7231%); DTWEXBGS has 37 (1.3377%). Their raw-row missing counts, percentages and longest runs are also recorded in QA. Leading 60 sessions are feature warmup and excluded. No internal selected-feature gaps remain; a future rebuild with internal gaps fails instead of silently dropping or filling prices.

FRED data are a latest-retrieval snapshot, **not ALFRED historical vintages**. Publication lags reduce timestamp leakage but do not prove historical revision correctness. Yahoo adjusted histories likewise reflect the retrieval vintage, potentially including later corporate-action adjustments. This is a reproducible fixed-snapshot daily research dataset with stated revision limitations, not a fully reconstructed point-in-time feed.

## Panel A and development folds

Panel A: 2706 actual SPY sessions, **2015-03-31 through 2025-12-31**, 164 columns, 63 selected features. Tradables SPY/SH/TLT; groups MARKET, TECHNICAL, CREDIT, VOLATILITY, RATES, USD, RELATIONS. Options disabled and no options source required. There are 2456 development sessions through 2024 and 250 lockbox sessions in 2025. Two complete constructions from unchanged raw inputs yielded identical parquet bytes/hash (pandas/pyarrow versions recorded in QA).

Every fold starts training at 2015-03-31; dates/counts come from actual authenticated sessions, not business-day proxies.

| Fold | Train end (n) | Validation start / end (n) | Test start / end (n) |
|---|---|---|---|
| 0 | 2018-12-31 (946) | 2019-01-02 / 2019-12-31 (252) | 2020-01-02 / 2020-12-31 (253) |
| 1 | 2019-12-31 (1198) | 2020-01-02 / 2020-12-31 (253) | 2021-01-04 / 2021-12-31 (252) |
| 2 | 2020-12-31 (1451) | 2021-01-04 / 2021-12-31 (252) | 2022-01-03 / 2022-12-30 (251) |
| 3 | 2021-12-31 (1703) | 2022-01-03 / 2022-12-30 (251) | 2023-01-03 / 2023-12-29 (250) |
| 4 | 2022-12-30 (1954) | 2023-01-03 / 2023-12-29 (250) | 2024-01-02 / 2024-12-31 (252) |

Fold ordering is strict, train_end < validation_start and validation_end < test_start. Existing fold-local scalers fit training rows only; earlier history may supply lookback but reward endpoints stay inside the scored partition. These plans supersede Phase 3 proxy fold eligibility while preserving those files.

## Final lockbox

`FINAL_LOCKBOX_2025` = 2025-01-01 through 2025-12-31 (actual first session 2025-01-02). No strategy returns, Sharpe, portfolio/model performance or baseline rankings were calculated for it. Data QA, hashing and deterministic causal feature construction are allowed; no 2025 statistic selected any feature, window, architecture, gate bounds or cost setting.

`load_active_panel()` defaults to development only and verifies the frozen panel/manifest hashes. Requesting 2025 explicitly requires `allow_lockbox=True`; the V1 environment and ledger metrics enforce this too. Scaler fitting and expert train/validation reject 2025 even when evaluation opt-in exists. 2026+ is outside primary V1. Raw file reads are not OS-restricted; the guard is a tested application contract, not an access-control boundary. The final opt-in is reserved for one final evaluation after method lock, not authorized by this phase.

## Historical input comparison

P/HISTORICAL_VS_V1_DATA_COMPARISON.md records all six ETFs on overlapping development dates only, with exact match, close differences, return differences/correlations and calendar differences. Historical adjustment provenance remains UNKNOWN; comparing new adjusted returns with old Close returns does not certify matching total-return definitions.

SPY replaces synthetic Open/High/Low and options-derived volume with authentic Yahoo bars/volume. Mean absolute Open/High/Low replacement differences are 1.40465 / 0.93476 / 1.14400 price units over 2001 overlapping observations; close maximum difference 1.61999. Historical SPY has 13 missing SPY sessions and 10 dates outside the new SPY calendar.

SH mean/max close differences are 17.72136 / 32.95009, but adjusted-return diagnostic correlation is 0.9999999998; this is consistent with differing adjusted price levels, not verified historical adjustment provenance. TLT mean/max close differences are 0.0000592 / 0.0900031, adjusted-return diagnostic correlation 0.9989088. Small close differences do not imply dividends are immaterial. The report's `historical_non_spy_sessions` counts all old dates absent from the new requested calendar, **including pre-2015 dates**, and must not be interpreted as exclusively invalid trading dates. Historical evidence remains unchanged.

## Panel B — secondary options evidence only

`PANEL_B_STATUS=OPTIONS_PANEL_PROVENANCE_INCOMPLETE`.
Existing `data/external/spy_eod_total.csv` SHA256 `245841a96854a037ff640266768e9046ae5bc0d28472859461d47ee93024ee7e` was read completely in chunks: **7,796,703 rows; 2261 observed dates; 2015-01-02 through 2023-12-29**. Thus some 2023 raw data exist, despite older cached features ending earlier. Full schema, file size and timestamp/missing-value audit are in `artifacts/upgrade_v1/data_provenance/OPTIONS_SOURCE_AUDIT.json/md`.

QUOTE_UNIXTIME and QUOTE_READTIME agree in America/New_York (zero mismatches). Strike, expiry, underlying price, call/put bid/ask, IV, Greeks and volume fields exist. Underlying ticker is inferred from filename, not an explicit symbol field. Vendor, license and actual delivery provenance remain unverified. No open-interest field exists; quote size is not open interest.

| Feature | Classification / restriction |
|---|---|
| Volume put/call and ATM put/call | PARTIALLY_SUPPORTED: schema exists, but source/delivery provenance and precise causal reconstruction require approval. |
| IV skew | PARTIALLY_SUPPORTED: IV/strike schema exists; old chunk-aggregation defect requires a separately tested version before reuse. |
| Open-interest features | UNSUPPORTED_SCHEMA. |
| Short-interest/vintage-sensitive composites | UNSUPPORTED_PROVENANCE. |

No verified comparable licensed option chain through 2025 was found in repository data or matching files in the user's Downloads/Documents/Desktop. This is a scoped search, not a claim about every possible external holding. `OPTIONS_2023_2025_STATUS=LICENSED_DATA_NOT_AVAILABLE` denotes unavailable verified full extension, not absence of all 2023 rows. No paid data purchased/downloaded, no substitute proxy, no fabricated rows.

Approved Panel B common start/end: **none pending provenance**. No processed Panel B is created; its manifest records the block and F/options_fold_plan.csv has a header with zero approved folds. Once legitimate provenance is established, construct a separate causal common panel and matched G5/G6 folds. It must not select the main gate architecture after Panel A selection. Panel A is primary G0-G5 evidence; Panel B is secondary matched G5 versus G6 evidence over its own verified coverage. Neither panel has produced new performance results in Phase 4.

## Reproduction and validation

Run from the repository root. Existing immutable destination paths cannot be overwritten; choose a new suffix when redownloading or rebuilding. A fresh download may differ because providers revise data; exact reproduction uses the frozen raw bytes and recorded dependency versions.

```powershell
python -m scripts.fetch_v1_research_data --start 2015-01-01 --end 2026-01-01 --output data/v1_external_raw/REPRO_NEW --source all --receipts artifacts/upgrade_v1/data_provenance/REPRO_NEW_download
python -m scripts.audit_v1_existing_options --input data/external/spy_eod_total.csv --output artifacts/upgrade_v1/data_provenance
python -m scripts.build_v1_research_panels --raw data/v1_external_raw/phase4_2015_2025_attempt2 --processed data/v1_processed/REPRO_NEW --provenance artifacts/upgrade_v1/data_provenance/REPRO_NEW --manifests artifacts/upgrade_v1/data_manifest/REPRO_NEW --folds artifacts/upgrade_v1/folds/REPRO_NEW
python -m unittest discover -s tests/v1 -t . -v
```

The options audit's existing outputs may be reused only when identical; choose a new audit output directory for changed evidence and explicitly review the builder's source-audit reference before approving a new version. The build command does not silently switch the active pointer. Freeze/review new hashes before changing ACTIVE_DATASET.json.

Validation: **33/33 tests passed**, including eight acquisition/panel/lockbox tests and 25 existing V1 tests. Source naming/dates, raw immutability/hash, adjustment, no synthetic prices, no backward fill, H.10 publication/holiday delay, deterministic bytes, future perturbation, active hash rejection, fold ordering, scaler isolation, default lockbox rejection and offline historical replay are covered. Initial test-only issues (parquet index frequency metadata and a test's abbreviated fold-field name) were corrected; final suite passed. Ordered Phase 3 regression also passed at `artifacts/upgrade_v1/validation/ordered_f03333db091f491d840d6c6227088629/VALIDATION.json`.

All requested data-quality statuses pass; `LOCKBOX_GUARD_ACTIVE=PASS_UNIT_TESTED`. Limitations remain: retrieval-vintage revisions, modeled release schedule, provider adjustment semantics, daily-close fill approximation, local-only raw retention, unavailable options provenance and no empirical claim that an unimplemented MetaGate improves outcomes. The Phase 4 data gate permits **GO_FOR_METAGATE_IMPLEMENTATION**, not full experiments or final lockbox evaluation.
