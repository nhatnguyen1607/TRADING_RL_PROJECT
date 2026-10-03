# Upgrade V1 timestamp and no-lookahead policy

## Explicit assumed-options protocol (2026-10-03)

User-authorized `OPTIONS_ASSUMED_STRICT_20261003` is a separate exploratory
experiment, specified in `research/OPTIONS_ASSUMED_PROTOCOL_20261003.md` with
completed evidence in `research/options_assumed_20261003/REPORT.md`.
It does NOT claim verified historical vendor delivery or supersede CORE48's
exclusions. The original strict verified-release adapter remains unchanged.

Three SPY quote-derived z20 features only; no short-interest/credit composites.
Preserve original quote clocks; ASSUME aggregate completion at23:00 New York,
embargo until next observed SPY session00:00, decision23:30, execution following
observed SPY close event. `available_at_assumed` is explicitly an assumption.
Exclude outside-calendar quote dates before rolling; missing quotes backward
carry at most7calendar days from quote session; fail internal nonfinite gaps.
No quote/price fabrication. The new panel has1198train/395validation/360evaluation
rows, identical dates across all six primary models. Market state already ends
before execution; the extra options embargo does not shift all market features.
Wall-clock arithmetic precedes timezone localization to preserve DST cutoffs.

All25 fresh experts are locked before evaluation; the already inspected2021-2022
period remains exploratory. Vendor availability/revisions and causes of calendar
anomalies remain unverified. 2025 remains closed. StrictDeltaEnv fixes the newly
confirmed clip-then-renormalize delta violation only in the new runner; legacy
andCORE48 code/results remain unchanged. See separate defect and property tests.


## CORE48 manuscript repair supplement (2026-09-30)

CORE48_REPAIR_20260929 is separately specified in
`research/PROSPECTIVE_REPAIR_PROTOCOL.md`. It uses only authentic SPY/SH/TLT daily
bars through2022-12-29: assumed availability23:00 America/New_York, decision23:30,
next observed session close-event execution. The state already ends at the preceding
session; do not apply an additional blanket feature shift. Actual daily vendor
delivery and precise intraday close/fill times remain UNKNOWN. This supplement
does not alter the prior V1 panel, historical results or the closed2025 lockbox.

Unknown options/short-interest availability excludes these features from CORE48.
The new options builder preserves raw quote clocks and source receipt separately
from current processing time. A20-observation derived panel's earliest availability
is the maximum of ALL20 required receipts; any missing dependency makes availability
unknown. Warmup and nonfinite rows are ineligible. A receipt does not establish
actual panel-completion latency or authenticate vendor provenance by itself.
Generic as-of alignment rejects ambiguous repeated release timestamps, selects only
backward by availability, carries at most7 calendar days and rejects observation
age above10 calendar days. A new NaN release invalidates old values; never backfill.
Options overlays additionally require hashed, calendar-matched release evidence.

The CORE48 scaler fits only training rows after chronological split boundaries are
fixed. All15 fresh seed/model fits and their validation-only selected checkpoints
are hashed before evaluation opens. The2021-2022 window remains exploratory because
it was previously inspected during method development.

Version: V1 design freeze 2026-09-09, causal foundation and authoritative data implementation update 2026-09-10. Status: foundation/data implemented; trainable MetaGate pending. Governing method: Stateful Bounded Cost-Aware MetaGate. Historical identity remains `40da5866d145765e2d21c0c2dbfde036a1bc9fff`.

Phase 4 implementation addendum (D036-D039): use the active authenticated Panel A specified in `docs/research/V1_DATASET_AND_PROVENANCE.md`. All six Yahoo ETF research bars use AdjClose/Close adjustment consistently; raw provider fields remain immutable. Tradable features use completed bars through t and still execute at the next close. Daily credit/VIX/rate context uses modeled next-SPY-session availability, with seven-calendar-day maximum carry from usable release. No price fill or future fill.

DTWEXBGS is **Broad U.S. Dollar Index, not DXY**. Its daily observation frequency is not daily publication: model the official H.10 previous-week release on Monday 16:15 Eastern (federal holiday -> next business day), then add one SPY session strictly after publication. The frozen Fed policy HTML and its hash are in the Phase 4 receipts. This stricter rule supersedes a generic one-session-after-observation assumption for this series. Exceptional historical release delays and retrieval-vintage revisions remain limitations; modeled availability is not verified ingestion time or a point-in-time revision archive.

`FINAL_LOCKBOX_2025` is excluded by default from development loaders, environments and strategy metrics. Explicit final-evaluation opt-in is required; scaler/expert fitting rejects 2025 even with evaluation opt-in. No model or portfolio performance on 2025 is authorized during development. The primary dataset excludes 2026. Tests cover guards and H.10 holiday timing. Earlier specification sections retain their governing event-order semantics; the active dataset and column-level contract resolve actual input availability.

This policy applies to NEW experiments, including re-evaluated baseline algorithms under the new protocol. Frozen legacy results retain their original semantics. Any change to this contract requires a decision-log entry and versioned config before test evaluation.

## 1. Observation cutoff

Use an ordered, unique shared trading-session calendar. Let t label a session, C_t its verified tradable close, and cutoff_t the recorded after-close snapshot used for a decision. State_t contains only observations with available_at<=cutoff_t. Market rows may extend through t only after their close has actually become available. No date is a substitute for a publication timestamp.

Keep event/reference_date, available_at, decision_cutoff, order_id, execution_date, return_start/end and reward_available_at distinct. Use timezone-aware timestamps, source timezone and trading calendar; convert to a common timezone for comparisons. A raw date-only file does not prove intraday availability. If real ingestion timestamps are unavailable, record explicit modeled availability assumptions; do not label them verified historical publication times.

Account features are the known post-event account state at cutoff_t; never mark them with C_(t+1). Pending orders and their execution timestamps are logged. Input schemas identify tickers and columns by name, not silently by guessed positions.

## 2. Feature availability

Trailing technical features through t are computed from the chronological prefix only. Returns/momentum require past and current verified close; daily high/low/volume require the day's completed bar. EWM carries past recursion; rolling covariance includes no later observations. All estimated preprocessing parameters follow section11.

Each derived feature's available_at is at least the maximum availability of its inputs. A composite cannot become available before its last required component. Missing optional components require a predeclared mask/composition policy; never silently change the primary feature definition by skipping unavailable components. No artificial early timestamp for a delayed release or revised value.

## 3. Action timestamp

After cutoff_t, experts emit target portfolios and the gate emits alpha_t for an order scheduled for the next session's close. Parameters are frozen during validation/test; rolling context updates only from completed observations. The order may not be recomputed using session t+1 information before filling. All expert and gate state inputs must pass the same cutoff guard.

## 4. Rebalance timestamp assumption

**NEXT_SESSION_CLOSE**, not same-close execution after seeing that close. Target chosen after close t executes at close t+1, using an explicitly labeled daily closing-price fill approximation. This avoids inventing intraday or next-open prices; the recovered SPY fallback Open is synthetic and cannot justify an open-fill protocol. Realistic auction fills/spread/market impact are not claimed.

Order submission is assumed early enough for the next closing event. Missing executable price blocks that event/run; forward-filled prices are not allowed as fills. Any changed timing convention requires its own version/decision and paired baseline reruns. Feature lag and execution delay are separate controls and must both be logged.

## 5. Return interval and delayed action effect

Let h_t be the already executed risky-asset weights after close t, and q_t the newly selected target after cutoff_t, scheduled for close t+1. Until that close, h_t earns the C_t->C_(t+1) movement. At close t+1, q_t is executed and becomes h_(t+1). Its first price exposure is C_(t+1)->C_(t+2).

Therefore q_t MUST NOT be multiplied by C_(t+1)/C_t-1 to invent immediate exposure. This protocol deliberately retains an execution delay. It differs from a same-close target-return backtest. Algorithms must evaluate the full chronological sequence so changing q_t affects its cost at t+1 and its exposure afterward.

## 6. Reward interval and canonical accounting

V_t denotes logged equity after the closing rebalance at t. In the baseline-compatible target-weight simulator:

`g_(t+1) = sum_a h_(t,a) * (C_(t+1,a)/C_(t,a)-1)`

`turnover_t = sum_a abs(q_(t,a)-h_(t,a))`

`cost_fraction_t = fee_rate * turnover_t + declared_optional_scenario_fraction_t`

`V_(t+1) = V_t * (1+g_(t+1)) * (1-cost_fraction_t)`

`r_net_(t+1) = V_(t+1)/V_t-1 = (1+g_(t+1))*(1-cost_fraction_t)-1`.

Cost is charged once at the scheduled closing transition; the target then becomes h_(t+1). Every cost term must declare its units/base notional. Validate finite prices/returns and 0<=cost<1; do not silently clamp an invalid configuration into a plausible result. Cash has residual weight1-sum(risky weights), zero modeled yield; no leverage or new cash coordinate. Shared allocation caps/template semantics and execution-side constraints apply to every method.

This convention inherits the historical stored-target/L1 turnover approximation, not a calibrated drifting-share execution ledger. Do not silently introduce drift rebalancing, different short semantics or a different turnover definition under the name of an accounting fix. A share-ledger extension would require a separate documented delta and matched comparisons.

Reward emitted after close t+1 can use r_net_(t+1) and trailing realized risk. It contains h_t's waiting-period return and q_t's transition cost; q_t's market benefit arrives in a later reward. This is a delayed-control process. Gate training must unroll sequentially; a row-independent loss that credits q_t with the earlier waiting return is forbidden. State/action/result timestamps must make this distinction reviewable.

`LEGACY_ACCOUNTING`: preserve archived offline g-c return and multiplicative equity, legacy training rewards and their saved results. `UPGRADE_V1_CANONICAL_ACCOUNTING`: all NEW return-based metrics, objectives, expert context and confidence intervals derive from the exact same r_net/equity ledger, never additive g-c. Re-evaluating a historical algorithm under this policy creates a new labeled protocol result, not a replacement historical number.

Initialize V=10000 and h=all cash before the first eligible order. Include initial capital and entry cost in metrics. At end of a scored segment, use a declared liquidation-free mark-to-market convention and do not execute a new order with no eligible exposure horizon. Log pending/cancelled orders; no unobserved terminal return is imputed. Train/validation/test transition endpoints, not just state dates, govern eligibility.

## 7. Next-state timing

After close t+1, first realize the old holdings' return, execute the previously frozen q_t and charge its cost, then construct state_(t+1) using only information available by its cutoff. Alpha_(t+1) is selected only for close t+2. Current reward/context is usable only once recorded as completed. These event-order requirements apply to experts, meta gate, options overlay and classical baselines alike.

## 8. Options lag rule

For sources with verified point-in-time available_at, require it<=cutoff_t; no extra lag is needed solely for a later date label if the timestamp is proven. For daily/EOD option-market records with unknown clock but a defensible daily delivery assumption, set modeled available_at no earlier than the next trading session's after-close cutoff. Thus at cutoff_t use date<=t-1; this order executes at close t+1. Reference-date lag, modeled delivery lag and execution lag must not be conflated.

This conservative one-session availability assumption does not prove vendor history. Sensitivity may use a longer lag under a locked design. Series with potentially longer/unknown publication or revision lag (e.g. short-interest) are excluded from primary causal features unless release/vintage evidence or a defensible upper-bound delay is recovered. Exclude downstream BondStress components that depend on them; a new masked/composition variant must be versioned and ablated, not silently substituted into legacy features.

Do not reuse same-day option aggregates before their date's close, and do not use historical final revised values as though they were available originally. Retain original clock fields in any future derived dataset. Fix chunk-aggregation defects only in a new dataset version with provenance and chunk-size-invariance tests.

## 9. Macro/VIX availability rule

Apply the same available_at contract to VIX, yields, DXY and credit context. A daily source may close after the traded asset. Unknown daily-market clock: model availability no earlier than next-session cutoff and disclose the assumption. Unknown release/vintage of non-market statistics: exclude until justified. Never interpret a date stamp as a pre-close release guarantee.

No silent substitution of realized volatility for VIX. If a realized-volatility variant is used, calculate only from verified historical closes, give it a different feature identity, and record it in matched ablations. Freeze source adjustment/corporate-action convention and dataset hashes; unrecovered historic downloads are not reconstructed evidence.

## 10. Missing-data rule

No backward fill, bidirectional interpolation, nearest-future join or future-seeded initial value. Initial unavailable features remain missing/masked or trigger a documented warmup exclusion. Forward-fill only specific economically persistent columns after their release, with per-source maximum age. Tradable execution prices are never forward-filled. Source absence is not zero volume unless documented vendor semantics justify it.

Require sorted unique timestamps and stable calendars before differences/rolling operations; explicitly set pct_change fill_method=None. Optional feature availability must not silently change which test rows are used across compared methods. Log exclusions and the common eligible calendar before evaluating models.

## 11. Scaler rule

For each outer and inner fold: TRAIN_FOLD eligible rows -> fit; VALIDATION_FOLD and TEST_FOLD -> transform only. Per-column means/variances, imputation constants learned from data, clipping quantiles, dimensionality reduction and learned encoders all obey the same fit boundary. Gate-context scalers obey it too. Persist scaler state, input schema, train row hash and maximum fit timestamp; no normalization across future batch/time rows.

Primary v1 has **no final train+validation refit by default**, which simplifies attribution. A future explicitly registered final-refit stage may fit a new scaler and model on train+validation only after hyperparameters have been locked. It must have a new identity, no test fit, and may not report the reused validation score as an independent estimate. This exception cannot retroactively legitimize historical validation-in-fit preprocessing.

## 12. Fold boundary rule

Actual folds derive from verified available dates and release histories; no invented2024-2026 data. Each has strictly ordered disjoint model-training, model-selection validation and future test periods. Prefer non-overlapping test return intervals. Validate unique dates and minimum warmup/history before starting.

Earlier partition rows may provide causal observation-only context to later partitions. They must not be scored twice or alter fit membership. A supervised/training transition may not consume an outcome beyond train_end; pending action/return delay must be purged at boundaries or explicitly masked. Report the first/last actual decision, execution and reward dates, not only requested dates.

Reset portfolio state/alpha=.5 at independent fold evaluation unless a different continuous deployment protocol is preregistered. Feature rolling history may warm from prior available data; parameter updates, optimizer state and pending training orders do not cross into validation/test. Historical completed validation observations can be past context for test, but no validation/test values enter the training scaler. Any test-time learning is outside this frozen design.

## Acceptance gates

Implement and pass tests A-L in docs/research/NO_LOOKAHEAD_AUDIT.md before training causal models. Log availability assumptions, delayed actions, original/future run identities, full-precision alpha/beta/weights and canonical equity. State LEAKAGE_AUDITED certifies completion of the audit and design, not implementation acceptance or historical leakage-free results.
