# Locked single sensitivity: MetaCap0.15 next-session09:35 decision

Parent676e331adfcdf3da6792089e56b6e4154fe83918. Classification NEW_AND_JUSTIFIED
clock intervention on existing, verified SF inference, not a new allocation rule.
DEVELOPMENT/EXPLORATORY; ASSUMED_AVAILABILITY; INDEPENDENT_TEST_BLOCKED.

## Intervention fixed before policy execution

Original repaired protocol: state through close(t), equity availability assumed
t23:00 NY, decision t23:30 NY, order filled close(next observed session).
Options at state(t) already use a strictly earlier quote session q<t, rolling20
on eligible quote observations, no non-SPY quote dates. This is not the old
Table2 same-row ledger. Inspecting this contract precedes choosing this intervention.

One variant ONLY: keep the same information snapshot through t; assume EOD
equity data available next observed session09:30 NY and decide09:35 NY then fill
that session's close. Options batch eligibility also moves from its declared
eligibility-session midnight to09:30, retaining the SAME original batch. No newer
quote is substituted.09:35 is a fixed operational five-minute allowance, not tuned.
No feature-value extra-session lag is introduced: next-session decision and
next-session-close fill are distinct events. This explicitly tests deferral of
decision, not delivery beyond the next session or an extra-session signal delay.

Under a deterministic policy and no intermediate observation, deferring the
computation while retaining inputs/fill implies identical actions and wealth.
Exact equivalence is the preregistered structural expectation, not evidence that
an additional feature-age shock would be harmless. Do not replace this test with
a second delay if its result is zero. No robustness/PIT/superiority claim follows.

All48 equity features are EOD functions of contemporaneous OHLCV and past rows
(technical_features plus calculate_technical_indicators); no external VIX input.
Every3 options feature is trailing Z20 with original quote clocks. Actual vendor
delivery/revision is UNKNOWN for both feeds. Original Yahoo retrieval-vintage
adjustments remain a limitation.09:30 and09:35 are assumed clocks on observed
trading-session dates, not reconstructed exchange/vendor receipt times.

Account state uses cash/units marked at last OBSERVED close(t), explicitly not
current intraday NAV; no open/intraday quote is fetched. Scores use only completed
private-book intervals through t, never the fill session's return/fee. SF ledger
marks held units at the execution close, solves post-fee sizing, and subtracts
0.10% of actual absolute drifted-holding trades. Terminal orders cancel as before.
Same8 templates, L30, cap.70, per-asset delta.05 and decrease-first smoothing.
Outer beta formula/window20/min5/temperature1/cap.15 remain unchanged.

## Missingness, calendar and compatibility preflight

Next session means the next observed common SPY/SH/TLT session, never calendar
day+1. Missing quote sessions retain the earlier batch ONLY with explicit quote
timestamp, known calendar-day age <=7 measured at the actual next-session decision.
Unknown age, future release, >7days, missing/nonfinite state or price causes
BLOCKED BEFORE policy execution; no dropping days, synthetic quote or price fill.
Non-SPY quote dates remain excluded before rolling. Export clock/age for every
panel decision, including all13 missing/10 extra-date cases through inherited
calendar evidence. The first saved panel quote may precede panel start (warmup).

Frozen inputs: artifacts/options_sf_train_20261010 panel, train-only scaler,
SPLIT and REGISTRY_LOCK. TRAIN2015-03-31..2019-12-31 (1198rows), validation
2020-01-02..2021-07-27 (395rows), original test2021-07-28..2022-12-29 (360rows).
Only the two already-seen2020 development folds are evaluated here:
2020-01-02..2020-06-30 and2020-07-01..2020-12-31,125/128 sessions, reset10000each.
No2021–2022/2023/2024/2025 policy evaluation in this study.

Verify25 checkpoint/seed identities and train-only scaler moments before run.
Checkpoint compatibility requires identical feature values/order/shape/scaler,
private account semantics, reward/ledger/fill transition. Clock is not a model
input. Thus this specified intervention does not require retraining. If that
compatibility fails, STOP preflight and document the specific incompatibility;
do not run stale checkpoints. Any necessary fresh25-fit implementation must first
retain the locked original architecture/optimizer/20episodes/teacher0/validation
selection and obtain its own preflight, never substitute failed fits.

## Comparisons, metrics, CI and stopping

Seeds11/22/33/44/55. Requery original and next-session modes separately for
DQN/online-TD AC/options DQN/options PPO; SAC checkpoint remains preserved but
is not a constituent of either requested comparator. No expert training/grid.
Derive Fixed50/50 and OptionsEnsemble then MetaCap0.15 from same-seed private
expert books. Do not read old action/beta/target logs as inference inputs. Old logs
may be read AFTER inference to verify the original comparator regression.

Primary comparisons: variant minus Fixed50/50, variant minus original MetaCap0.15.
Export per-fold/per-seed metrics, equal-fold per-seed means and sample SD(ddof1),
wealth net of fees, Sharpe, signed MDD, cost and the other canonical metrics.
Shared-day paired moving blocks10/20/40,2000 draws,RNG11,95%percentile intervals;
report each fold and equal-fold aggregate. Conditional realized-path CI, not
fresh rerun on resampled markets, independent market histories or correction
for repeated development/model selection.

No date deletion allowed. Hence matched-calendar versus full-calendar contrast
must be zero; report separately from economic timing delta. If preflight requires
dropping dates, STOP rather than silently change the sample.

Technical PASS requires timing/availability checks, exact checkpoint/state
compatibility, accounting and all5seeds/2folds complete. FAIL/BLOCKED on violation,
without substitute results. Preserve unchanged economic gate: EACHfold mean
wealth>Fixed+1e-12, Sharpe>=Fixed-1e-12, signed MDD>=Fixed-1e-12; equal-fold mean
cost<=Fixed and <=original Meta+1e-12. Report this gate separately: a technical
clock-equivalence PASS is NOT a new economic candidate or independent validation,
even if the inherited incumbent passes those comparisons. No further variant.
