# Proposed experiment: MarginalSleeveEvidence15

Status: SPEC_ONLY_NOT_IMPLEMENTED_NOT_RUN. Exactly one proposed mechanism, no grid or fitted gate parameters. INDEPENDENT_TEST_BLOCKED. Written after already-seen development diagnostics; it is not an independent, outcome-blind method discovery. Further implementation/evaluation requires a separate authorized turn and a code/config/test lock before any candidate performance is opened. This turn neither trains nor evaluates this proposal.

## Mechanistic hypothesis and existing work

The current Meta score compares the standalone Fixed and Options private portfolios, then truncates a softmax probability to0.15. That compares the full Options book's Sharpe/MDD/turnover with Fixed, although the executable outer overlay is a small, smoothed sleeve with different incremental returns and fees. Constant15 already provides the relevant executable capped sleeve control. The proposed change is to estimate evidence from PAIRED NET RETURNS of Constant15 versus Fixed, not absolute full-branch scores. Hypothesis: matching the scored instrument to the actual capped sleeve reduces score/implementation mismatch. This is a falsifiable hypothesis, not evidence of better performance or additional information in raw options features.

Search classification NEW_AND_JUSTIFIED_PROPOSAL: existing options_v2.py uses gross branch utility and cost-preview horizons; PositiveEvidence15 uses a tanh of absolute rolling-score difference plus incremental fee hurdle; outer no-trade retains units. The proposal uses paired realized net evidence of an independently maintained Constant15 shadow book versus Fixed; it does not freeze units or inherit no-trade's fee/benefit threshold. It is not claimed novel to finance broadly. No feature or large architecture is introduced.

## Exact rule — one configuration

Maintain independent causal self-financing shadow books for Fixed50_50, OptionsEnsemble and Constant15. Their five experts use the exact25 frozen NEW self-financing checkpoints and their original private-account feedback. Constant15 is the existing0.85 Fixed proposal +0.15 Options proposal with its own smoothing and book. Shadow books have the same prices, fees and execution schedule, and never receive feedback from the candidate outer book.

At decision d, use ONLY completed shadow-book intervals ending on/before the known decision close, before the next-close fill. For up to20 such intervals, let z_k = r_net(Constant15,k) - r_net(Fixed,k). Let n be the number of completed intervals since fold reset.

- n<5: beta_d=0.15, matching existing Meta warmup. No extra warmup horizon is searched.
- n>=5: m=mean(z), a=mean(abs(z)); if a<=1e-12 set beta_d=0; otherwise beta_d=0.15*clip(m/a,0,1).
- Window20, minimum5 and cap0.15 reuse the locked protocol.1e-12 is numerical zero tolerance. No temperature, fitted coefficient, confidence cutoff, fee multiplier or horizon grid exists. The bounded signed-to-absolute mean ratio expresses consistency of marginal net gains; its limitations under serial dependence/noise are explicit.
- Form raw target (1-beta_d)*Fixed_proposal_d+beta_d*Options_proposal_d. Apply existing decrease-first smoothing relative to candidate holdings marked at decision-known prices, risky cap0.70 and per-asset delta0.05. Submit a target every nonterminal session. NO HOLD/no-trade rule, no conditional beta revision at execution, no cap scan.
- Fill at the same following observed close, compute actual drifted pretrade holdings and exact post-fee target sizing with0.10% gross risky notional fee. Cash/units/equity conservation and terminal cancellation are unchanged. Use logged net equity for every score/metric. Net shadow returns include their realized fees; no subtraction of an additional ad hoc fee penalty in z.

Potential failure: net shadow advantage may reflect exposure/wealth scaling, not predictive information; the ratio may be noisy and switch beta, increasing cost. Thus the existing cost gate is a veto. Similarity to earlier positive-evidence approaches is acknowledged; the only testable delta is the matched executable sleeve reference and bounded paired-net statistic. Do not add fixes if it fails.

## Baselines, splits, seeds and data lock

Mandatory same-panel comparators: Fixed50_50 (primary), MetaCap0.15 (cost incumbent), Constant15 (marginal-information control), OptionsEnsemble. Outer no-trade remains a rejected historical diagnostic; it is not revived. Seeds11/22/33/44/55; each ensemble uses only its seed's checkpoint pair.

No expert retraining or checkpoint reselection is planned. Frozen experts were trained on2015-03-31–2019-12-31 (1198 rows,1168 transitions with L30) and selected by maximum net validation Sharpe, earliest tie, over2020-01-02–2021-07-27. Scaler StandardScaler fits1198 train rows only, through2019-12-31; never refit for validation/replay. Reuse exact saved scaler, feature order48 core /51 options +4 account channels,8 SPY/SH/TLT templates, L30, architecture, weights and ledger. Bind registry/scaler/data/timeline/config hashes in INPUT_LOCK.json before implementation. No fitting to2020 or evaluation data.

If separately authorized, the first and only development evaluation is fold0 execution2020-01-02–2020-06-30 (125 sessions), fold1 execution2020-07-01–2020-12-31 (128), each reset10000 USD; identical price/calendar/terminal rule for all methods. These folds have repeatedly informed development AND expert checkpoint selection, so the experiment must be labelled EXPLORATORY/REUSED_DEVELOPMENT, not OOF or independent validation. No training/selection split is silently reassigned.

Availability remains ASSUMED: original quote clock retained, strictly prior-session options, assumed23:00 America/New_York completion, next observed SPY session00:00 eligibility,23:30 decision, following-close execution, maximum quote age7 calendar days; exclusions/backward-only fill unchanged. No short-interest/VIX feature additions, options-derived fake OHLC or future fill. Actual delivery/revision is UNKNOWN; adjusted Yahoo prices are retrieval-vintage, not historical revision snapshots.

## Primary endpoint and unchanged stopping gate

Primary endpoint: terminal NET wealth, equal-seed mean assessed separately in each fold; descriptive overall result averages folds within seed then reports mean +/- sample SD(ddof1). All original gates are conjunctive with tolerance1e-12:

1. EACH fold: mean candidate wealth > mean Fixed +1e-12.
2. EACH fold: mean net Sharpe >= mean Fixed -1e-12.
3. EACH fold: mean signed MDD >= mean Fixed -1e-12.
4. Equal-fold/equal-seed mean dollar cost <= mean Fixed +1e-12 AND <= mean MetaCap0.15 +1e-12, computed from that exact run. No old USD threshold.

Any failure => NO_CANDIDATE and STOP. No new ratio mapping, window, cap, threshold, seed selection or2021–2022 candidate run. Passing => DEVELOPMENT_CANDIDATE_ONLY, not superiority. Report secondary paired contrasts versus Constant15 and Meta even if unfavourable; passing the original gate does not establish incremental raw-options information. Do not replace a failed guard with a secondary result.

Report all fold/seed metrics: net wealth, Sharpe, Sortino, signed MDD, mean/sum turnover, total cost, beta and actual orders. Conditional paired day moving-block bootstrap: shared day indices across policies/seeds per fold; blocks10/20/40,2000 repetitions, RNG11, percentile95% intervals. No seed independence claim, no selection correction claim, no significance claim from a favourable interval alone.

## Required implementation checks and independent-test condition

Before any future candidate output: code/spec hash lock and clean Git receipt; all25 checkpoint hashes/seed identities; train-only scaler and features; no future quote/available_at; prefix invariance; z only from completed paired intervals; window20/min5/zero denominator/beta bounds; same-day action versus next held-return alignment; smoothing/cap/delta; drifted holding fees/cash conservation; matching calendars; terminal rule; exact incumbent replay; deterministic seed/replay; unchanged original gate adapter. These are future acceptance tests, NOT implemented/passed candidate claims today.

INDEPENDENT_TEST_BLOCKED: no unused eligible options period has been established.2023 is documented model-selection data,2024 broader development,2025 prohibited. Before any independent run, obtain the source/rights/delivery/revision package and unused-period access audit described in options_notrade_closure_20261015/NEXT_STEP.md, establish exact common sessions and warmup from metadata, lock dates/code/checkpoints/endpoints, then issue a one-opening receipt. This specification does not invent an independent split or authorize data acquisition. If timing remains assumed, label the new test accordingly; never call it historical PIT certification. No Word/Table2 change or push.
