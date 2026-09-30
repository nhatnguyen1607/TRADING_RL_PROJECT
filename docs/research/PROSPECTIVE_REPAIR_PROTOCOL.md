# CORE48_REPAIR_20260929 — prospective implementation, exploratory evaluation

Starting commit:859ea40b5e37bfc845617bdb766eb7a2b2fbc9e7.
Original research commit:40da5866d145765e2d21c0c2dbfde036a1bc9fff, immutable.

This is a newly specified protocol, not recovery of the historical run and not
untouched out-of-sample evidence. No 2025 observations or strategy metrics are used.
The user explicitly authorizes removal of unverified features and new experiments.

## Classification and reuse

| Component | Classification | Change |
|---|---|---|
| Authentic source parsing/adjustment, trailing technical features | EXISTS_AND_VERIFIED | Rebuild a separate 48-feature panel from frozen raw responses |
| FoldScaler, next-close environment, canonical accounting | EXISTS_AND_VERIFIED | Reuse with new manifests, splits and fresh checkpoints |
| DQN and online TD AC, SAC, categorical PPO | EXISTS_BUT_PARTIAL | Add isolated orchestrator and causal SAC/PPO adapters; preserve all legacy code |
| Availability alignment | EXISTS_BUT_PARTIAL | Enforce explicit timezone/availability contracts and reject unknown publication |
| Options builder | EXISTS_BUT_PARTIAL | Replace mean-of-chunk-means with sum/count in a new module; keep quote/receipt clocks |
| Paired statistics | EXISTS_AND_VERIFIED | Reuse shared-date block bootstrap; five training seeds are not five market paths |

## Locked design before any prospective outcome

Experiment:CORE48_REPAIR_20260929. Sources: saved, hashed authentic Yahoo
SPY/SH/TLT responses under data/v1_external_raw/phase4_2015_2025_attempt2.
Use only 2015-01-01 through 2022-12-29. Adjust OHLC by AdjClose/Close; leave
provider volume unchanged. Retrieval-vintage/revision limitations remain explicit.
No options-derived OHLC; no price forward fill. Identical asset calendars required.
Keep 16 trailing features per asset (48 total), same order as technical_features;
account state adds cash plus SPY/SH/TLT weights: (30,52). No VIX proxy or backfill.
VIX, macro, credit, options and short-interest inputs are excluded from this experiment.
Their hashes/provenance and exclusion reasons remain in the source manifest.

Availability ASSUMPTION: daily price/volume aggregates are usable by 23:00 New York
on their session date, decision at23:30; this is a published simulation assumption,
not recovered vendor delivery. State for execution session i ends at i-1. Execution
is the next observed session's provider closing price; intraday execution timestamp,
auction liquidity and early-close time are UNKNOWN. Record the session-close event
and date explicitly rather than invent a precise fill timestamp. No extra feature
shift. Freeze the panel after causal warmup; reject internal holes, duplicate dates,
weekend sessions and missing/nonfinite execution prices.

Train: first eligible 2015 observation through2019-12-31. Validation:2020-01-02
through2021-07-27. Exploratory test:2021-07-28 through2022-12-29 (360 observed
sessions if the raw source calendar agrees). Scaler fits training features only.
Lookback30 fixed without a search. Validation checkpoint criterion: maximum canonical
Sharpe, earliest epoch wins ties. No patience stopping and no test selection.

Seeds:11,22,33,44,55. Train fresh DQN, AC_TD and SAC for each. Fixed50_50 and
HistoricalAdaptiveCore use the matching DQN/AC_TD pair. No result reuse from V1/Gen1–4.
All three models use the SAME 8-template library, risky cap.70, per-asset delta.08,
initial10000, cost.001, canonical next-close ledger and reward. This equalized cap
differs from historical AC.60 and is part of the new experiment name.

Budget:20 complete training episodes per expert, fixed before outcomes; validate
each episode, restore best. This resource-bounded prospective comparison is not
a claim of convergence or equivalent compute to historical100/120-episode fits.
No teacher pretraining in CORE48; AC is online TD, not PPO. PPO/teacher support
is tested separately and never mislabeled as the historical options branch.
DQN/AC: existing GRU1x64 and64-wide heads, AdamW lr3e-4 weight_decay1e-4,
gamma.995. DQN replay20000/batch64/update every4/tau.01/epsilon1->.03 decay.985.
AC update every4; inherited TD critic, entropy.002, imitation disabled.
SAC: categorical actor, twin dueling Q, replay50000/batch128, alpha.05,
tau.01, one optimizer step per transition after warmup. No hyperparameter search.

All15 training runs and validation selections must finish and be hashed before a
global EVALUATION_LOCK is written. Test evaluation requires that lock and checks
all model/scaler/data/config/seed hashes. No adaptive retry based on performance.
Technical failures retain failed attempts and require explicit receipts.

Fixed blend=.5 prespecified comparator. AdaptiveCore reuses prior20 observations,
Sharpe-1.5*abs(MDD)-.35*turnover, T1, AC clamp[.25,.75], warmup5. This is not
Meta+Options. Future outer options adapter: beta clamp[0,.15], final asset delta.05,
prior completed canonical returns only; inner options hedge is a separate field.
Unknown options/short-interest availability fails closed; no automatic one-day cure.
Options builder follow-up: retain source_available_at separately; rolling-panel
available_at is max of all20 required daily receipts, missing if any receipt is
unknown. Warmup/nonfinite rows are ineligible. This assumes negligible processing
latency after complete feeds arrive; it does not reconstruct actual historical panel
completion. Repeated release timestamps remain ambiguous and as-of joining rejects
them until an explicit version/aggregation rule is supplied. This changes only the
disabled options adapter and not the frozen CORE48 training/data/configuration.

Metrics from one equity-consistent ledger: final wealth, Sharpe, historical-convention
Sortino (std of negative returns), MDD including initial capital, mean L1 turnover.
Mean and sample std(ddof1) across seeds. Paired exploratory adaptive-minus-fixed:
moving blocks20 sessions,2000 replicates, RNG11, same sampled dates across all seeds.
Percentile95% CIs conditional on the observed path/policies; no selection correction.

All outputs live under a fresh artifacts/prospective_repair namespace. Research
training requires committed clean source and a passing software receipt. Historical
373 matching paths and previous audit artifacts are verified before and after.
