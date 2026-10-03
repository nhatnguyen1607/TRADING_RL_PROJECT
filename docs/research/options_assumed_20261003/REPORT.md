# Options assumed-availability five-seed experiment

Verdict: COMPLETE_EXPLORATORY_WITH_ASSUMPTIONS, not historical PIT certification.
Execution SHA: `c2fddeee9f735d87aef70786c6c5a05be29e5d73`. Branch: repair/options-five-seed-assumed-20261003.
Starting handoff ccd18938f99118bbfbb9386d2936634389a968a8; original historical SHA
40da5866d145765e2d21c0c2dbfde036a1bc9fff. Table2, CORE48 and373 protected files preserved.

## What completed

25 new expert fits (5 algorithms x5seeds),20 complete episodes each,teacher0;
30 table rows,40 evaluation logs including individual options experts;
all25 checkpoint and40 log replays verified; an independent selected-checkpoint
auditor also checks optimizer steps, source SHA, seed, scaler and split identities. Six primary model families share
one frozen panel, fees, calendar, split and accounting. All selected checkpoints
locked before any evaluation. Fixed blend .5 was prespecified, never searched.
45 tests passed on the execution SHA, including quote future mutation, missing/
extra calendar, DST, actual optimizer/replay/RNG resume parity, causal state,
train-only scaler, action templates, beta and canonical accounting regressions.

Strict smoothing applies decreases first, then scales only positive increments to
remaining risky capacity; both delta .05 and cap .70 are enforced at every step.
A synthetic defect probe rejected the earlier new-run clip/renormalize behavior
before evaluation. Its 7 completed fits and partials remain preserved and excluded.

Actual split: 1198 train,395 validation,
360 evaluation sessions; dates in SPLIT.json. Evaluation2021-07-28
through2022-12-29 is a previously inspected development period, hence exploratory.
The five seeds are training replicates, not five independent market histories.

## Data and timing boundary

Authentic frozen Yahoo SPY/SH/TLT; no options-derived equity bars. Retrieval-vintage
adjusted OHLC, provider volume. Three SPY quote-derived features only: volume put/
call, ATM volume put/call and mean put-IV minus mean call-IV, each z20. Baseline
experts use48 core features, options experts51; states(30,52)/(30,55) include accounts.
No short-interest, bond/credit stress composite or VIX. Historical inner .28/.24
stress hedge is DISABLED, not reproduced. This reduced-feature options intervention
has a new name and must not be presented as original Table2 architecture/results.

Vendor delivery/release remains UNKNOWN. Quote clocks are retained separately from
ASSUMED23:00 New York aggregate completion and next observed SPY session00:00
eligibility. Decisions23:30 use strictly earlier-session options, execute next
observed session close. Wall-clock fill and historical exceptional delays/revisions
remain unverified. No generic assumption is called proof of no leakage.

Calendar: 13 missing SPY quote sessions and10
extra quote dates. Exclude extras before rolling; backward carry bounded by7
calendar days; no fabricated quotes/prices. All internal rows meet the rule after
warmup. Exact date decisions in CALENDAR_DECISIONS.csv; vendor cause unresolved.
Final quote age range1-5calendar days; observed Yahoo calendar only.

## Locked method

See CONFIG_AUDIT.csv and CONFIG.json for feature order, exact8SPY/SH/TLT templates,
GRU/heads/optimizers, training budget, all seeds, fee and selection. Online-TD AC
and options categorical PPO are distinct. Validation canonical Sharpe selects
checkpoint, earliest tie. Risky cap.70, delta.05, initial10000, fee.001 common.
Outer cap.15, prior20scores, Sharpe-1.5abs(MDD)-.35turnover, softmaxT1; fewer than5
observations gives beta.15; window MDD without initial unit equity as audited.
Net-return score replaces historical gross-minus-cost convention. No evaluation tuning.

## Results: mean +/- sample std (ddof=1)

| Model | Terminal USD | Sharpe | Sortino | MDD fraction | Mean L1 turnover | Total cost USD |
|---|---:|---:|---:|---:|---:|---:|
| DQN | 9054.49 +/- 507.16 | -0.84388 +/- 0.45418 | -1.19719 +/- 0.63989 | -0.14147 +/- 0.04764 | 0.09489 +/- 0.00949 | 324.97 +/- 34.22 |
| AC | 8617.88 +/- 566.49 | -1.15415 +/- 0.25987 | -1.60079 +/- 0.46503 | -0.17675 +/- 0.05720 | 0.03039 +/- 0.02603 | 101.67 +/- 86.49 |
| SAC | 8696.09 +/- 80.40 | -1.25040 +/- 0.16526 | -1.79087 +/- 0.27635 | -0.15885 +/- 0.01192 | 0.08417 +/- 0.00887 | 283.26 +/- 30.18 |
| Fixed50_50 | 8882.84 +/- 483.95 | -1.14779 +/- 0.26630 | -1.64446 +/- 0.45124 | -0.14869 +/- 0.05063 | 0.05141 +/- 0.00610 | 175.81 +/- 20.28 |
| OptionsEnsemble | 9383.53 +/- 385.89 | -0.61125 +/- 0.43258 | -0.91668 +/- 0.62978 | -0.11485 +/- 0.03937 | 0.05026 +/- 0.00853 | 176.06 +/- 31.15 |
| MetaOptions | 8918.68 +/- 444.75 | -1.17618 +/- 0.29186 | -1.69611 +/- 0.44701 | -0.14356 +/- 0.04810 | 0.04824 +/- 0.00507 | 165.25 +/- 16.66 |

| MetaOptions minus fixed | Mean paired delta | Conditional 95% CI |
|---|---:|---:|
| final_wealth | 35.838094 | [-49.919785, 129.48925] |
| sharpe | -0.02839307 | [-0.12109076, 0.082112576] |
| sortino | -0.051649241 | [-0.18620938, 0.11073555] |
| max_drawdown | 0.0051313277 | [-0.0018933643, 0.011516126] |
| turnover | -0.0031660079 | [-0.0043121373, -0.002263251] |
| transaction_cost | -10.566761 | [-14.300838, -7.3386672] |

Bootstrap: paired moving20-session blocks,2000resamples,RNG11, same dates for both
policies and all seeds. Conditional fitted-policy intervals, no retraining within
bootstrap, no prior-selection correction. Do not interpret these as confirmation
on independent markets or verified historical options availability. Metrics use
canonical net equity; Sharpe/Sortino252,rf0,population dispersion; Sortino denominator
std of negative returns, degenerate0; negative MDD includes initial capital.

## Interpretation

All six model families have mean terminal wealth below USD 10,000. MetaOptions
averages USD 8,918.68 +/- 444.75 versus fixed50/50 USD 8,882.84 +/- 483.95.
The paired wealth difference is +35.84 USD, with95% conditional interval
[-49.92,129.49]; Sharpe difference is -0.02839 with interval[-0.12109,0.08211].
These intervals include zero and do not establish a wealth or Sharpe advantage.
Mean turnover decreases .003166 and total cost decreases USD10.57; their
conditional intervals are negative, but this does not imply overall investment
superiority or independent-market confirmation. No tuning follows these outcomes.

FINAL_REPORT_CHECK.json records independent repeat bootstrap from saved logs,
paired-difference verification and completed-fit-before-lock checks. All40 logs
satisfy strict delta<=.05 and risky cap<=.70 (floating tolerance1e-12), exported
in ALLOCATION_CONSTRAINTS.csv. CHECKPOINT_AUDIT.csv validates actual optimizer
steps at selected epochs, as well as seed/source/scaler/split identities.

## Runtime and recovery

Final train-only pilot wall 275.912s, one epoch per expert at seed11;
no evaluation or hyperparameter change. Per-expert seconds in PILOT_RECEIPT.json.
Research execute+evaluation+replay wall 11916.833s (198.61min), per-fit
seconds and checkpoint hashes in FIT_LINEAGE.csv. CPU, four workers, one Torch/
OMP/MKL thread per worker. Current hardware in HARDWARE.json; package gate under evidence. Older hardware receipt is reference only.
The rejected pre-evaluation research attempt ran17.546minutes and preserved7
completed fits plus partials; it is excluded from the valid runtime/results.
Earlier train-only pilots took86.175s and133.430s in separate namespaces.
An earlier pilot caught a CSV index-label integration issue; its namespace remains
preserved. The first timeline fix left panel/config/scaler/split byte-identical to its pilot;
timeline export alone changed in that first correction. A subsequent synthetic
corner case required strict smoothing and a fresh 25-fit namespace before evaluation. No evaluation outcome informed this correction; validation scores were not used to choose it.

RESUME.pt is the explicitly mutable operational checkpoint only. Selected BEST
files, epoch receipts and historical artifacts are immutable. Resume restores replay,
optimizer, counters and RNG; never selects retries based on performance.

## Manuscript scope

Keep historical Table2 unchanged; propose a separate six-row table titled
"Five-seed exploratory reduced-feature Meta+Options under assumed availability".
All six rows now come from this experiment. Never substitute CORE48 or historical
SAC numbers. Report the assumption, excluded features/inner hedge, fixed20-episode
budget, known evaluation period and conditional uncertainty in Abstract/Setup/
Results/Conclusion as applicable. No unqualified robustness, options-superiority,
untouched-OOS or historical no-leakage certification. Do not edit Word automatically.

## Rerun / artifacts

RERUN.ps1 uses fresh directories and a clean committed source. Raw sources,
checkpoints, resume files and trade logs remain under ignored data/artifacts;
ARTIFACT_MANIFEST.csv provides paths/hashes for transfer. Git stores code, CSV
summaries, manifests and receipts. Verified-delivery experiments and short-interest
features remain unavailable; this user-authorized assumed-timing experiment removes
that prerequisite only within its declared scope. See REMAINING_LIMITATIONS.csv.


Delivery commit is discoverable with:
`git log -1 --format=%H -- docs/research/options_assumed_20261003/REPORT.md`.
Execution identity remains c2fddeee9f735d87aef70786c6c5a05be29e5d73.
Reproduction of this experiment needs fresh training, not old Table2 checkpoints.
Missing historical weights/scalers still block exact historical reproduction only.
The original SPY_price_from_options.csv is preserved and is NOT an execution-price
source for this experiment. Old date join/forward-fill (utils/data_loader.py:327)
is replaced here by the explicit embargo/backward-availability rule.
