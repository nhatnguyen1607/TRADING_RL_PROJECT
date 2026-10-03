# Proposed manuscript additions; Word not edited

Keep historical Table2 unchanged. All six new rows have now been trained/evaluated
under the same new protocol, so a separate table is supported. None recovers the
historical six-model training lineage. Use the table in REPORT.md or SUMMARY_MEAN_STD.csv.

**Suggested table caption.** Five-seed exploratory evaluation of reduced-feature
Meta+Options under assumed options availability. DQN, online-TD AC, SAC, fixed
50/50, Options Ensemble and Meta+Options share360 sessions (28July2021-29December2022),
initialUSD10,000, fee0.10%, risky cap0.70 and strict per-asset delta0.05. Values are
mean +/- sample standard deviation(ddof=1). This table is separate from historicalTable2.

**Methodology.** The baseline policies receive48 trailing technical features;
options experts receive the same48 plus three SPY quote-derived z20 statistics.
Both actor-critics select discrete categorical templates. The baseline AC uses
online TD; the options AC uses categorical PPO. Teacher budget is zero, each fit
runs20 complete episodes, and maximal validation Sharpe selects the checkpoint
with earliest-tie resolution. Historical short-interest/composite features and
inner heuristic hedge coefficients are excluded. All models use strict smoothing:
clip deltas, apply decreases, then scale positive increments to available risky
capacity. Outer beta uses prior20 observations and cap0.15, with the audited score.

**Data/Experimental Setup.** We assume quote-day aggregates complete at23:00 New
York and become eligible from the next observed SPY session. A23:30 decision uses
strictly earlier-session options and executes at the following observed close.
Vendor delivery and revision timestamps remain unavailable; this is not historical
PIT certification. Non-SPY quote dates are excluded before rolling calculations;
missing quotes are carried backward with a7-calendar-day age limit. All six models
share1198train/395validation/360evaluation rows; the scaler fits train only.
The evaluation period was inspected in earlier development and remains exploratory.

**Results.** Meta+Options ended atUSD8,918.68 +/-444.75 versus fixed50/50 at
USD8,882.84 +/-483.95. The paired mean wealth difference was+35.84USD, with a
conditional95% moving-block interval[-49.92,129.49]. The Sharpe difference was
-0.02839, interval[-0.12109,0.08211]. Neither establishes an advantage. Mean cost
was10.57USD lower, but all six model families finished below initial capital on
average. Bootstrap used20-session blocks,2000draws,seed11, and identical sampled
dates across paired policies and training seeds. It conditions on fitted policies
and this one market path; it does not correct prior period selection.

**Abstract/Conclusion qualification.** A reproducible assumption-based five-seed
experiment is now available, with validated lineage and consistent accounting.
It does not establish robust options superiority or confirm the historical timing
of vendor information. Five training seeds are not five independent market histories.
Independent confirmation and authenticated vendor delivery/vintage data remain future work.
