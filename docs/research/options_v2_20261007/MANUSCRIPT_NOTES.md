# Qualified manuscript notes; no Word edit

**Outcome:** no v2 configuration was accepted. Do not replace Table2 or describe the proposed gate as a demonstrated improvement. The historical cap experiment still retains0.15 under its original criteria.

Suggested Abstract/Conclusion wording: “A preregistered cost-preview coordination rule was evaluated on two retrospective development folds with five frozen expert seeds. Neither configuration met the acceptance criteria; mean net Sharpe declined relative to the fixed ensemble in both folds. Independent confirmation remained unavailable.”

Suggested Methodology wording: “The proposed gate selected a convex Fixed/Options allocation using up to60 prior gross-return observations, a fixed mean-variance penalty, and the exact proportional fee implied by the candidate order after portfolio smoothing. Two planning horizons,5 and 20 sessions, were registered before development outcomes. Expert checkpoints, feature scaling and execution accounting were held fixed.” This is a new v2 method, not the configuration that generated historical Table2.

Experimental Setup must disclose: train data through 2019; selected expert checkpoints had already used validation through 2021-07-27; the2020 half-year folds therefore constitute retrospective, reused development, not clean out-of-fold expert validation or historically available checkpoint selection. Each fold starts a separate USD 10,000 account; all policies share125/128 sessions, fee0.10%, risky cap 0.70, asset delta 0.05 and the canonical ledger. Report every seed and both rejected configurations, not the best seed or a pooled continuous-year wealth.

Suggested results wording: “Equal-fold mean terminal wealth was USD 10,466.31 for Fixed,10,458.71 for H=5 and 10,467.62 for H=20. Mean net Sharpe was1.11764,0.93388 and 0.94287 respectively. H=20's small positive wealth point estimate did not meet the per-fold wealth, Sharpe, drawdown and cost criteria.” These wealth values average two separately reset development accounts. Full sample SD and per-fold values are in SUMMARY.csv and PER_FOLD_SUMMARY.csv.

The moving-block intervals condition on fitted policies and reused development, use20-day blocks,2000 draws,RNG 11 and shared dates across policies/seeds within folds. They are not corrected for expert/gate selection, do not rebuild state at block joins, and do not turn five seeds into independent market histories. Neither wealth nor Sharpe differences versus Fixed establish superiority.

Data limitation wording: “Original option quote clocks were retained, but historical vendor delivery and revision records and licensing provenance were not recovered. The experiment uses explicitly assumed prior-session availability and does not certify historical point-in-time validity. No suitable unused post2023 options panel was available;2025 remained closed.”

Only propose a separately labelled exploratory/negative-ablation table containing the verified results. Do not modify Word before an author reviews this scope. The previously supplied DOCX path was not present; no Word file was opened or modified and its current checksum could not be verified.
