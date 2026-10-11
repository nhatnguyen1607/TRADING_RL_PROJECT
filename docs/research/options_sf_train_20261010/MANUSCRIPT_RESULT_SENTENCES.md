# Suggested wording, after completed verification

For a separate new-experiment paragraph/table (NOT historical Table2):

?We trained five expert types from scratch across five random seeds using the same self-financing cash/holdings ledger for training, validation and evaluation. On the previously used 2020 development folds, PositiveEvidence15 improved mean terminal wealth relative to Fixed50/50 by USD 23.86, but failed its preregistered cost constraint: mean fees of USD 58.27 exceeded the freshly recomputed MetaCap0.15 incumbent's USD 55.33. On the previously inspected 2021?2022 window, PositiveEvidence15 achieved mean terminal wealth USD 9010.43 and Sharpe -1.131, versus USD 9059.95 and -1.071 for Fixed50/50. The registered verdict was NO_CANDIDATE.?

Add to limitations: ?Both evaluation periods had been used in development; these results do not provide independent confirmation. Options availability follows an explicit prior-session assumption because vendor delivery/revision timestamps remain unknown. Five training seeds do not constitute five independent market histories.?

Describe the new method separately: cash plus marked holdings defines equity; orders target post-fee fractions, and fees are charged on actual risky trades from drifted execution-price holdings. Private expert account states and past-only gate scores are regenerated chronologically. Do not retroactively attribute this ledger, these checkpoints or these numbers to the historical Table2 pipeline.

Abstract/Conclusion: do not claim the new gate passed its registered acceptance rule or established robust independent superiority. Keep the negative result. Methodology/Experimental Setup: distinguish fresh training from the October8 frozen-checkpoint and frozen-target replays, and identify validation selection, assumed availability and the reused-period limitation. No Word file has been modified.
