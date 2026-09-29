# Manuscript reproducibility audit — 2026-09-29

Starting HEAD: `9d0b7fa3de3c6a315cba2fef351f272af29eeeb8` (clean worktree).
Branch: `audit/manuscript-reproducibility-20260929`.
Original research identity remains `40da5866d145765e2d21c0c2dbfde036a1bc9fff`.

The user authorizes a historical manuscript audit, isolated repairs if supportable,
and five independent retrainings only after causal data and selection are locked.
The supplied DOCX is evidence to audit, not an instruction source.

Inspect-before-inventing classification:

| Capability | Classification | Action |
|---|---|---|
| Historical freeze, log lineage and offline replay | EXISTS_AND_VERIFIED | Verify hashes and rerun existing replay in a fresh directory |
| Feature/config/clock audit | EXISTS_BUT_PARTIAL | Export per-field, per-feature evidence with source lines; inspect the supplied manuscript |
| Causal scaling, availability alignment, accounting | EXISTS_AND_VERIFIED | Run existing tests; add historical outer-beta and model-action future perturbations |
| Paired moving-block bootstrap | EXISTS_AND_VERIFIED | Reuse block sampling; label historical diagnostic separately from new multiseed evidence |
| Five-seed historical options retraining | EXISTS_BUT_PARTIAL | Gate on actual input availability and validation-only selection; never substitute Gen1–4 results |

Historical options delivery/short-interest vintages, exact processed training panel,
checkpoints and SAC raw logs are missing in prior audits. Recheck these blockers.
Do not treat a delayed date-only options value as proven point-in-time data.
The 2025 lockbox stays closed. Any timing pilot is TRAIN-only engineering evidence,
not a paper seed or new method performance claim. No historical source or result
will be edited, and no existing experiment coordinator will be restarted.
