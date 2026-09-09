# AGENTS.md — RL Research Engineering Control Layer

## 0. Purpose

This repository contains the research implementation for:

**Risk- and Cost-Aware Meta-Ensemble Reinforcement Learning for Adaptive Financial Allocation**

The primary requirement is **research reproducibility before optimization**.

Never improve, refactor, retrain, or replace the current research pipeline until the historical pre-upgrade baseline has been identified, frozen, hashed, and documented.

This file is the root instruction layer for Codex in this repository.


### Baseline identity terminology

Keep these identities separate:

- `ORIGINAL_RESEARCH_HEAD_SHA`: the repository HEAD captured **before any Codex context/control files are added**. This is the code commit associated with the pre-upgrade research state and is the SHA that must be preserved for the old paper.
- `CONTEXT_SCAFFOLD_COMMIT_SHA`: an optional later commit containing `AGENTS.md` and research-control documentation only.
- `UPGRADE_BRANCH_START_SHA`: the commit from which upgrade implementation work begins.

Never replace `ORIGINAL_RESEARCH_HEAD_SHA` with the context-scaffold commit merely because the scaffold was committed later.


---

## 1. Mandatory context to read before doing research work

Before planning or changing any research/model/evaluation code, read:

1. `docs/research/RESEARCH_CONTEXT.md`
2. `docs/research/EXPERIMENT_GOVERNANCE.md`
3. `docs/research/DECISION_LOG.md`
4. `docs/research/TASK_STATUS.md`

If any file is missing, do not silently recreate assumptions from memory. Report:

`CONTEXT_SCAFFOLD_INCOMPLETE`

and identify the missing file.

Direct user instructions always take precedence, but do not ignore these repository research constraints unless the user explicitly overrides them.

---

## 2. Inspect before inventing

Before adding any model, feature, experiment, baseline, loss, reward, data pipeline, or evaluation module:

1. Search the repository for an existing implementation.
2. Search configs, notebooks, archived experiments, logs, scripts, and docs.
3. Classify the requested idea as one of:
   - `EXISTS_AND_VERIFIED`
   - `EXISTS_BUT_PARTIAL`
   - `EXISTS_AS_NEGATIVE_ABLATION`
   - `NEW_AND_JUSTIFIED`
   - `DEFERRED_OR_REJECTED`
4. Record the classification in `docs/research/TASK_STATUS.md` or the relevant audit artifact.
5. Reuse or extend existing code when possible.

Do not create parallel implementations of an idea merely because the existing file/module is named differently.

---

## 3. Existing research ideas that must NOT be rediscovered as “new”

The current research already contains or has evaluated the following concepts:

- DQN expert.
- Actor-Critic expert.
- PPO-style comparison/baseline where present.
- Discrete SAC comparator.
- Fixed AC/DQN ensemble.
- 50/50 AC/DQN ensemble.
- Adaptive AC/DQN ensemble as a historical negative ablation.
- Transaction-cost-aware portfolio accounting.
- Turnover control / weight smoothing.
- Drawdown-aware risk treatment.
- Stationary OHLCV-derived features.
- Macro / credit / volatility contextual signals.
- Options-implied stress features.
- Options-only ensemble/branch as a historical weaker result.
- Bounded options-aware overlay.
- Macro-regime branch as a historical negative ablation.
- Dynamic HedgeGraph / hedge-template branch as a historical negative ablation.
- Trade-log-based equity reconstruction.
- Transaction-cost sensitivity analysis.
- Bootstrap uncertainty analysis.

Therefore, an upgrade must be a **measurable delta** from these existing ideas.

Examples:

Bad:
- “Add an ensemble of DQN and Actor-Critic.”
- “Add transaction costs.”
- “Add options features.”
- “Add a graph hedge module.”

Potentially valid:
- Replace fixed AC/DQN blending with a bounded, cost-aware adaptive meta-gate.
- Use dynamic asset-relation information as context for the meta-gate rather than as a hard portfolio override.
- Add multi-fold walk-forward, multi-seed evaluation and strong classical baselines.
- Add explicit cash allocation if the current environment does not already expose it as an action weight.
- Add a configurable spread/slippage scenario layer while preserving the historical proportional-cost accounting.

---

## 4. Historical baseline is immutable

The pre-upgrade research version is evidence for the current paper.

Never overwrite, delete, rename destructively, or silently regenerate historical:

- configs
- checkpoints
- trade logs
- result CSV/JSON
- figures
- tables
- feature datasets
- cached evaluation outputs

Historical outputs must be treated as immutable evidence.

New outputs must use versioned/run-specific paths.

Never alter historical numbers to make them match the manuscript.

If manuscript values and repository artifacts disagree, preserve both and document the discrepancy.

---

## 5. Git safety rules

Never run destructive Git operations without explicit user authorization.

Forbidden by default:

- `git reset --hard`
- `git clean -fd` or stronger
- force push
- history rewrite
- rebase of historical research commits
- amend of the frozen historical commit
- deleting historical branches/tags
- silently stashing a dirty worktree

If the repository is dirty when freezing the baseline:

1. Record HEAD.
2. Record status.
3. Save diff/staged diff/untracked inventory as evidence.
4. Stop the upgrade.
5. Report `BASELINE_BLOCKED_BY_DIRTY_WORKTREE`.

Do not guess whether dirty changes belong to the historical baseline.

Do not push to a remote unless explicitly authorized.

---

## 6. Research phase state machine

Research upgrade phases:

`CONTEXT_READY`
→ `BASELINE_FROZEN`
→ `REPO_AUDITED`
→ `LEAKAGE_AUDITED`
→ `EVALUATION_READY`
→ `ADAPTIVE_META_READY`
→ `RELATION_CONTEXT_READY`
→ `COST_CASH_READY`
→ `EXPERIMENTS_READY`
→ `ROBUSTNESS_VALIDATED`
→ `PAPER_UPDATE_READY`

Do not skip a gate.

If a phase fails, record the failure and keep the last valid state.

Update `docs/research/TASK_STATUS.md` after each phase.

---

## 7. Primary planned contribution for the upgrade

The intended main methodological upgrade is:

### Bounded Cost-Aware Adaptive Meta-Gating

Instead of a permanently fixed AC/DQN blend:

`w_base_t = 0.5 * w_AC_t + 0.5 * w_DQN_t`

evaluate a small interpretable gate:

`w_base_t = alpha_t * w_AC_t + (1 - alpha_t) * w_DQN_t`

where `alpha_t` is causal, bounded, logged, and discouraged from switching excessively.

Possible gate context includes only information available at decision time:

- market volatility
- current drawdown
- stress features
- credit/macro context
- options stress
- recent expert performance
- expert turnover
- causal dynamic asset-relation / hedge-reliability features

The gate must remain smaller and more interpretable than the expert models.

Do not replace the whole system with a large Transformer/GNN merely to increase complexity.

---

## 8. Dynamic financial network upgrade rule

Historical hard HedgeGraph/template variants underperformed.

Do not repeat:

`Graph → hard portfolio template override`

Preferred research direction:

`Dynamic relation features/embedding → MetaGate context → bounded portfolio governance`

Start with causal rolling relation statistics before considering a learned graph encoder.

Any learned graph component requires a documented ablation proving it adds value over simple relation features.

---

## 9. Evaluation rules

Final conclusions must not be based on one lucky seed or one selected test period.

New research should support:

- chronological train/validation/test separation
- walk-forward evaluation
- multiple random seeds
- strong classical baselines
- transaction-cost/friction scenarios
- ablations
- uncertainty/statistical comparison

Never select hyperparameters on the final test.

Never report the best seed as the primary result.

Primary new result = aggregate across the configured folds/seeds.

---

## 10. No-lookahead contract

Every market feature, macro feature, options feature, rolling relation, normalization parameter, model-selection decision, and execution price assumption must have an explicit timestamp interpretation.

A valid pipeline must document:

`information available → decision timestamp → execution timestamp → realized reward`

Fit scalers on training data only.

Do not use future covariance/correlation.

Audit options timestamps especially carefully.

Maintain:

`docs/TIMESTAMP_AND_NO_LOOKAHEAD_POLICY.md`

once the upgraded protocol is implemented.

---

## 11. Experiment traceability

Every new experiment must be traceable to:

- Git commit
- config
- config hash if practical
- dataset or dataset hash
- fold
- seed
- model name
- cost model
- output directory

Prefer run IDs such as:

`<model>__fold<k>__seed<s>__<timestamp>`

Never overwrite a completed run.

---

## 12. Change discipline

For each meaningful research change:

1. State the existing behavior.
2. State the exact delta.
3. State why it is not a duplicate of an existing idea.
4. Add/update tests.
5. Run the narrowest relevant validation first.
6. Run broader experiments only after smoke/regression tests pass.
7. Update `TASK_STATUS.md`.
8. Update `DECISION_LOG.md` for a new research decision.
9. Commit one coherent phase at a time.

Do not mix unrelated refactors into research-result commits.

---

## 13. Negative results are research evidence

Never hide a negative result.

If an upgrade fails to beat the fixed 50/50 ensemble or another baseline:

- preserve the run
- report it
- diagnose turnover, lag, instability, overfitting, noise, regime dependence, or cost sensitivity
- do not retune on the final test until it wins

Historical negative ablations are part of the research story, not dead code to erase.

---

## 14. Deferred scope unless explicitly authorized

Do not add these in upgrade v1 unless evidence shows they are necessary and the user explicitly expands scope:

- full Transformer replacement
- full GNN trading policy
- inverse RL
- distributional RL
- large-scale indicator expansion
- live trading/execution integration
- leverage/shorting changes beyond current portfolio semantics

---

## 15. Completion standard

A phase is not “done” because code exists.

It is done only when:

- implementation exists
- tests pass or failures are documented
- outputs are traceable
- research status is updated
- result evidence exists
- limitations are reported
- commit SHA is recorded

Use precise verdicts such as:

- `PASS`
- `PASS_WITH_LIMITATIONS`
- `PARTIAL`
- `BLOCKED`
- `NEGATIVE_RESULT`
- `NEEDS_MORE_EXPERIMENTS`

Avoid vague “done/completed successfully” claims without evidence.
