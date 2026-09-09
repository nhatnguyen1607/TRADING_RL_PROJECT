# DECISION_LOG.md

This file records durable research decisions so future agents do not repeatedly “rediscover” rejected or already-tested ideas.

## Status vocabulary

- `DECIDED` — active research decision.
- `REJECTED` — tested or considered and intentionally not used.
- `DEFERRED` — potentially valuable but not part of upgrade v1.
- `OPEN` — unresolved and requires evidence.

---

## D001 — Preserve historical baseline before any upgrade
Status: `DECIDED`

The current paper/repository state must be frozen, hashed, and documented before changing model/evaluation code.

Reason:
The historical paper result must remain reproducible and distinguishable from all new experiments.

---

## D002 — Fixed ensemble is an existing idea, not a new contribution
Status: `DECIDED`

DQN + Actor-Critic fixed blending already exists.

Do not present basic ensembling as an upgrade.

---

## D003 — Historical adaptive AC/DQN blend is a negative ablation
Status: `DECIDED`

A prior adaptive blend underperformed the selected fixed base in the historical test.

Upgrade v1 may revisit adaptation only if it addresses the documented failure mode, especially turnover/switching and delayed/noisy response.

Therefore the new idea is not “adaptive blending” in the abstract.

The intended delta is:
**bounded + causal + cost-aware + switching-controlled + interpretable meta-gating**.

---

## D004 — Options overlay stays bounded
Status: `DECIDED`

Options stress may influence the portfolio, but should not receive unrestricted control.

The historical bounded overlay is preserved as a design principle.

The exact cap remains subject to validation-only selection.

---

## D005 — Do not repeat hard HedgeGraph portfolio overrides
Status: `REJECTED`

Historical HedgeGraph/defensive-template variants underperformed.

Upgrade v1 should use dynamic relation information as context, not a hard allocation override.

---

## D006 — Do not add a large Transformer solely for novelty
Status: `DEFERRED`

A Transformer encoder may be explored later only if simpler approaches fail and an ablation justifies the added complexity.

Not upgrade v1 default scope.

---

## D007 — Do not add an end-to-end GNN trading policy in v1
Status: `DEFERRED`

First test simple causal dynamic relation features as MetaGate context.

A learned graph encoder requires incremental evidence.

---

## D008 — Distributional RL
Status: `DEFERRED`

Potential future risk-aware expert.

Not required for upgrade v1.

---

## D009 — Inverse RL
Status: `DEFERRED`

Interesting future direction but outside the current controlled upgrade scope.

---

## D010 — Evaluation rigor is part of the contribution
Status: `DECIDED`

Walk-forward, multiple seeds, strong classical baselines, controlled ablations, and statistical comparison are required before claiming that the new meta-controller improves robustness.

---

## D011 — Explicit cash must be audited before being added
Status: `OPEN`

The environment may already track cash internally.

First determine whether cash is already an allocatable action weight.

Only add a new explicit cash dimension if functionality is truly absent.

---

## D012 — Enhanced execution friction must be labeled honestly
Status: `DECIDED`

If true bid-ask/market-impact data are not present, spread/slippage additions are scenario/proxy models.

Do not claim real execution realism from synthetic assumptions.

---

## D013 — Manuscript values are cross-checks, not ground truth
Status: `DECIDED`

Repository artifacts and raw trade logs take precedence over approximate values copied into research context.

Any discrepancy must be documented, not “fixed” by forcing code to reproduce the manuscript.

---

## D014 — Primary upgrade hypothesis
Status: `DECIDED`

Test whether a small bounded cost-aware adaptive meta-gate, informed by causal expert/risk/relation context, can outperform a fixed 50/50 ensemble robustly without increasing turnover excessively.

---

## D015 — Final-test isolation
Status: `DECIDED`

Final test data must not be used for:
- hyperparameter selection
- feature selection
- gate architecture selection
- options cap selection
- switching penalty selection
- model selection

Use training + validation first, then lock configuration.
