# EXPERIMENT_GOVERNANCE.md

## 1. Source-of-truth hierarchy

When values conflict, use this order:

1. Raw immutable repository artifacts / raw trade logs.
2. Saved machine-readable metrics tied to a known run.
3. Checkpoint replay using the exact saved config/data.
4. Frozen baseline manifest.
5. Paper/manuscript values.
6. Prompt-provided approximate values.

Never silently replace a higher-priority source with a lower-priority source.

---

## 2. Pre-upgrade freeze gate

Before any model/evaluation upgrade, capture:

- full HEAD SHA
- short HEAD SHA
- branch
- last commit metadata
- git status
- staged diff if any
- unstaged diff if any
- untracked inventory
- remotes
- environment
- dependency versions
- config inventory
- dataset inventory/hashes
- result inventory/hashes
- checkpoint inventory/hashes
- trade-log inventory/hashes
- baseline metric source paths
- baseline reproducibility/replay verdict

Required durable variables:

- `ORIGINAL_RESEARCH_HEAD_SHA` — captured before adding Codex context/control files
- `ORIGINAL_RESEARCH_BRANCH`
- `ORIGINAL_RESEARCH_GIT_STATUS`
- `CONTEXT_SCAFFOLD_COMMIT_SHA` — if the context files are committed separately
- `UPGRADE_BRANCH_START_SHA`
- `PRE_UPGRADE_BASELINE_TAG` if safely created; it must point to `ORIGINAL_RESEARCH_HEAD_SHA`
- `PRE_UPGRADE_BASELINE_ARCHIVE`
- `PRE_UPGRADE_RESULT_SOURCE`
- `PRE_UPGRADE_REPRODUCIBILITY_VERDICT`

If the worktree is dirty, capture evidence and stop before upgrading.

---

## 3. Baseline archive policy

Preferred location:

`artifacts/baseline_pre_upgrade/`

Suggested structure:

- `manifest/`
- `configs/`
- `metrics/`
- `trade_logs/`
- `checkpoints/`
- `figures/`
- `tables/`
- `environment/`
- `hashes/`
- `git_evidence/`

Small/medium critical files should be copied into the archive when safe.

For very large artifacts, record immutable paths plus SHA256 hashes and sizes if copying would be impractical. Do not delete or overwrite originals.

Create:

`artifacts/baseline_pre_upgrade/BASELINE_MANIFEST.md`

and a machine-readable manifest if practical (JSON/YAML).

---

## 4. Capability map before implementation

Before coding an upgrade, create:

`docs/research/REPO_CAPABILITY_MAP.md`

For every planned capability, record:

| Capability | Existing? | Evidence path | Status | Action |
|---|---|---|---|---|

Statuses:

- EXISTS_AND_VERIFIED
- EXISTS_BUT_PARTIAL
- EXISTS_AS_NEGATIVE_ABLATION
- NEW_AND_JUSTIFIED
- DEFERRED_OR_REJECTED

This map is required specifically to prevent duplicate ideas and duplicate implementations.

---

## 5. Train / validation / test governance

Chronological only.

Required logic:

TRAIN
→ VALIDATION / MODEL SELECTION
→ LOCK CONFIG
→ FUTURE TEST

Forbidden:

- final-test hyperparameter tuning
- final-test feature selection
- final-test model selection
- scaling fitted on test
- future covariance/correlation
- future-derived options signals
- cherry-picking a seed as the headline result

---

## 6. Walk-forward governance

Each fold must store:

- train_start
- train_end
- val_start
- val_end
- test_start
- test_end

The exact fold scheme must be derived from actual available data.

Do not invent 2024–2026 data if the repository does not contain it.

Every fold must preserve chronological causality.

---

## 7. Multi-seed governance

Default robustness target:

- at least 10 seeds when computationally feasible
- optionally 20 seeds for final paper confirmation

Every run must store its seed.

Set seeds consistently for all relevant libraries/components.

Primary reporting uses aggregate results.

---

## 8. Baseline set for upgrade v1

Preserve historical DRL baselines and add strong classical baselines where missing.

Target comparison set:

- SPY Buy-and-Hold
- Equal Weight / 1/N
- Risk Parity
- Minimum Variance
- Volatility Targeting or another justified conservative classical allocation
- DQN
- Actor-Critic
- SAC if still maintained
- Fixed 50/50 AC/DQN
- Historical Meta+Options
- AdaptiveMeta
- AdaptiveMeta + Options
- AdaptiveMeta + RelationContext
- AdaptiveMeta + RelationContext + Options
- optional explicit-cash variant

Classical baselines must use causal rolling estimates and the same cost assumptions.

---

## 9. Adaptive meta acceptance

The gate is valid only if:

- `alpha_t` is causal
- `alpha_t` bounds are enforced
- changes in `alpha_t` are logged
- excessive switching is controlled
- gate inputs are documented
- gate output can be audited
- no hidden future labels enter the gate

The first implementations should be low capacity:

1. logistic/linear gate
2. shallow MLP
3. small recurrent gate only if simpler gates are insufficient

---

## 10. Relation-context acceptance

Start simple.

Candidate causal features:

- rolling correlation
- downside correlation
- covariance
- beta
- hedge effectiveness
- volatility ratio
- rolling relation changes / regime shift statistics

A learned relation encoder is optional and requires an ablation against simple relation statistics.

The relation module must not directly hard-override the portfolio in v1.

---

## 11. Cost model governance

Historical proportional cost remains available for backward compatibility.

New optional scenarios may include:

- proportional only
- proportional + spread scenario
- proportional + spread + volume-linked slippage scenario

If true spread/impact data are unavailable, label these as scenarios/proxies, not realized execution costs.

Never exaggerate execution realism.

---

## 12. Explicit cash governance

First audit whether cash is already a genuine allocatable action.

Do not duplicate it.

If absent, an explicit non-negative cash weight may be added.

Preserve portfolio accounting semantics and constraints.

Do not add leverage unless explicitly authorized.

---

## 13. Ablation governance

Minimum controlled ablations should isolate:

- no adaptive gate / fixed 50/50
- no switching penalty
- no options
- no relation context
- no explicit cash where added
- historical cost vs enhanced friction scenario
- feature-group ablations

Feature-group candidates:

- market only
- market + technical
- market + macro/credit
- market + options
- market + relation context
- full
- full minus options
- full minus relations

Avoid an uncontrolled indicator explosion.

---

## 14. Statistical reporting

Report as appropriate:

- mean
- standard deviation
- median
- confidence interval
- annualized return
- Sharpe
- Sortino
- maximum drawdown
- Calmar if appropriate
- turnover
- total transaction cost
- downside deviation
- VaR/CVaR if already supported and valid

Primary paired comparisons:

1. Adaptive proposed method vs fixed 50/50 ensemble.
2. Adaptive proposed method vs best classical baseline.

Use an appropriate paired bootstrap/permutation approach when valid.

Do not p-hack or selectively report only favorable tests.

---

## 15. Run directory contract

Suggested new root:

`artifacts/upgrade_v1/`

Subdirectories:

- configs
- folds
- seeds
- metrics
- checkpoints
- trade_logs
- allocations
- meta_gate
- figures
- tables
- statistical_tests

Suggested run ID:

`<model>__fold<k>__seed<s>__<timestamp>`

Every run should retain:

- commit SHA
- config
- dataset identity/hash
- seed
- fold
- cost mode
- result source

---

## 16. Test gates

Before expensive training:

### Unit/regression tests
- portfolio accounting
- transaction cost
- weight smoothing
- alpha bounds
- beta bounds
- max alpha delta / switching control
- cash constraints if added
- rolling relation no-lookahead
- scaler train-only
- fold separation
- deterministic seed behavior where possible

### Smoke run
Use a small/short configuration to prove the pipeline works.

### Baseline regression
Historical config should still replay/evaluate without altered semantics.

Only after these pass should full multi-fold/multi-seed experiments start.

---

## 17. Git workflow

After the pre-upgrade baseline is safely frozen, create a new branch from the frozen baseline:

`research/adaptive-meta-upgrade-v1`

Do not work directly on the historical main baseline.

Suggested coherent commits:

- `chore: freeze pre-upgrade RL research baseline`
- `docs: add research capability map and experiment governance`
- `test: add no-lookahead and accounting validation`
- `feat: add walk-forward evaluation framework`
- `feat: add classical portfolio baselines`
- `feat: add adaptive cost-aware meta gating`
- `feat: add dynamic financial relation context`
- `feat: add explicit cash allocation`
- `feat: add configurable friction scenarios`
- `exp: add multi-seed and ablation experiment registry`
- `docs: update research evidence and methodology`

Commit names should reflect actual work; do not create empty ceremonial commits.

Do not push without explicit authorization.

---

## 18. Phase verdict format

For each completed phase record:

- phase
- verdict
- starting SHA
- ending SHA
- files changed
- tests executed
- tests passed/failed
- artifacts generated
- result summary
- blockers
- limitations
- next phase

Use this information to update `TASK_STATUS.md`.
