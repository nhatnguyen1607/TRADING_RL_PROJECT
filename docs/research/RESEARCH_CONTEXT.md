# RESEARCH_CONTEXT.md

## 1. Research identity

Current paper title:

**Risk- and Cost-Aware Meta-Ensemble Reinforcement Learning for Adaptive Financial Allocation**

This document is durable context for coding agents. It summarizes what the current paper/repository already claims, what has already been tried, what is limited, and what the next upgrade is intended to test.

Repository artifacts remain the operational ground truth. Numerical values in this document are manuscript cross-check values, not permission to overwrite repository results.

---

## 2. Current research framing

The current system treats adaptive portfolio allocation as a sequential decision problem under:

- market non-stationarity
- changing hedge reliability
- downside risk
- transaction cost / turnover
- stress transmission
- noisy options-derived signals

The current paper emphasizes **transparent allocation governance** over merely increasing DRL backbone complexity.

---

## 3. Current tradable universe and contextual signals

Primary tradable ETF proxies in the current paper:

- SPY — equity/growth exposure
- SH — inverse-equity hedge
- TLT — duration/bond hedge

Contextual signal families include, where available in the repository:

- OHLCV-derived stationary features
- volatility information
- VIX-related context
- credit/liquidity proxies such as HYG/LQD/EMB
- yield / macro proxies
- dollar-related proxy/features
- options-implied stress information

The current manuscript describes data from approximately 2015-01-01 through 2023-01-01, with the final historical holdout approximately July 2021 through December 2022.

Verify actual repository dates before relying on this statement.

---

## 4. Current architecture

High-level historical architecture:

Market/Risk Data
→ Stationary Feature Construction
→ Cost-aware multi-asset environment
→ DRL experts
→ logged target weights
→ offline meta-ensemble governance
→ bounded options-aware overlay
→ transaction-cost-aware PnL recomputation
→ evaluation / audit logs

Core historical experts/comparators include:

- DQN
- Actor-Critic
- PPO-style comparison where present
- Discrete SAC
- fixed AC/DQN blends
- options-aware variants
- macro-regime variants
- hedge-graph variants

---

## 5. Existing main method

The historical selected base ensemble is approximately a fixed 50/50 blend of Actor-Critic and DQN.

A bounded options-aware overlay then modifies the base portfolio with a small stress-dependent contribution.

The manuscript describes an options overlay bound of approximately 0–15%, with average observed options blend weight around 11.95%.

Verify the actual implementation/config before treating any number as ground truth.

---

## 6. Historical manuscript cross-check metrics

Current paper values for the selected Meta+Options result are approximately:

- Initial capital: 10,000 USD
- Final net worth: 10,732.19 USD
- Sharpe: 0.7045
- Sortino: 1.0767
- Maximum drawdown: -5.45%
- Average turnover: 7.28%
- Average options blend weight: 11.95%

Approximate comparison values:

### Fixed 50/50 ensemble
- Final: ~10,735.7
- Sharpe: ~0.6953
- Sortino: ~1.0667
- Max DD: ~-5.46%

### Actor-Critic
- Final: ~10,780.5
- Sharpe: ~0.5523
- Sortino: ~0.8930
- Max DD: ~-9.48%

### DQN
- Final: ~10,526.3
- Sharpe: ~0.4856
- Sortino: ~0.7717
- Max DD: ~-5.50%

### Discrete SAC
- Final: ~10,363.8
- Sharpe: ~0.2646
- Max DD: ~-12.08%

### Options-only ensemble
- Final: ~10,201.5
- Sharpe: ~0.1990
- Max DD: ~-10.03%

### Macro-regime branch
- Final below initial capital
- negative Sharpe in the reported run

### HedgeGraph branch
- Final below initial capital
- negative Sharpe in the reported run

These are **paper cross-check values only**.

Repository result files / trade logs / saved metrics / checkpoints take precedence.

If repository results differ, record the discrepancy. Never manipulate code or artifacts to force equality.

---

## 7. Existing positive findings

The current research already provides evidence that:

1. A fixed DQN/Actor-Critic blend improves risk-adjusted behavior over several standalone or more complex variants in the historical test.
2. A small bounded options overlay is safer than allowing noisy derivative stress information to dominate.
3. Explicit transaction-cost treatment matters.
4. Turnover/weight smoothing matters.
5. Some attractive complexity additions have not improved the selected benchmark.
6. Transparent audit logs and post-hoc cost-aware recomputation are central to the methodology.

Do not present any of these as newly discovered in upgrade v1.

---

## 8. Existing negative ablations / limitations

Already reported or described as weaker/negative:

- adaptive AC/DQN blend under the historical implementation
- macro-regime branch
- dynamic HedgeGraph/template branch
- hard/soft deterministic regime shields
- options-only ensemble
- some CVaR/exponential-utility variants

Known limitations in the current paper include:

- only a small ETF tradable universe
- one relatively short final historical holdout
- wide bootstrap uncertainty
- options feature set may be incomplete
- meta-ensemble is offline
- network interpretation is stronger than the empirical success of the graph branch
- execution simulation is simplified relative to real markets

---

## 9. Central weakness motivating the upgrade

The historical Meta+Options result is only slightly better in Sharpe/Sortino and drawdown than the simple fixed 50/50 ensemble.

Therefore, the key scientific question is not:

“Can we add another complex model?”

It is:

**Can a causal, bounded, cost-aware adaptive meta-controller produce a repeatable improvement over a simple fixed ensemble across multiple future periods and random seeds, without causing excessive turnover or losing interpretability?**

---

## 10. Upgrade v1 research thesis

Primary intended contribution:

### Bounded Cost-Aware Adaptive Meta-Gating

Use a causal meta-gate to determine the AC/DQN mixture weight `alpha_t`.

Desired characteristics:

- bounded
- interpretable
- low-capacity
- causal
- fully logged
- cost-aware
- switching-aware
- compatible with the existing bounded options overlay

Secondary intended contribution:

### Dynamic Financial Relation Context

Use changing asset/hedge relations as context for the meta-gate rather than as direct hard allocation commands.

Evaluation contribution:

### Stronger robustness protocol

Add:

- walk-forward evaluation
- multiple seeds
- classical baselines
- statistical comparison
- controlled feature ablations
- enhanced friction scenarios
- explicit cash allocation if currently absent

---

## 11. Upgrade v1 non-goals

Do not turn upgrade v1 into a new unrelated paper.

Not primary scope:

- large Transformer replacement
- end-to-end GNN portfolio policy
- inverse RL
- distributional RL
- large alternative-data expansion
- live trading system
- aggressive leverage

These may become future research after the core adaptive meta hypothesis is tested.

---

## 12. Definition of a successful research upgrade

A successful upgrade is not defined only by higher terminal wealth.

Evidence should include:

- stronger or at least competitive risk-adjusted performance
- controlled drawdown
- controlled turnover
- robustness to transaction-cost scenarios
- consistency across walk-forward periods
- consistency across seeds
- statistical evidence against the fixed 50/50 ensemble
- traceability and reproducibility
- transparent explanation of when/why the gate shifts expert weight

If the adaptive method does not beat the fixed ensemble robustly, report it as a valid negative result.
