# Evaluated object and accounting audit

This study reuses the October 3 five-seed fits, not historical Table 2. Exact machine-readable inputs: `FEATURE_ORDER.csv`, `TEMPLATES.csv`, `CHECKPOINT_LINEAGE.csv`, `FROZEN_INPUTS.json`; the latter binds source config, applied modules, panel, scaler, splits and timeline. Historical unrecovered invocation/checkpoint/timing evidence remains UNKNOWN; no new fit certifies an old run. Historical teacher24/teacher6 settings in `../manuscript_audit_20260929/CONFIG_AUDIT.csv:108` differ from the new teacher0 protocol.

## Checkpoint to equity

1. `training/repair/options_evidence.py:agent_for` verifies model/seed/checkpoint hash and restores model/optimizer state. Deterministic inference, DQN epsilon0; no training.
2. `training/v1/environment.py:59` supplies the previous 30 completed feature rows plus the **current private expert account** `[cash,SPY,SH,TLT]` tiled across all 30 rows. These four columns are not a historical account trajectory. Scaled market inputs stop at the decision cutoff.
3. Expert categorical/argmax template index produces a raw target; its private environment smooths that target. The logged `executed_weights`, not logits or unsmoothed templates, become branch proposals.
4. Fixed = 0.5 AC + 0.5 DQN; Options = 0.5 OptionsPPO + 0.5 OptionsDQN, followed by branch smoothing. Inner historical options hedge is DISABLED in this new experiment (`options_assumed.py:29`). It must not be confused with outer beta.
5. Outer target = `(1-beta)*w_base + beta*w_opt`, followed by its own smoothing. All constituent checkpoints match the ensemble seed. This is **offline logged-proposal replay**, not expert re-query using the ensemble account.
6. Decision at session cutoff 23:30 New York; order modeled at the following observed close event. Old weights earn that arriving interval's return; the new executed target earns subsequent intervals. Final unexposed order is cancelled, with zero fee. Exact close wall-clock availability is not evidenced.

`Feedback_*` separately substitutes the outer account into expert input channels before querying the same checkpoint. Expert and branch **private shadow books remain** for proposal smoothing and rolling scores. It isolates account-input feedback; it is neither assumed equivalent nor a fully shared-book trading implementation. No architecture is selected from the diagnostic comparison. The final report supplies a dated real checkpoint/state/action example and parity/difference counts.

## Exact prospective configuration

Asset order SPY/SH/TLT. Action indices 0..7 correspond to `[0,0,0]`, `[.7,0,0]`, `[0,.7,0]`, `[0,0,.7]`, `[.45,0,.25]`, `[.20,.25,.25]`, `[0,.40,.30]`, `[.30,.20,.20]`. The CSV preserves actual float32 template representations, not rounded replacements. Cash = 1-sum(risky).

Base feature order: for SPY, then SH, then TLT, each has Return, Dist_SMA20, Dist_SMA50, Open_rel, High_rel, Low_rel, Vol_rel, RSI, MACD, Momentum_10, Momentum_20, Momentum_60, Volatility_20, SMA20_Slope, SMA50_Slope, Trend_Regime. Options adds PutCallRatio_Z20, ATM_PutCallRatio_Z20, IVSkew_Z20 in that order, with prefix Options_SPY_. Full literal names and account positions in FEATURE_ORDER.csv. No VIX/credit/short-interest inputs in these fits.

Train-only StandardScaler: 1198 rows 2015-03-31..2019-12-31; 51 means/scales saved, 48 shared by base models. LayerNorm is additionally learned inside networks. L=30 fixed by new protocol, no L search. State shapes (30,52)/(30,55). Original historical rationale for selecting L remains UNKNOWN. Original expert validation: 395 sessions 2020-01-02..2021-07-27; historical exploratory evaluation360 sessions2021-07-28..2022-12-29. Current two development folds125/128 sessions reuse that selection: **not out-of-fold checkpoint evaluation**.

All new expert fits: seeds11/22/33/44/55, 20 epochs, 1168 training transitions per epoch (23360 total); no early stopping, teacher epochs0, imitation0. Highest canonical validation Sharpe each epoch; earliest epoch on exact tie (`options_assumed.py:209,236`). This differs from older composite selection scores. One-layer GRU hidden64, LayerNorm, shared64/ReLU, 64-unit heads. DQN dueling value1/advantage8; AC categorical8/value1. SAC categorical actor and twin dueling Q networks plus targets. Exact module strings, parameter counts, optimizer parameter groups in immutable APPLIED_CONFIG.json.

AdamW lr0.0003, weight decay0.0001, betas(.9,.999), eps1e-8; gamma0.995. DQN batch64/replay20000/train every4, Double-DQN target, SmoothL1, target Polyak tau0.01 per actual update, grad norm1; epsilon1 to0.03, decay0.985 per epoch. AC online TD update every4 environment steps or terminal; actor advantage TD, critic coefficient0.7, entropy0.002, imitation0, grad norm1.0. Options AC uses categorical PPO: 4 epochs, minibatch128, clip0.2, GAE0.95, critic0.5, entropy0.001, grad norm0.5 (`agents/ac_agent.py:134-182`). Constructor entropy_coef0.002 in APPLIED_CONFIG is **not** the coefficient used by train_trajectory; that method explicitly uses0.001. No continuous logits mixture. SAC batch128/replay50000, train every step once buffer sufficient, alpha0.05, target tau0.01. Sources: `agents/dqn_agent.py:69-106`, `agents/ac_agent.py:74-103`, `agents/sac_agent.py:96-140`, `training/repair/experiment.py:174`.

Reward = clip(100*[log(1+net_return) -0.10*abs(min(net_return,0)) -0.005*turnover -0.003*drawdown], -5,5); drawdown is positive loss from running wealth peak. No teacher target is generated in these fits. This reward is not the checkpoint criterion or outer gate score.

Old outer score: up to20 **prior** rows; fewer5 means score0. Annualized mean/std(ddof0; denominator adds1e-8 if vol>0) minus1.5*absolute rolling MDD minus0.35*mean turnover. Rolling MDD uses cumprod window **without initial unit equity**; global ledger MDD includes initial wealth. Softmax temperature1, clip options probability to[0,.15]. Cap begins at score gap log(.15/.85)=-1.7346010554, so capped beta does not imply positive evidence. `scripts/run_meta_ensemble.py:41,80`.

Strict smoothing (`options_assumed.py:81`): clip each delta to +/-0.05; apply decreases; scale only positive increases to remaining risky capacity0.70. This avoids later proportional cap rescaling violating the delta bound. Initial capital10000, fee0.001, zero cash yield. Terminal cancellation is retained for every comparator, including static targets.

## Code / log / wording for manuscript

| Item | Current code | Actual log / audit | Wording supported |
|---|---|---|---|
| Net equity | `training/v1/accounting.py:7`: Vnext=Vprev*(1+held dot asset_returns)*(1-.001*L1(target-held)) | previous_value, gross_return, cost_fraction, next_value; replay asserted | Canonical target-weight net-equity simulation with proportional modeled costs |
| Turnover | accounting.py:18 compares executed target against preceding executed target | DRIFT_DIAGNOSTIC separately computes drifted weights at same logged wealth | Target-change turnover; does not charge all trades needed to restore constant fractions after price drift |
| Drift diagnostic | pretrade risky = previous_weights*(1+asset_return)/(1+gross) | Alternative fee is a local proxy, not recursive new performance; exclude terminal-cancelled rows from fee totals | Results are not a fully self-financing share-level execution backtest |
| Sharpe | `training/metrics.py:4`: sqrt252*mean(net)/std(net,ddof0), rf0 | Rebuilt from next_value/previous_value-1 | Annualized net-return Sharpe relative to zero return; not Treasury excess return |
| Sortino | metrics.py:12 uses std of negative observations only, ddof0 | Primary inherited sortino plus separate sortino_target_rms in PER_FOLD_SEED | Legacy conditional-negative-return-SD ratio; conventional target-downside-RMS supplied separately |
| Degenerate ratios | No variability/downside -> code returns0 | Cash flat10000, ratios0 | Zero is implementation convention; cash risk-adjusted ratio is economically undefined |
| MDD | accounting.py:51 uses equity including initial10000 | Signed nonpositive drawdown | Peak-to-trough drawdown on net equity including initial capital |
| Cash/rf | transition has no cash yield; metrics default rf0 | No interest postings | Cash yields zero in this simulation |
| Prices/dividends | `training/v1/panels.py:16`: OHLC times AdjClose/Close; volume raw | Genuine Yahoo retrieval-vintage snapshots in SOURCES.json | Adjusted-price return proxy, dividend/corporate-action effects implicit; no separate dividend cash flow or PIT adjustment archive |
| Availability | `options_assumed.py:52` backward as-of assumed timestamps | quote_session strictly before decision; age<=7 days | Explicit assumed availability, not authenticated vendor delivery/revision |
| Seed/SD | Five frozen seed-specific checkpoint sets | Equal-fold metric mean per seed, then sample SD(ddof1) across5 | Five training seeds on the same market history, not five independent histories |
| Teacher/history | New run teacher0; old source/config differ | Historical audit differentiates SAVED_CONFIG vs SOURCE_INFERRED vs UNKNOWN | These repaired exploratory fits do not reproduce Table2 training |

No accounting definition is silently replaced to improve candidate results. Correcting drift accounting would define a separate experiment requiring matched comparators and renewed preregistration.
