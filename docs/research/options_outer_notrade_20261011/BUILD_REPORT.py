"""Export verified results; no model fitting, selection changes or outcome tuning."""
import json
from pathlib import Path
import pandas as pd
from training.repair.options_outer_notrade import ROOT,DOC,NAME,BASES,METRICS,e,sha256
from training.repair.options_cap_study import write

if __name__=='__main__':
    run=ROOT/'run';complete=json.loads((run/'COMPLETE.json').read_text());verification=json.loads((run/'SAVED_VERIFICATION.json').read_text())
    assert verification['status']=='PASS'
    for name in ['COMPLETE.json','COST_GATE.json','OPEN.json','LOG_MANIFEST.csv','REPLAY_RECEIPT.csv','SAVED_CHECKS.csv','SAVED_VERIFICATION.json','DAILY_CANDIDATE.csv']:
        write(DOC/name,(run/name).read_text())
    if (run/'EXPLORATORY_NOT_RUN.json').exists():write(DOC/'EXPLORATORY_NOT_RUN.json',(run/'EXPLORATORY_NOT_RUN.json').read_text())
    for group in ['development','exploratory_2021_2022']:
        if not (run/group/'SUMMARY.csv').exists():continue
        prefix='' if group=='development' else 'EXPLORATORY_'
        for name in ['PER_FOLD_SEED.csv','PER_SEED.csv','SUMMARY.csv','PAIRED_FOLD_SEED.csv','PAIRED_PER_SEED.csv','CI.csv']:
            write(DOC/(prefix+name),(run/group/name).read_text())
    write(DOC/'DIAGNOSTIC_DAILY.csv',(ROOT/'DIAGNOSTIC_DAILY.csv').read_text())
    summary=pd.read_csv(run/'development/SUMMARY.csv');per=pd.read_csv(run/'development/PER_FOLD_SEED.csv')
    metrics=['final_wealth','sharpe','sortino','max_drawdown','turnover','transaction_cost']
    table=[]
    for model in [*BASES,NAME]:
        g=summary[summary.model==model].set_index('metric');row={'model':model}
        for k in metrics:row[k]=f'{g.loc[k,"mean"]:.6f} +/- {g.loc[k,"sample_sd"]:.6f}'
        table.append(row)
    daily=pd.read_csv(run/'DAILY_CANDIDATE.csv');decision=json.loads((run/'COST_GATE.json').read_text())
    events=daily.groupby(['fold','seed']).agg(sessions=('date','size'),hold_requests=('hold_requested','sum'),risk_overrides=('risk_override','sum'),cost=('cost','sum'),traded_dollars=('traded_dollars','sum')).reset_index()
    counts=daily.groupby(['fold','seed','reason']).size().unstack(fill_value=0).reset_index()
    events=events.merge(counts,on=['fold','seed']);write(DOC/'EXECUTION_COUNTS.csv',events.to_csv(index=False))
    pairs=pd.read_csv(run/'development/PAIRED_PER_SEED.csv');ci=pd.read_csv(run/'development/CI.csv')
    diag=pd.read_csv(ROOT/'DIAGNOSTIC_PER_FOLD_SEED.csv');dev=diag[diag.group=='development'];avg=dev.mean(numeric_only=True)
    wording=('The single preregistered no-trade rule failed the unchanged development acceptance gate. No candidate evaluation on2021–2022 was run, and no alternative rule or threshold was tried.' if decision['status']=='NO_CANDIDATE' else
        'The single preregistered no-trade rule passed the unchanged development gate; its subsequent2021–2022 evaluation is descriptive only. Neither period is independent evidence of superiority.')
    report=f'''# Outer no-trade study — resumed and evaluated2026-10-14

**{decision['status']} / INDEPENDENT_TEST_BLOCKED. Technical PASS_WITH_LIMITATIONS.**

{wording}

Branch research/options-outer-notrade-20261011, parent25e5e99f5aa695c66872846d28d5a30fbf1a41ec. Source/preregistration commit {complete['git_sha']}; opening after CONFIG_LOCK and spec hash. Final handoff commit is given separately. Directory date identifies the interrupted start. Exactly one candidate, no retraining, no cap/grid changes. Reused25 NEW self-financing checkpoints from the previous study, not the older25 legacy-ledger checkpoints. All five expert types were re-queried with private-book feedback; the candidate uses independent branch streams, not old actions/beta/targets as inputs.

## Development results

Two2020 folds,125/128 sessions, seeds11/22/33/44/55. Each fold starts10000 USD. Average metrics over folds within seed, then mean +/- sample SD(ddof1) across five seeds; not one continuous yearly book. Fees0.10%, same prices, calendars, scaler, checkpoints and self-financing ledger.

{pd.DataFrame(table).to_markdown(index=False)}

Unchanged original gate receipt (incumbent costs from THIS run):

```json
{json.dumps(decision,indent=2)}
```

PER_FOLD_SEED.csv and PER_SEED.csv preserve unrounded metrics. PAIRED_FOLD_SEED/PER_SEED compare against all four incumbents. Mean paired differences:

{pairs.groupby('comparator')[metrics].mean().to_markdown()}

CI.csv has paired moving-block percentile95% intervals, blocks10/20/40,2000 draws, RNG11, shared sampled dates across all seeds/models within each fold. Conditional on fitted policies and realized development paths; no re-query on bootstrap histories, no selection adjustment, no independent-market interpretation of five seeds. Do not infer superiority from positive point estimates or selected intervals.

## Accounting diagnosis, not causal attribution

Mean Options-minus-Fixed compounded gross wealth {avg.options_minus_fixed_gross_wealth:.9f} USD; Options-minus-Meta {avg.options_minus_meta_gross_wealth:.9f}. Mean Meta net wealth {avg.meta_net_wealth:.9f}, gross {avg.meta_gross_wealth:.9f}, compounded fee drag {avg.meta_compounded_fee_drag:.9f}, dollar fees {avg.meta_cost:.9f}. Gross compounds observed gross returns on fee-affected holdings; it is NOT a counterfactual zero-fee strategy.

Daily gross Options-minus-Meta return is decomposed exactly as (previous Options executed exposure - previous Meta raw proposal)*asset_return, plus (previous Meta raw - previous Meta smoothed target)*asset_return, plus (previous Meta target - previous Meta actual exposure)*asset_return. Initial prior proposals are zero. These are same-path accounting terms: the first contains mixture and different private-branch history, not an isolated causal beta effect. Average sums: mixing/exposure {avg.mixing_return_gap_sum:.12f}, smoothing {avg.smoothing_return_gap_sum:.12f}, account residual {avg.account_return_gap_sum:.12g}. Raw daily sums are not compounded dollar attribution. DIAGNOSTIC_DAILY.csv asserts the daily identity.

Beta changes average {avg.beta_changes:.1f} days/fold, cap hits {avg.cap_hits:.1f}, outer smoothing active {avg.smoothing_days:.1f}. Replacing today's beta by yesterday's while holding the SAME current cash/units, branch proposals and fill prices gives L1 order-vector difference {avg.beta_order_l1_difference:.9f} USD, signed total-traded-notional difference {avg.beta_signed_notional_difference:.9f} USD, signed fee difference {avg.beta_signed_fee_difference:.9f} USD. L1 order difference is NOT additional turnover: buy/sell netting can cancel. The arithmetic change in dollar cost is much smaller than the gross exposure gap; neither identifies a causal full-path explanation.

At the observed fill, mean {avg.hold_feasible_days:.1f}/{avg.sessions:.1f} days could retain units within the inherited cap/movement checks. Same-day fees on feasible nonterminal days sum to {avg.avoidable_same_day_fee_if_hold:.9f} USD on average; these are NOT guaranteed multi-day savings, because subsequent holdings/actions differ. Full feasibility dates and per-seed/fold values are exported.

Options gross advantage is not uniform: two2020 seed/fold cases are negative against Fixed (seed44/fold0 and seed33/fold1). Seed11/fold0 contributes a particularly large positive gap. All cases remain in means; no seed selection.

## New execution path and verification

One cost break-even hysteresis mechanism: past20 mean asset returns, one-session benefit, exact zero-price-move fee preview, no tuned multiplier. Warmup follows incumbent for5 completed rows. HOLD retains cash/units and last executed beta label; it does not rebalance to the last target. A precommitted next-close risk check can force the already fixed target; no fill-price beta or benefit recomputation. This is an idealized conditional-close execution assumption, not demonstrated broker execution. Beta cap bounds the proposal coefficient/commitment label, not identifiable attribution of drifted holdings. Terminal no-order drift exception is retained for every comparator.

All ten fold/seed checkpoint paths were regenerated twice; four incumbents match frozen logs exactly in equity, costs, beta, target and units. Candidate repeats exactly. Saved-log verifier reconstructs cash/units, fees, smoothing, score lag, forecast, hysteresis and risk override. Seed44 included in both folds. Saved candidate days checked: {verification['sessions']}.72 tests PASS plus6 narrow repeats after an additional movement-bound assertion. Tests cover numerical true-hold versus target rebalancing, costs from drifted holdings, benefit threshold, warmup,20-window lag, memory, future-prefix mutation, unavailable quote, cap/movement risk fallback, terminal exception and unchanged gate adapter.

Execution counts:

{events.to_markdown(index=False)}

Runtime: completed diagnostic {json.loads((ROOT/'DIAGNOSTIC_RECEIPT.json').read_text())['seconds']:.3f}s; candidate runner including hashes, double checkpoint inference and bootstrap {complete['seconds']:.3f}s; independent saved verifier {verification['seconds']:.3f}s. No training/pilot needed. Earlier diagnostic programming failure (list abs conversion) and synthetic discontinuous-price test fixture were fixed before registration; they produced no candidate market outcomes. No post-opening policy change.

Protected hashes: original373 MATCH;25 frozen self-financing checkpoint hashes MATCH; {complete['protected']} inherited protected paths MATCH, including prior outputs/checkpoints/CORE48 evidence. CHECKPOINT_LINEAGE.csv, CONFIG_LOCK.json, LOG_MANIFEST.csv and OUTPUT_MANIFEST.json bind inputs/code/results. Historical Table2 and Word unchanged; no push, no2025 opening.

## Limits and handoff

Both2020 development folds were already used in checkpoint validation;2021–2022 was already studied. No clean out-of-fold or independent confirmation. Vendor delivery/revision and research entitlement remain UNKNOWN. Prior-session assumed23:00 New York completion/next-session eligibility,23:30 decision, following-close execution and<=7-day quote-age contract remains unchanged. Retrieval-vintage adjusted prices are not a historical PIT archive.

HOLDOUT_AUDIT.md and METADATA_RECEIPT.json audit the unchanged41-file data inventory and prior hashed coverage evidence without opening2025. Raw options known through2023-12-29;2023 selection and2024 broader development prevent relabeling either untouched. Need an unused non2025 interval with SPY/SH/TLT prices and options chains, actual quote clocks, authenticated delivery/completion/revision receipts, research rights, full calendar/missingness coverage and a frozen evaluation protocol. No new source was identified.

Rerun from a clean checkout using RERUN.ps1 with a new output directory; never overwrite an existing run. All local detailed logs remain under artifacts/options_outer_notrade_20261011/run and are hashed. CSV summaries/daily candidate records and reproducibility files are committed under this directory. No manuscript file edited.
'''
    write(DOC/'REPORT.md',report)
    write(DOC/'MANUSCRIPT_NOTES.md',f'''# Suggested wording only — no Word/Table2 edit

"A single preregistered cost break-even no-trade rule was evaluated using25 frozen self-financing expert checkpoints over five seeds and two previously studied2020 folds. {wording}"

"The inaction rule retained actual cash and units, with a precommitted risk contingency at the assumed next-close fill. It changed execution behavior, not the original Table2 method or expert training."

"Results are development diagnostics on reused histories. Options availability was assumed; authentic vendor delivery/revision timestamps and independent holdout evidence remain unavailable. Conditional paired bootstrap intervals do not establish out-of-sample superiority."

Keep historical Table2 unchanged. If included, use a separate supplementary DEVELOPMENT table with all comparator means/sample SD and the failed guards, not a replacement claim of improvement.
''')
    files={str(p):sha256(p) for root in [ROOT,DOC] for p in root.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='OUTPUT_MANIFEST.json'}
    write(DOC/'OUTPUT_MANIFEST.json',files)
    print(decision['status']);print(pd.DataFrame(table).to_string(index=False));print('output hashes',len(files))
