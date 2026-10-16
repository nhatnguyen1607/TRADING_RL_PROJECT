"""Read-only saved-output verification/report; creates new report files only."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import options_marginal_sleeve as m


def main(root,doc):
    started=time.perf_counter();complete=json.loads((root/'COMPLETE.json').read_text())
    lock=json.loads((m.DOC/'CONFIG_LOCK.json').read_text())
    manifest=pd.read_csv(root/'LOG_MANIFEST.csv');logs={};checks=[]
    for r in manifest.to_dict('records'):
        assert m.sha256(r['path'])==r['sha256'];x=m.load(r['path']);gross=m.verify_book(x)
        assert len(x)==[125,128][r['fold']]
        assert x.seed.eq(r['seed']).all() and x.fold.eq(r['fold']).all()
        assert pd.to_datetime(x.date).dt.year.eq(2020).all()
        for _,row in x.iterrows():m.e.validate_clock(row,pd.Timestamp(row.decision_cutoff))
        logs[(r['fold'],r['seed'],r['model'])]=x
        checks.append(dict(fold=r['fold'],seed=r['seed'],model=r['model'],sessions=len(x),hash='PASS',ledger='PASS',clock='ASSUMED_PASS'))
    for f in [0,1]:
        for s in m.CONFIG['seeds']:
            candidate=logs[(f,s,m.NAME)];base=logs[(f,s,'Fixed50_50')];constant=logs[(f,s,'Constant15')]
            m.verify_evidence(candidate,base,constant)
            for model in m.BASES:assert candidate.date.equals(logs[(f,s,model)].date)
    frame=pd.read_csv(root/'PER_FOLD_SEED.csv',float_precision='round_trip')
    for r in frame.to_dict('records'):
        x=logs[(r['fold'],r['seed'],r['model'])];metrics=m.e.d.o.ledger_metrics(x)
        for k in m.METRICS:assert np.isclose(metrics[k],r[k],atol=1e-10,rtol=1e-12)
        assert np.isclose(m.verify_book(x).sum(),r['gross_dollar_pnl'],atol=1e-8)
    gate=m.select(frame);assert gate==complete['gate']==json.loads((root/'COST_GATE.json').read_text())
    pairs=pd.read_csv(root/'PAIRED_FOLD_SEED.csv',float_precision='round_trip')
    ci=pd.read_csv(root/'CI.csv',float_precision='round_trip')
    for r in ci.to_dict('records'):
        selected=pairs[pairs.comparator==r['comparator']]
        if str(r['fold'])!='equal_fold':selected=selected[selected.fold==int(r['fold'])]
        assert np.isclose(selected[r['metric']].mean(),r['delta'],atol=1e-9,rtol=1e-10)
    m.csv(doc/'SAVED_VERIFICATION.csv',pd.DataFrame(checks))
    m.verify_hashes(lock['protected']);m.verify_hashes(lock['source']);m.verify_hashes(lock['inputs'])
    m.write(doc/'SAVED_VERIFICATION.json',dict(seconds=time.perf_counter()-started,logs=len(logs),candidate_days=1265,
        status='PASS',independent_vectorized_evidence='PASS',csv_metrics_and_ci_points='PASS',
        protected=len(lock['protected']),historical=m.e.d.o.core.preserve(),finished_at=m.e.d.o.now()))
    for name in ['PER_FOLD_SEED.csv','PER_SEED.csv','SUMMARY.csv','PAIRED_FOLD_SEED.csv','PAIRED_PER_SEED.csv','CI.csv','LOG_MANIFEST.csv','REPLAY_RECEIPT.csv','COST_GATE.json','COMPLETE.json','OPEN.json']:
        m.write(doc/name,(root/name).read_text())
    metrics=['final_wealth','sharpe','sortino','max_drawdown','gross_dollar_pnl','transaction_cost','turnover']
    means=frame.groupby(['fold','model'])[metrics].mean().reset_index()
    per=pd.read_csv(root/'PER_SEED.csv');summary=[]
    for model,g in per.groupby('model'):
        summary.append(dict(model=model,**{k:f'{g[k].mean():.6f} +/- {g[k].std(ddof=1):.6f}' for k in metrics}))
    guards=[]
    for f in [0,1]:
        for k,relation in [('final_wealth','>0'),('sharpe','>=0'),('max_drawdown','>=0')]:
            d=pairs[(pairs.fold==f)&(pairs.comparator=='Fixed50_50')][k]
            guards.append(dict(fold=f,metric=k,mean_candidate_minus_fixed=d.mean(),required=relation,
                seeds_positive=int((d>1e-12).sum()),seeds_negative=int((d< -1e-12).sum())))
    cost=frame.groupby('model').transaction_cost.mean()
    beta=[]
    for f in [0,1]:
        for s in m.CONFIG['seeds']:
            x=logs[(f,s,m.NAME)];active=x.loc[~x.terminal_order_cancelled]
            beta.append(dict(fold=f,seed=s,mean_beta=active.beta.mean(),zero_days=int((active.beta==0).sum()),
                cap_days=int(np.isclose(active.beta,.15,atol=1e-12,rtol=0).sum()),
                beta_changes=int((active.beta.diff().abs()>1e-12).sum()),
                trading_sessions=int((x.cost_dollars>0).sum())))
    m.csv(doc/'BETA_DIAGNOSTIC.csv',pd.DataFrame(beta));m.csv(doc/'GUARD_DELTAS.csv',pd.DataFrame(guards))
    ci20=ci[(ci.block_length==20)&ci.metric.isin(['final_wealth','sharpe','max_drawdown','transaction_cost'])]
    report=f'''# MarginalSleeveEvidence15 — one preregistered development run

**{gate['status']}; INDEPENDENT_TEST_BLOCKED.** Exactly one implementation of the unchanged specification (SHA256 {lock['spec_sha256']}). No training, reselection, grid expansion, candidate2021-2022 run,2023/2024 independent evaluation,2025 opening, Word/Table2 edit or push. Source/config pre-outcome commit: {complete['git_sha']}; OPEN.json binds code/lock/time. Parent dd8e0716fa5877c5aebacc0f3dc29f055a805923; branch research/options-marginal-sleeve-20261016. The25 SF-trained frozen checkpoints are reused; this is not new training and not the historical Table2 configuration.

## Preflight and causality

Read the entire prior REPORT and preregistration before implementation. No formula/threshold/guard/split changes. TIMING_PROTOCOL clarifies event ordering: date labels denote completed close events, not midnight fill timestamps. At d23:30 NY, only intervals completed through close d enter z=net(Constant15)-net(Fixed). An order filling at the next close cannot contribute its return/fee until the following decision. After-fill holdings first earn the next interval. Tests deliberately inject a future completed row (rejected), mutate a current-row net return (only next decision changes), and mutate future market features/prices (past actions/beta/targets invariant). Zero denominator, window20/min5, cap0.15, seed/calendar mismatch, allocation smoothing, terminal and cash/fee arithmetic are checked.

PREFLIGHT_TESTS records20 tests PASS (5 new candidate,6 chronological expert/book,9 numeric self-financing); PREFLIGHT also recomputes saved train-only scaler moments exactly on1198 rows through2019-12-31 and mutates all later features without changing moments. It verifies48/51 ordered features,25 checkpoint identities/hashes/validation-selected epochs, both calendars and options assumed clocks before opening results. This verification does not replace the inference scaler or train any expert. Candidate code is locked before market output. Checkpoint seed matching includes seed44.

Availability remains ASSUMED previous-session quotes,23:00 NY completion /next-session00:00 eligibility,23:30 decision, following-close fill, maximum quote age7 calendar days. Vendor delivery/revision and historical close/adjustment-vintage certification remain UNKNOWN. These tests establish consistency with the declared assumption, not historical point-in-time certification.

## Full same-protocol replay

Five seeds11/22/33/44/55, fold0 execution2020-01-02..2020-06-30 (125 sessions), fold1 execution2020-07-01..2020-12-31 (128), each book starts10000 USD. Each expert is re-queried with private self-financing account feedback. Outer candidate cannot affect independent shadow books, so sequential candidate processing of freshly regenerated branch streams is an exact factorization. No old action/target/beta file drives decisions; historical comparator logs are read only for post-inference parity. Repeated inference is exact for every expert/branch and candidate; all four incumbents exactly match frozen logs. The reused engine also computes its unchanged legacy PositiveEvidence private book internally, but it is not a new candidate or a selection comparison here.

50 saved comparator/candidate logs,1265 candidate days. Per-day logs include beta/evidence window/end/means, decision account, raw/target/executed weights, units, cash, actual order notional and fees. Independently vectorized shifted rolling evidence, saved-book cash/units conservation, fees from drifted holdings, all metric/CI point estimates and input hashes are verified again from saved CSVs. Fee=.001 times gross risky buy/sell notional; risky cap=.70 and per-asset decision movement<=.05 with unchanged smoothing. Terminal cancellation retains units, no fee.

## Each fold and seed — candidate

{frame[frame.model==m.NAME][['fold','seed','sessions',*metrics]].to_markdown(index=False,floatfmt='.9f')}

## All comparator fold means

{means.to_markdown(index=False,floatfmt='.9f')}

## Equal-fold mean +/- sample SD across five seeds

First average the two reset folds within each seed, then sample SD(ddof=1). This does not make seeds independent market histories. SUMMARY.csv also gives separate-fold sample SD.

{pd.DataFrame(summary).to_markdown(index=False)}

## Unchanged guards and stopping decision

{pd.DataFrame(guards).to_markdown(index=False,floatfmt='.12f')}

Exact original gate (candidate-name adapter only):
```json
{json.dumps(gate,indent=2)}
```
Equal-fold/seed costs: candidate {cost[m.NAME]:.12f}, Fixed {cost['Fixed50_50']:.12f}, incumbent Meta {cost['MetaCap0.15']:.12f} USD. Candidate-minus-incumbent {cost[m.NAME]-cost['MetaCap0.15']:.12f}; candidate-minus-Fixed {cost[m.NAME]-cost['Fixed50_50']:.12f}. These ceilings come from this exact replay, not an old rounded USD threshold. Every per-fold guard remains a veto regardless of pooled mean. No secondary contrast rescues a failed guard. No further candidate or threshold is run after this decision.

## Paired differences and uncertainty

PAIRED_FOLD_SEED and PAIRED_PER_SEED retain all40 contrasts against Fixed, Constant15, Meta and OptionsEnsemble; no seed is omitted. CI.csv reports both folds and equal-fold aggregates for blocks10/20/40,2000 draws,RNG11,95%percentile intervals. The same sampled day indices are used for all policies/seeds/comparisons within each fold. Selected block20 display (all block results retained, no choice of favourable block):

{ci20[['fold','comparator','metric','delta','ci_low','ci_high']].to_markdown(index=False,floatfmt='.9f')}

Intervals are conditional on realized fitted-policy return/cost paths; block resampling does not re-query actions, correct repeated model selection or produce an untouched test. Five seeds are not five independent market histories. A favourable point estimate or interval is not an independent superiority claim.

## Accounting interpretation and scope

Gross dollar P&L is summed units_before*(execution_price-previous_price). Terminal wealth-10000 equals gross dollar P&L minus actual fees. This is observed-path accounting, not an isolated causal options effect. Gross compounded wealth is NOT computed by adding total fees to terminal wealth. The gross-dollar-P&L bootstrap derives each draw jointly from reconstructed wealth and fees, preserving their covariance. All models use identical prices/dates/ledger. Dynamic versus Constant15 reflects changed exposures/turnover and score-to-sleeve alignment, not an identified raw-options feature information effect.

Both2020 folds have repeatedly informed development AND the expert validation checkpoint choice (validation2020-01-02..2021-07-27). Results are EXPLORATORY/REUSED_DEVELOPMENT only. No eligible unused options period is established. Independent test still requires authenticated source/rights, delivery/revision receipts, matched SPY/SH/TLT calendar and an audited unused-period access history; quote timestamps alone do not establish delivery. No data acquisition or terms acceptance occurs here.

## Runtime, checksums and rerun

Runner wall time {complete['seconds']:.3f}s, including repeated inference, bootstrap and hash checks; no training. PREFLIGHT.json and SAVED_VERIFICATION.json separately record preflight/test and saved-verification times. CHECKPOINT_AUDIT.csv binds25 selected checkpoint hashes/lineage; CONFIG_LOCK binds source, spec, data/scaler/calendar and {complete['protected']} inherited protected paths. COMPLETE/SAVED_VERIFICATION show373 historical hashes MATCH; prior artifacts and checkpoints preserved. LOG_MANIFEST and OUTPUT_MANIFEST bind every new log/report. No closed2025 payload is parsed.

Run RERUN.ps1 from a clean tree with a NEW output directory; it runs the narrow20-test set and the fixed runner only. No training/alternate grid/holdout path exists in this runner. Final handoff Git SHA is the commit containing this report, distinct from the pre-outcome code SHA above.
'''
    m.write(doc/'REPORT.md',report)
    m.write(doc/'MANUSCRIPT_NOTES.md',f'''# Suggested wording only — Word/Table2 not edited

“In an exploratory analysis of two repeatedly used2020 development windows, the preregistered MarginalSleeveEvidence15 rule was replayed with five matched seeds and frozen self-financing-trained experts. Its unchanged conjunctive performance/cost gate returned {gate['status']}. Full per-fold and per-seed results, including unfavourable contrasts, are reported separately from historical Table2.”

“Results assume prior-session options availability and do not certify historical vendor delivery/revision timing. These windows also participated in expert checkpoint selection; no independent superiority claim is supported. Independent evaluation remains blocked pending an authenticated unused-period data and availability package.”

Use REPORT/CSV for checked numerical values; retain Table2 historical identity. Do not present this as new expert training, an independent validation result, or evidence that raw options features cause the measured differences.
''')
    outputs={str(p):m.sha256(p) for p in [*doc.rglob('*'),*root.rglob('*')] if p.is_file() and p.name!='OUTPUT_MANIFEST.json'}
    m.write(doc/'OUTPUT_MANIFEST.json',outputs)
    print(gate,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('artifacts/options_marginal_sleeve_20261016/run'))
    p.add_argument('--doc',type=Path,default=m.DOC);a=p.parse_args();main(a.root,a.doc)
