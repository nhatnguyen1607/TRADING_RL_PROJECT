"""Saved-output verification and report, no fitting or candidate reselection."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import train_only_netgate as g


def report(root,doc):
    start=time.perf_counter();m=g.m
    complete=json.loads((root/'COMPLETE.json').read_text());lock=json.loads(g.LOCK.read_text())
    registry=json.loads((root/'GATE_REGISTRY_LOCK.json').read_text());identity=m.sha256(g.LOCK)
    assert registry['identity']==identity
    selected={};fit_checks=[]
    for fit in registry['fits']:
        m.verify_hashes(fit['outputs']);seed=fit['seed'];cp=torch.load(fit['checkpoint'],weights_only=False,map_location='cpu')
        assert cp['seed']==seed and cp['identity']==identity
        history=json.loads((root/f'fit_seed{seed}'/'HISTORY.json').read_text())
        best=max(history,key=lambda r:r['validation']['final_wealth'])
        assert best['step']==fit['best_step']==cp['step'] and len(history)==21
        assert 'state' in cp['optimizer'] and 'param_groups' in cp['optimizer']
        scaler=json.loads(Path(fit['scaler']).read_text());assert scaler['fit_count']==916
        assert pd.Timestamp(scaler['fit_execution_end'])==pd.Timestamp('2018-12-31')
        stream=json.loads((root/f'fit_seed{seed}'/'fit_stream.json').read_text())
        assert g.scaler_fit(stream)==scaler
        for period,count in [('fit',916),('validation',252)]:
            x=m.load(root/f'fit_seed{seed}'/f'SELECTED_{period}.csv');m.verify_book(x);assert len(x)==count
            if period=='validation':assert m.e.d.o.ledger_metrics(x)['final_wealth']==best['validation']['final_wealth']
        parity=pd.read_csv(root/f'fit_seed{seed}'/'PARITY.csv')
        assert (parity.filter(like='_max_abs_difference').to_numpy()==0).all()
        selected[seed]=(np.array(cp['theta']),scaler)
        fit_checks.append(dict(seed=seed,best_step=best['step'],fit_objective=best['fit_objective'],
            validation_wealth=best['validation']['final_wealth'],validation_sharpe=best['validation']['sharpe'],
            seconds=fit['seconds'],checkpoint=fit['checkpoint'],sha256=fit['checkpoint_sha256'],
            theta=json.dumps(cp['theta']),parity='EXACT_ZERO',optimizer='PASS',fit_scaler='916_FIT_ROWS_ONLY'))
    manifest=pd.read_csv(root/'LOG_MANIFEST.csv');logs={};checks=[];beta=[]
    for r in manifest.to_dict('records'):
        assert m.sha256(r['path'])==r['sha256'];x=m.load(r['path']);gross=m.verify_book(x)
        assert len(x)==[125,128][r['fold']] and x.seed.eq(r['seed']).all() and x.fold.eq(r['fold']).all()
        assert pd.to_datetime(x.date).dt.year.eq(2020).all()
        for _,row in x.iterrows():m.e.validate_clock(row,pd.Timestamp(row.decision_cutoff))
        logs[(r['fold'],r['seed'],r['model'])]=x
        checks.append(dict(fold=r['fold'],seed=r['seed'],model=r['model'],sessions=len(x),hash='PASS',ledger='PASS',clock='ASSUMED_PASS'))
        if r['model']==g.NAME:
            theta,scaler=selected[r['seed']]
            z=(np.stack(x.gate_inputs)-scaler['mean'])/scaler['scale']
            logits=z@theta[:4]+theta[4];expected=.15/(1+np.exp(-logits))
            np.testing.assert_allclose(x.beta,expected,atol=1e-15,rtol=0)
            active=x.loc[~x.terminal_order_cancelled]
            beta.append(dict(fold=r['fold'],seed=r['seed'],mean_beta=active.beta.mean(),min_beta=active.beta.min(),max_beta=active.beta.max(),
                beta_changes=int((active.beta.diff().abs()>1e-12).sum()),trading_sessions=int((x.cost_dollars>0).sum())))
    # Recompute each saved policy's fourth input ONLY from saved completed incumbent rows.
    raw=pd.read_parquet(m.OLD/'panel.parquet');timeline=pd.read_csv(m.OLD/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    for f in [0,1]:
        for s in g.CONFIG['seeds']:
            x=logs[(f,s,g.NAME)];base=m.e.Book();opt=m.e.Book()
            for i,row in x.iterrows():
                features,_=g.feature_row(raw,timeline.loc[pd.Timestamp(row.decision_cutoff)],row.decision_cutoff,base,opt)
                np.testing.assert_array_equal(features,row.gate_inputs)
                assert row.score_history_count==i
                base.rows.append(logs[(f,s,'Fixed50_50')].iloc[i].to_dict());opt.rows.append(logs[(f,s,'OptionsEnsemble')].iloc[i].to_dict())
            for model in m.BASES:assert x.date.equals(logs[(f,s,model)].date)
    frame=pd.read_csv(root/'PER_FOLD_SEED.csv',float_precision='round_trip')
    for r in frame.to_dict('records'):
        x=logs[(r['fold'],r['seed'],r['model'])];metric=m.e.d.o.ledger_metrics(x)
        for k in m.METRICS:assert np.isclose(metric[k],r[k],atol=1e-10,rtol=1e-12)
        assert np.isclose(m.verify_book(x).sum(),r['gross_dollar_pnl'],atol=1e-8)
    gate=g.select(frame);assert gate==complete['gate']
    pairs=pd.read_csv(root/'PAIRED_FOLD_SEED.csv');ci=pd.read_csv(root/'CI.csv')
    for r in ci.to_dict('records'):
        selected_pairs=pairs[pairs.comparator==r['comparator']]
        if str(r['fold'])!='equal_fold':selected_pairs=selected_pairs[selected_pairs.fold==int(r['fold'])]
        assert np.isclose(selected_pairs[r['metric']].mean(),r['delta'],atol=1e-9,rtol=1e-10)
    for key in ['source','inputs','protected']:m.verify_hashes(lock[key])
    m.csv(doc/'GATE_CHECKPOINT_AUDIT.csv',pd.DataFrame(fit_checks));m.csv(doc/'SAVED_CHECKS.csv',pd.DataFrame(checks));m.csv(doc/'BETA_DIAGNOSTIC.csv',pd.DataFrame(beta))
    m.write(doc/'VERIFICATION.json',dict(status='PASS',seconds=time.perf_counter()-start,finished_at=m.e.d.o.now(),
        historical=m.e.d.o.core.preserve(),protected=len(lock['protected']),logs=50,candidate_days=1265,
        gate_checkpoints=5,frozen_expert_checkpoints=25,parity='ZERO_FULL_FIT_AND_VALIDATION_ALL5_SEEDS',
        future_inputs='SAVED_FEATURES_AND_PRIOR_SCORE_RECOMPUTED_PASS',optimizer_and_selection='PASS'))
    for name in ['PER_FOLD_SEED.csv','PER_SEED.csv','SUMMARY.csv','PAIRED_FOLD_SEED.csv','PAIRED_PER_SEED.csv','CI.csv',
        'LOG_MANIFEST.csv','EVALUATION_RECEIPT.csv','COST_GATE.json','COMPLETE.json','TRAIN_OPEN.json','EVALUATION_OPEN.json','GATE_REGISTRY_LOCK.json']:
        m.write(doc/name,(root/name).read_text())
    metrics=['final_wealth','sharpe','sortino','max_drawdown','gross_dollar_pnl','transaction_cost','turnover','beta_mean']
    means=frame.groupby(['fold','model'])[metrics].mean().reset_index();per=pd.read_csv(root/'PER_SEED.csv')
    summary=pd.DataFrame([dict(model=model,**{k:f'{sub[k].mean():.6f} +/- {sub[k].std(ddof=1):.6f}' for k in metrics}) for model,sub in per.groupby('model')])
    guards=[]
    for fold in [0,1]:
        sub=pairs[(pairs.fold==fold)&(pairs.comparator=='Fixed50_50')]
        for k in ['final_wealth','sharpe','max_drawdown']:
            guards.append(dict(fold=fold,metric=k,mean_delta=sub[k].mean(),positive_seeds=int((sub[k]>1e-12).sum()),negative_seeds=int((sub[k]<-1e-12).sum())))
    m.csv(doc/'GUARD_DELTAS.csv',pd.DataFrame(guards));cost=frame.groupby('model').transaction_cost.mean()
    ci20=ci[(ci.block_length==20)&ci.metric.isin(['final_wealth','sharpe','max_drawdown','transaction_cost'])]
    text=f'''# TrainOnlyNetGate15 — single preregistered development experiment

**{gate['status']}; INDEPENDENT_TEST_BLOCKED.** Five gate fits, exactly one five-seed/two-fold2020 evaluation after checkpoint registry lock. No expert retraining, feature addition, new grid,2021-2022 candidate evaluation,2023/2024 independent test,2025 opening, Word/Table2 edit or push. Source/spec/config commit {complete['git_sha']}; parent dda402143fec32e8036e7aad721a01174ec6412d; branch research/options-train-only-netgate-20261017. Source hash lock and TRAIN_OPEN precede fitting; GATE_REGISTRY_LOCK precedes EVALUATION_OPEN.

## Mechanism and protocol

Exactly4 inputs: three original options Z20 features plus prior options-minus-base rolling score. Beta=.15*sigmoid(4 normalized inputs dot weights + bias), five parameters, no hidden layer. Window20/min5 score uses completed private-book net returns and turnover only. Warmup score0 still uses the same sigmoid; no alternative rule. Fit normalization ONLY on916 gate-fit decision rows (2015-05-13..2018-12-31 executions). Gate-validation is252 sessions in2019, separately reset. Adam float64/lr.01/20 updates/L2.0001; central difference h.0001 of exact net objective; max validation net terminal wealth among steps0..20, earliest tie. All choices locked before gate fitting; no2020 gate hyperparameter/scaler/checkpoint selection.

This nested gate split is within the OLD expert TRAIN. Expert scaler still uses1198 rows through2019, experts themselves include2019 training and were selected using2020-01-02..2021-07-27. Hence2019 is not expert-out-of-sample and2020 retains inherited expert-selection and repeated-development dependence. TrainOnly describes new gate optimization only; it does not make the whole frozen-expert stack historically prospective or independent.

## Exact net training versus cached private trajectories

J=-252/N*log(candidate terminal NET equity/10000)+.0001*sum(theta^2). Each finite-difference perturbation replays the candidate's own beta, smoothing, drifted-holding trades, fees, cash and units. There is NO gross-return proxy, labelled optimal-beta regression, fixed candidate action/target path or differentiable surrogate ledger. Finite differences approximate gradients of a nonsmooth objective; optimization is not guaranteed globally optimal.

Only independent private expert/Fixed/Options proposals are cached. Expert actions are generated with their own changing self-financing accounts; outer gate parameters cannot change those accounts under the frozen protocol. Because the original e.rollout has no outer callback, a new synchronous orchestration reuses the SAME environment/action/Book/score/transition functions; private branches/actions must match e.rollout exactly. Synthetic varied-parameter tests check this before fitting. Selected FULL916-session fit and252-session validation paths of EVERY seed were then compared against fresh simultaneous expert re-query: all equity, fee, beta and target differences exactlyZERO. This measured equality is conditional on the private-book contract and does not apply to a system where expert states receive outer-account feedback. All such checks passed BEFORE evaluation opened. Source/CP/stream hashes bind these comparisons; selected logs and private action/account receipts are retained per seed.

## Preflight and timeline

27 narrow tests PASS (7 new gate tests,6 e2e,9 numeric self-financing,5 previous marginal evidence). Tests deliberately inject unavailable quotes/release times and future score rows; the pipeline rejects them. Current-row outcomes cannot affect current inputs/targets; future feature mutation leaves past decisions unchanged. A deliberately discontinuous-price test first exposed the expected ledger rejection; its fixture was split into rejection and valid-prefix assertions before preflight lock. No market gate outcome informed that test change. Numeric gradient direction, exact net objective including fees, seed reproducibility, beta/cap/delta, terminal and cash conservation pass. During the first technical training attempt, inspection found numpy integer/boolean stream metadata serialized as strings. The run was stopped BEFORE any2020 evaluation, preserved under run/, and a lossless native-type conversion plus JSON roundtrip/replay test was committed and relocked. No formula, optimizer, split, threshold or selection criterion changed; restart uses identical seeds/configuration. AMENDMENT_NATIVE_TYPES and its receipt document this technical restart, including preserved checkpoints and runtime limits. Only run_native_types is the completed result; no cherry-picking between attempts.

Expert scaler train-only moments are recomputed exactly for verification, future-feature mutation cannot change them; it is not replaced. All25 frozen CP hashes/seed/epoch identities and prior selection criteria match. Four chronological intervals have916/252/125/128 executions. Each gate scaler is reverified from stored fit inputs; all selected optimizer/checkpoint and validation histories pass saved audit.

At decision d23:30 New York, close d and modeled fees are complete. Score uses intervals through d, never next-close d+1 outcomes. Three options features at d retain strictly earlier quote session, original quote clock, assumed23:00 completion/next-SPY-session00:00 eligibility, age<=7days. The assumed availability contract is checked per decision. Vendor delivery/revision remains UNKNOWN; quote timestamps are not vendor receipts. Adjusted-price retrieval-vintage and historical close timing assumptions remain. No historical point-in-time certification.

## Selected gate checkpoints and fit runtime

{pd.DataFrame(fit_checks)[['seed','best_step','fit_objective','validation_wealth','validation_sharpe','seconds','parity']].to_markdown(index=False,floatfmt='.9f')}

Complete optimizer state and history saved at each step; deterministic training can resume after the last completed step. Initial step0 is allowed by preregistration, not a separately searched model. All5 seed-specific gate checkpoints/scalers were locked before2020 evaluation; no failed seed replacement.

## Candidate by fold and seed

{frame[frame.model==g.NAME][['fold','seed','sessions',*metrics]].to_markdown(index=False,floatfmt='.9f')}

## All comparator fold means

{means.to_markdown(index=False,floatfmt='.9f')}

## Equal-fold-within-seed mean +/- sample SD(ddof1)

{summary.to_markdown(index=False)}

SUMMARY.csv also retains separate-fold sample SD. Five seeds are not five market histories; separately reset folds are not independent tests. Each book starts10000 USD, same SPY/SH/TLT prices, decision/fill schedule, fee.001, risky cap.70, movement.05, unchanged decrease-first smoothing and terminal cancellation. All4 incumbents exactly match previously frozen logs; no old log drives the new policy.50 daily logs and1265 candidate days are saved and independently checked.

## Unchanged conjunctive gate

{pd.DataFrame(guards).to_markdown(index=False,floatfmt='.12f')}

```json
{json.dumps(gate,indent=2)}
```

Equal-fold/seed cost USD: candidate {cost[g.NAME]:.12f}; Fixed {cost['Fixed50_50']:.12f}; Meta incumbent {cost['MetaCap0.15']:.12f}. Candidate-minus-Meta {cost[g.NAME]-cost['MetaCap0.15']:.12f}. Per-fold mean wealth>Fixed, Sharpe>=Fixed and signed MDD>=Fixed remain separate vetoes; costs must be<=BOTH Fixed and same-run Meta, tolerance1e-12. No old rounded USD ceiling or pooled-mean rescue. Verdict above is final; no further parameter/period exploration.

## Paired uncertainty and accounting

PAIRED_FOLD_SEED includes every seed/fold against Fixed, Constant15, Meta and Options; CI.csv includes shared-day moving blocks10/20/40,2000 draws,RNG11,95%percentile intervals, both folds and equal-fold aggregation. Block20 display (all blocks reported, no block selection):

{ci20[['fold','comparator','metric','delta','ci_low','ci_high']].to_markdown(index=False,floatfmt='.9f')}

CI is conditional on fitted realized paths, not a fresh policy rerun on resampled markets, selection correction or independent superiority proof. Gross dollar P&L=sum(units_before*price_change), and net wealth change=P&L-fees. Adding fees to terminal wealth does NOT yield a zero-cost policy or gross compounded wealth. The paired gross-dollar-P&L CI uses joint reconstructed wealth and cost draws; it is observed-path accounting, not causal raw-options information attribution. Candidate beta distribution/change counts are in BETA_DIAGNOSTIC and every daily log.

## Evidence and reproducibility

Runner reported runtime {complete['seconds']:.3f}s, including all fits, joint parity, one evaluation, bootstrap and input checks; per-fit/step runtimes retained. PREFLIGHT and VERIFICATION provide separate test/saved-audit runtimes.373 original hashes,25 frozen SF checkpoint hashes and {complete['protected']} protected paths MATCH. New5 gate checkpoints are separate from old25 experts. CONFIG_LOCK, CHECKPOINT_AUDIT, GATE_CHECKPOINT_AUDIT, LOG_MANIFEST and output manifest bind provenance. No old artifact changed.

Use RERUN_NATIVE_TYPES.ps1 with a NEW directory; it tests then executes the sole locked protocol under CONFIG_LOCK_NATIVE_TYPES.json. The initial RERUN.ps1/CONFIG_LOCK.json are preserved technical-attempt evidence. Report command: python -m training.repair.train_only_netgate_report --root NEW_RUN --doc NEW_REPORT. Training resumes only completed steps under identical identity; an evaluation-opening receipt cannot be overwritten or silently reopened. Final Git handoff SHA is the commit containing this report, distinct from the locked source SHA above.

INDEPENDENT_TEST_BLOCKED persists: vendor delivery/revision/rights and an audited unused common options/equity interval are still absent.2023/2024 are not assumed independent and2025 stays closed. Any favourable result is DEVELOPMENT_CANDIDATE_ONLY, not paper evidence of confirmed superiority; any failed guard is NO_CANDIDATE. Word/Table2 unchanged.
'''
    m.write(doc/'REPORT.md',text)
    m.write(doc/'MANUSCRIPT_NOTES.md',f'''# Wording only; no Word/Table2 changes

“A preregistered five-parameter TrainOnlyNetGate15 was fitted to the net returns of its own self-financing portfolio using a subdivision of the original training period. Across five matched seeds and two reused2020 development folds, the unchanged conjunctive performance/cost criterion returned {gate['status']}. Full results, including negative seed/fold contrasts, are reported separately from historical Table2.”

“Although new gate optimization excluded2020, the frozen expert checkpoints had previously used2020 for selection. Results are exploratory, not independent validation. Private-trajectory caching was verified against full synchronous expert/account re-query; this equivalence relies on independent private expert books. Options availability is assumed; vendor delivery/revision remains unknown.”
''')
    paths=[p for p in [*doc.rglob('*'),*root.rglob('*')] if p.is_file() and '__pycache__' not in p.parts and p.name!='OUTPUT_MANIFEST.json']
    m.write(doc/'OUTPUT_MANIFEST.json',{str(p):m.sha256(p) for p in paths})
    print(gate,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=g.ROOT);p.add_argument('--doc',type=Path,default=g.DOC)
    a=p.parse_args();report(a.root,a.doc)
