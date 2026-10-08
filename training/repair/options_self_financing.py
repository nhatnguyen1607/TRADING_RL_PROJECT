"""Matched frozen-target accounting replay; no policy or beta re-selection."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import options_evidence as d
from training.repair import options_positive_evidence as candidate
from training.repair.self_financing import transition
from training.repair.options_cap_study import SOURCE,write,csv
from training.repair.options_v2 import verify_hashes
from training.repair.shared_bootstrap import paired_many
from training.v1.local_data import sha256
from training.v1.statistics import METRICS

PARENT=Path('artifacts/options_evidence_20261008/candidate')
MODELS=['Fixed50_50','MetaCap0.15','Constant15','OptionsEnsemble','PositiveEvidence15']
CONFIG=dict(parent='7e34d5463d5e532ce189f551ea4b786af9b35c0b',models=MODELS,seeds=d.o.SEEDS,folds=d.FOLDS,
    replay='FROZEN_POST_SMOOTHING_TARGET_PATHS_AND_BETA_NOT_REQUERIED',fee=.001,initial_cash=10000.,
    target_equity='POST_FEE',cash_interest=0.,cap=.7,delta=.05,terminal='CANCEL_NO_TRADE_KEEP_UNITS_AND_CASH',
    price='INHERITED_ADJUSTED_CLOSE_UNITS_NO_SEPARATE_DIVIDENDS',turnover='ABS_TRADED_NOTIONAL / PRETRADE_EQUITY',
    cost_gate=candidate.CONFIG,bootstrap=dict(blocks=[10,20,40],samples=2000,seed=11),scope='ALREADY_SEEN_2020_DEVELOPMENT_ACCOUNTING_COUNTERFACTUAL')

def replay(panel,source):
    cash=10000.;units=np.zeros(3);rows=[]
    dates=pd.DatetimeIndex(source.date);cutoffs=pd.DatetimeIndex(source.decision_cutoff)
    if dates.has_duplicates or not dates.is_monotonic_increasing or not (cutoffs<dates).all():raise ValueError('Invalid timeline')
    if not dates[:-1].equals(cutoffs[1:]):raise ValueError('Discontinuous sessions')
    prices=panel[['Close_SPY','Close_SH','Close_TLT']]
    for i,old in source.iterrows():
        target=np.asarray(old.executed_weights);cancel=bool(old.terminal_order_cancelled)
        if cancel!=(i==len(source)-1):raise ValueError('Terminal cancellation mismatch')
        cash,units,row=transition(cash,units,prices.loc[cutoffs[i]],prices.loc[dates[i]],target,.001,cancel)
        for col in ['date','decision_cutoff','execution_date','quote_session','available_at_assumed','decision_time','quote_time_min','quote_time_max','seed','fold']:
            row[col]=old[col]
        row.update(frozen_target_weights=target.tolist(),legacy_previous_weights=old.previous_weights,
            legacy_turnover=float(old.turnover),legacy_cost=float(old.cost_dollars),legacy_equity=float(old.next_value),
            beta=float(old.beta) if 'beta' in old else float(old.outer_beta) if 'outer_beta' in old else np.nan,
            accounting='SELF_FINANCING_ADJUSTED_PRICE_UNITS',policy_feedback='FROZEN_LEGACY_PROPOSALS')
        if not cancel:
            np.testing.assert_allclose(row['executed_weights'],target,atol=1e-12,rtol=1e-12)
            assert np.max(abs(target-np.asarray(old.previous_weights)))<=.05+1e-10
        assert abs(row['cashflow_residual'])<1e-8 and abs(row['equity_residual'])<1e-8
        rows.append(row)
    result=pd.DataFrame(rows);d.o.ledger_metrics(result)
    assert (pd.to_datetime(result.quote_session)<pd.to_datetime(result.decision_cutoff)).all()
    assert (pd.to_datetime(result.available_at_assumed,utc=True)<=pd.to_datetime(result.decision_time,utc=True)).all()
    return result

def export(path,log):
    x=log.copy()
    for col in x:
        if isinstance(x[col].iloc[0],(list,np.ndarray)):x[col]=x[col].map(lambda v:json.dumps(np.asarray(v).tolist()))
    csv(path,x);saved=pd.read_csv(path,float_precision='round_trip');d.o.ledger_metrics(saved)
    np.testing.assert_array_equal(saved.next_value,log.next_value)

def run(root,lock_path):
    started=time.perf_counter();sha=d.o.core.clean_sha();lock=json.loads(lock_path.read_text())
    assert lock['config']==CONFIG;verify_hashes(lock['source']);verify_hashes(lock['protected'])
    write(root/'OPEN.json',dict(git_sha=sha,opened_at=d.o.now(),lock_sha256=sha256(lock_path)))
    panel,*_=d.o.load(SOURCE);records=[];logs={};manifest=[];checks=[]
    for fold in d.FOLDS:
        for seed in d.o.SEEDS:
            for model in MODELS:
                path=PARENT/'logs'/f'fold{fold["fold"]}_{model}_seed{seed}.csv'
                assert sha256(path)==lock['protected'][str(path)]
                original=d.load_log(path)
                assert original.seed.eq(seed).all() and original.fold.eq(fold['fold']).all()
                expected=panel.loc[fold['start']:fold['end']].index
                assert pd.DatetimeIndex(original.date).equals(expected)
                result=replay(panel,original);again=replay(panel,original)
                np.testing.assert_array_equal(result.next_value,again.next_value)
                # Independently check every stored cash/unit/trade identity.
                for row in result.itertuples():
                    q0=np.asarray(row.units_before);q1=np.asarray(row.units_after);p=np.asarray(row.execution_prices);trade=np.asarray(row.trade_dollars)
                    np.testing.assert_allclose((q1-q0)*p,trade,atol=1e-9,rtol=1e-12)
                    np.testing.assert_allclose(row.cash_before-trade.sum()-.001*abs(trade).sum(),row.cash_after,atol=1e-9,rtol=1e-12)
                    np.testing.assert_allclose(row.cash_after+q1@p,row.next_value,atol=1e-9,rtol=1e-12)
                out=root/'logs'/f'fold{fold["fold"]}_{model}_seed{seed}.csv';export(out,result)
                manifest.append(dict(fold=fold['fold'],seed=seed,model=model,path=str(out),sha256=sha256(out),source_log=str(path),source_hash=sha256(path)))
                checks.append(dict(fold=fold['fold'],seed=seed,model=model,sessions=len(result),status='PASS',max_cash_residual=result.cashflow_residual.abs().max(),max_equity_residual=result.equity_residual.abs().max()))
                for label,log in [('LEGACY',original),('SELF_FINANCING',result)]:
                    records.append(dict(fold=fold['fold'],seed=seed,model=model,ledger=label,**d.o.ledger_metrics(log)))
                    logs[(fold['fold'],seed,model+'_'+label)]=log
            print('replayed',fold['fold'],seed,flush=True)
    result=pd.DataFrame(records);csv(root/'PER_FOLD_SEED.csv',result)
    perseed=result.groupby(['ledger','model','seed'])[list(METRICS)].mean().reset_index();csv(root/'PER_SEED.csv',perseed)
    csv(root/'SUMMARY.csv',pd.DataFrame([dict(ledger=l,model=m,metric=k,mean=g[k].mean(),sample_sd=g[k].std(ddof=1)) for (l,m),g in perseed.groupby(['ledger','model']) for k in METRICS]))
    new=result[result.ledger=='SELF_FINANCING'];old=result[result.ledger=='LEGACY'];keys=['fold','seed','model']
    delta=new.set_index(keys)[list(METRICS)]-old.set_index(keys)[list(METRICS)]
    csv(root/'ACCOUNTING_DELTA_FOLD_SEED.csv',delta.reset_index());csv(root/'ACCOUNTING_DELTA_PER_SEED.csv',delta.groupby(['model','seed']).mean().reset_index())
    paired=[]
    for fold in d.FOLDS:
        for seed in d.o.SEEDS:
            frame=new[(new.fold==fold['fold'])&(new.seed==seed)].set_index('model')
            for model in MODELS:
                for comparator in ['Fixed50_50','MetaCap0.15']:
                    if model!=comparator:paired.append(dict(fold=fold['fold'],seed=seed,model=model,comparator=comparator,**{k:frame.loc[model,k]-frame.loc[comparator,k] for k in METRICS}))
    pairs=pd.DataFrame(paired);csv(root/'PAIRED_FOLD_SEED.csv',pairs);csv(root/'PAIRED_PER_SEED.csv',pairs.groupby(['model','comparator','seed'])[list(METRICS)].mean().reset_index())
    comparison=[(m+'_SELF_FINANCING',m+'_LEGACY') for m in MODELS]+[('PositiveEvidence15_SELF_FINANCING',m+'_SELF_FINANCING') for m in MODELS if m!='PositiveEvidence15']
    csv(root/'CI.csv',paired_many(logs,comparison));csv(root/'LOG_MANIFEST.csv',pd.DataFrame(manifest));csv(root/'REPLAY_RECEIPT.csv',pd.DataFrame(checks))
    selection=dict(legacy=candidate.select(old),self_financing=candidate.select(new),thresholds='UNCHANGED; same reference models under each ledger; no numerical ceiling retuned')
    write(root/'COST_GATE.json',selection);verify_hashes(lock['protected'])
    write(root/'COMPLETE.json',dict(status='PASS_WITH_LIMITATIONS',selection=selection,seconds=time.perf_counter()-started,finished_at=d.o.now(),git_sha=sha,historical=d.o.core.preserve(),protected_files=len(lock['protected']),replayed_logs=50,deterministic_passes=100,lockbox_2025='CLOSED'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();run(a.output,a.lock)
