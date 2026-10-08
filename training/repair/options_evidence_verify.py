"""Checkpoint re-query and independent saved-action replay of every diagnostic log."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import options_evidence as d
from training.repair.options_cap_study import coordinate,write,csv,constraints,SOURCE
from training.repair.options_v2 import verify_hashes
from training.v1.local_data import sha256
from training.v1.statistics import METRICS

def equal(a,b):
    for c in ['previous_value','next_value','gross_return','net_return','cost_fraction','cost_dollars','turnover']:
        np.testing.assert_allclose(a[c],b[c],atol=1e-10,rtol=1e-12)
    for c in ['previous_weights','target_weights','executed_weights']:
        np.testing.assert_allclose(np.stack(a[c]),np.stack(b[c]),atol=1e-12,rtol=1e-12)
    assert pd.DatetimeIndex(a.date).equals(pd.DatetimeIndex(b.date))

def verify(root,lock_path):
    started=time.perf_counter();torch.set_num_threads(1);sha=d.o.core.clean_sha();lock=json.loads(lock_path.read_text())
    verify_hashes(lock['source']);verify_hashes(lock['protected'])
    assert pd.Timestamp(json.loads((root/'OPEN.json').read_text())['opened_at'])>pd.Timestamp(lock['locked_at'])
    panel,*_=d.o.load(SOURCE);manifest=pd.read_csv(root/'LOG_MANIFEST.csv');checks=[];action_changes=[]
    traces=pd.read_csv(root/'ACCOUNT_TRACE.csv');results=pd.read_csv(root/'PER_FOLD_SEED.csv')
    for fold in d.FOLDS:
        for seed in d.o.SEEDS:
            def env(model='DQN'):
                e=d.o.environment(panel,fold['start'],fold['end'],seed,'independent_replay',model);e.fold=fold['fold'];return e
            def saved(model):
                row=manifest.loc[(manifest.fold==fold['fold'])&(manifest.seed==seed)&(manifest.model==model)].iloc[0]
                assert sha256(row.path)==row.sha256
                return d.load_log(row.path)
            logs={}
            for model in d.o.ALGORITHMS:
                original=saved(model);e=env(model);e.reset()
                for action in original.action_index:e.step(int(action))
                logs[model]=d.o.ledger_frame(e.rows)
                neural=d.o.core.evaluate(env(model),d.agent_for(env(model),model,seed),d.o.ALGORITHMS[model])
                equal(original,neural);np.testing.assert_array_equal(original.action_index,neural.action_index)
            logs['Fixed50_50']=coordinate(env(),logs['AC'],logs['DQN'])
            logs['OptionsEnsemble']=coordinate(env(),logs['OptionsPPO'],logs['OptionsDQN'])
            logs['MetaCap0.15']=coordinate(env(),logs['Fixed50_50'],logs['OptionsEnsemble'],.15)
            logs['Constant15']=d.constant(env(),logs['Fixed50_50'],logs['OptionsEnsemble'])
            for model,weights in d.STATIC.items():
                e=env();e.reset()
                while not e.done:e.step(weights)
                logs[model]=d.o.ledger_frame(e.rows)
            for model in d.BASES:
                replay,trace=d.online(env,seed,model,True);logs['Feedback_'+model]=replay
                old=traces.loc[(traces.fold==fold['fold'])&(traces.seed==seed)&(traces.ensemble==model)].reset_index(drop=True)
                np.testing.assert_array_equal(old.action,trace.action)
                for c in ['private_account','supplied_account','outer_previous_weights','expert_target','expert_smoothed']:
                    np.testing.assert_allclose(np.stack(old[c].map(json.loads)),np.stack(trace[c]),atol=1e-12,rtol=1e-12)
                for expert in ['AC','DQN','OptionsPPO','OptionsDQN']:
                    x=trace[trace.model==expert].reset_index(drop=True);a=saved(expert)
                    action_changes.append(dict(fold=fold['fold'],seed=seed,ensemble=model,expert=expert,
                        changed_actions=int(np.sum(x.action.to_numpy()!=a.action_index.to_numpy())),sessions=len(a)))
            for model,replay in logs.items():
                original=saved(model);equal(original,replay);constraints(original)
                assert original.seed.eq(seed).all() and original.fold.eq(fold['fold']).all()
                assert (pd.to_datetime(original.quote_session)<pd.to_datetime(original.decision_cutoff)).all()
                assert (pd.to_datetime(original.available_at_assumed,utc=True)<=pd.to_datetime(original.decision_time,utc=True)).all()
                metrics=d.o.ledger_metrics(original);r=results.loc[(results.fold==fold['fold'])&(results.seed==seed)&(results.model==model)].iloc[0]
                for k in METRICS:np.testing.assert_allclose(r[k],metrics[k],atol=1e-10,rtol=1e-12)
                checks.append(dict(fold=fold['fold'],seed=seed,model=model,sessions=len(original),status='PASS'))
            print('verified',fold['fold'],seed,flush=True)
    summary=pd.read_csv(root/'SUMMARY.csv');perseed=results.groupby(['model','seed'])[list(METRICS)].mean()
    for r in summary.itertuples():
        x=perseed.loc[r.model,r.metric];np.testing.assert_allclose([r.mean,r.sample_sd],[x.mean(),x.std(ddof=1)],atol=1e-10,rtol=1e-12)
    csv(root/'REPLAY_CHECKS.csv',pd.DataFrame(checks));csv(root/'ACCOUNT_ACTION_CHANGES.csv',pd.DataFrame(action_changes))
    write(root/'REPLAY_RECEIPT.json',dict(git_sha=sha,seconds=time.perf_counter()-started,finished_at=d.o.now(),status='PASS',
        diagnostic_logs=len(checks),neural_expert_passes=50,feedback_ensemble_passes=40,lock_sha256=sha256(lock_path)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();verify(a.output,a.lock)
