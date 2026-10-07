"""Independent saved-action/ledger round trips for the frozen v2 development study."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import options_assumed as o
from training.repair.options_v2 import CONFIG,SOURCE,coordinate,gate,verify_hashes
from training.repair.options_cap_study import constraints,write,csv
from training.v1.local_data import sha256
from training.v1.statistics import METRICS

def verify(root,lock_path):
    start=time.perf_counter();sha=o.core.clean_sha();lock=json.loads(lock_path.read_text())
    verify_hashes(lock['frozen']);verify_hashes(lock['protected'])
    opened=json.loads((root/'OPEN_RECEIPT.json').read_text())
    if pd.Timestamp(opened['opened_at'])<=pd.Timestamp(lock['locked_at']):raise ValueError('Opened before lock')
    panel,cfg,s,m=o.load(SOURCE);manifest=pd.read_csv(root/'LOG_MANIFEST.csv');results=pd.read_csv(root/'PER_FOLD_SEED.csv');receipts=[]
    for fold in CONFIG['folds']:
        for seed in o.SEEDS:
            def env(model='DQN'):
                e=o.environment(panel,fold['start'],fold['end'],seed,'action_log_replay',model);e.fold=fold['fold'];return e
            def saved(model):
                row=manifest.loc[(manifest.fold==fold['fold'])&(manifest.seed==seed)&(manifest.model==model)].iloc[0]
                if sha256(row.path)!=row.sha256:raise ValueError('Log changed')
                log=pd.read_csv(row.path,float_precision='round_trip')
                for c in ['previous_weights','target_weights','executed_weights']:log[c]=log[c].map(json.loads)
                return log
            logs={}
            for model in o.ALGORITHMS:
                original=saved(model);e=env(model);e.reset()
                for action in original.action_index:e.step(int(action))
                if not e.done:raise ValueError('Incomplete expert action sequence')
                logs[model]=o.ledger_frame(e.rows)
            logs['Fixed50_50']=coordinate(env(),logs['AC'],logs['DQN'])
            logs['OptionsEnsemble']=coordinate(env(),logs['OptionsPPO'],logs['OptionsDQN'])
            logs['MetaCap0.15']=coordinate(env(),logs['Fixed50_50'],logs['OptionsEnsemble'],.15)
            for h in CONFIG['horizons']:logs[f'V2_H{h}']=gate(env(),logs['Fixed50_50'],logs['OptionsEnsemble'],h)
            for model,replay in logs.items():
                original=saved(model)
                for col in ['previous_value','next_value','gross_return','net_return','cost_fraction','cost_dollars','turnover']:
                    np.testing.assert_array_equal(original[col],replay[col])
                for col in ['previous_weights','target_weights','executed_weights']:np.testing.assert_array_equal(np.stack(original[col]),np.stack(replay[col]))
                if model.startswith('V2_'):np.testing.assert_array_equal(original.beta,replay.beta)
                if not original.seed.eq(seed).all() or not original.fold.eq(fold['fold']).all():raise ValueError('Lineage mismatch')
                if not pd.DatetimeIndex(original.date).equals(pd.DatetimeIndex(replay.date)):raise ValueError('Calendar mismatch')
                assert (pd.to_datetime(original.quote_session)<pd.to_datetime(original.decision_cutoff)).all()
                assert (pd.to_datetime(original.available_at_assumed,utc=True)<=pd.to_datetime(original.decision_time,utc=True)).all()
                constraints(original);metrics=o.ledger_metrics(original)
                row=results.loc[(results.fold==fold['fold'])&(results.seed==seed)&(results.model==model)].iloc[0]
                for k in METRICS:np.testing.assert_allclose(row[k],metrics[k],rtol=1e-12,atol=1e-10)
                receipts.append(dict(fold=fold['fold'],seed=seed,model=model,status='PASS',sessions=len(original)))
    summary=pd.read_csv(root/'SUMMARY.csv');perseed=results.groupby(['model','seed'])[list(METRICS)].mean()
    for row in summary.itertuples():
        x=perseed.loc[row.model,row.metric];np.testing.assert_allclose([row.mean,row.sample_sd],[x.mean(),x.std(ddof=1)],rtol=1e-12,atol=1e-10)
    csv(root/'REPLAY_CHECKS.csv',pd.DataFrame(receipts))
    write(root/'REPLAY_RECEIPT.json',dict(status='PASS',git_sha=sha,seconds=time.perf_counter()-start,finished_at=o.now(),saved_action_log_replays=len(receipts),preregistration_sha256=sha256(lock_path),same_locked_source=True,lockbox_2025='CLOSED'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();verify(a.output,a.lock)
