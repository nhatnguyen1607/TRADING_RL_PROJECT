"""Action-log replay and full-precision weight export; no model selection or training."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import options_assumed as o
from training.repair.options_cap_study import SOURCE,RULE,coordinate,constraints,write,csv,check_protected,select
from training.v1.local_data import sha256

def verify(root):
    started=time.perf_counter();panel,cfg,s,manifest=o.load(SOURCE)
    timeline=pd.read_csv(SOURCE/'TIMELINE.csv',index_col=0)
    timeline.index=pd.to_datetime(timeline.index)
    rows=[]
    for seed in o.SEEDS:
        logs={}
        def env(model='DQN'):return o.environment(panel,s['validation_start'],s['validation_end'],seed,'canonical_replay',model)
        for model in o.ALGORITHMS:
            path=root/'validation'/f'{model}_seed{seed}_trades.csv'
            saved=pd.read_csv(path,float_precision='round_trip');e=env(model);e.reset()
            for action in saved.action_index:
                if int(action)!=action or not 0<=action<8:raise ValueError('Invalid template index')
                e.step(int(action));e.rows[-1]['action_index']=int(action)
            if not e.done:raise ValueError('Incomplete action stream')
            logs[model]=o.ledger_frame(e.rows)
        logs['Fixed50_50']=coordinate(env(),logs['AC'],logs['DQN'])
        logs['OptionsEnsemble']=coordinate(env(),logs['OptionsPPO'],logs['OptionsDQN'])
        for cap in RULE['caps']:logs[f'MetaCap{cap:.2f}']=coordinate(env(),logs['Fixed50_50'],logs['OptionsEnsemble'],cap)
        for model,log in logs.items():
            path=root/'validation'/f'{model}_seed{seed}_trades.csv';saved=pd.read_csv(path,float_precision='round_trip')
            assert pd.DatetimeIndex(saved.date).equals(pd.DatetimeIndex(log.date))
            for col in ['previous_value','next_value','net_return','gross_return','turnover','cost_dollars','cost_fraction']:
                np.testing.assert_array_equal(saved[col],log[col])
            if model.startswith('MetaCap'):np.testing.assert_array_equal(saved.outer_beta,log.outer_beta)
            constraints(log)
            # CSV's default numpy-vector rendering is display precision. Preserve
            # original exports; supply canonical JSON vectors in a separate file.
            for field in ['previous_weights','target_weights','executed_weights']:
                log[field]=log[field].map(lambda x:json.dumps(np.asarray(x).tolist(),separators=(',',':')))
            clocks=timeline.loc[pd.DatetimeIndex(log.decision_cutoff)].reset_index(drop=True)
            for col in ['quote_session','quote_time_min','quote_time_max','available_at_assumed','decision_time']:
                log[col]=clocks[col].to_numpy()
            assert (pd.to_datetime(log.quote_session)<pd.to_datetime(log.decision_cutoff)).all()
            assert (pd.to_datetime(log.available_at_assumed,utc=True)<=pd.to_datetime(log.decision_time,utc=True)).all()
            assert ((pd.to_datetime(log.decision_cutoff)-pd.to_datetime(log.quote_session)).dt.days<=7).all()
            output=root/'canonical_validation'/f'{model}_seed{seed}_trades.csv';csv(output,log)
            read=pd.read_csv(output,float_precision='round_trip')
            for field in ['previous_weights','target_weights','executed_weights']:read[field]=read[field].map(json.loads)
            constraints(read)
            rows.append(dict(model=model,seed=seed,path=str(output),sha256=sha256(output),original_log_sha256=sha256(path),sessions=len(read)))
    results=pd.read_csv(root/'VALIDATION_PER_SEED.csv');summary=pd.read_csv(root/'SUMMARY_MEAN_STD.csv')
    for row in summary.itertuples():
        values=results.loc[results.model==row.model,row.metric]
        assert len(values)==5
        np.testing.assert_allclose([row.mean,row.sample_std],[values.mean(),values.std(ddof=1)],rtol=1e-12,atol=1e-12)
    selected=json.loads((root/'SELECTION.json').read_text())['selected_cap']
    assert selected==select(results.dropna(subset=['cap']))
    assert pd.Timestamp(json.loads((root/'VALIDATION_OPEN_RECEIPT.json').read_text())['opened_at'])>pd.Timestamp(json.loads(Path('docs/research/options_cap_validation_20261005/PREREGISTRATION.json').read_text())['locked_at'])
    csv(root/'CANONICAL_TRADE_MANIFEST.csv',pd.DataFrame(rows))
    write(root/'FINAL_VERIFICATION.json',dict(status='PASS',seconds=time.perf_counter()-started,finished_at=o.now(),
        git_sha=o.core.clean_sha(),canonical_log_replays=50,sessions_per_log=395,selected_cap=selected,
        weight_serialization='canonical JSON float64; initial display-vector CSVs retained unchanged',
        preservation=check_protected(json.loads((root/'PROTECTED_HASHES.json').read_text())),lockbox_2025='CLOSED',independent_holdout_evaluations=0))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);args=p.parse_args();verify(args.output)
