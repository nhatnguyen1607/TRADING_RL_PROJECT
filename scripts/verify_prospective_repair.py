"""Read-only verification/export of a completed CORE48 repair experiment."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import torch
from training.repair.experiment import verify_lock,load,preserve,environment,make_agent,restore,evaluate
from training.v1.accounting import ledger_metrics
from training.v1.local_data import sha256
from training.v1.statistics import METRICS


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    root=args.root;output=args.output;output.mkdir(exist_ok=False,parents=True)
    lock=verify_lock(root);panel,cfg,split,manifest=load(root)
    evaluation=root/'evaluation';completion=json.loads((evaluation/'COMPLETION.json').read_text())
    for name,digest in completion['files'].items():assert sha256(evaluation/name)==digest,name
    opened=json.loads((evaluation/'OPEN_RECEIPT.json').read_text())
    assert pd.Timestamp(lock['locked_at'])<=pd.Timestamp(opened['opened_at'])
    assert opened['lock_hash']==sha256(root/'EVALUATION_LOCK.json')
    assert opened['lockbox_2025']=='CLOSED'
    results=pd.read_csv(evaluation/'PER_SEED_RESULTS.csv')
    assert len(results)==25 and not results[['model','seed']].duplicated().any()
    dates=panel.loc[split['test_start']:split['test_end']].index
    assert len(dates)==360
    logs=[]
    for row in results.itertuples():
        path=evaluation/f'{row.model}_seed{row.seed}_trades.csv'
        log=pd.read_csv(path,float_precision='round_trip')
        assert pd.DatetimeIndex(log.date).equals(dates)
        assert log.seed.eq(row.seed).all() and log.experiment.eq(cfg['name']).all()
        assert pd.to_datetime(log.decision_cutoff).lt(pd.to_datetime(log.execution_date)).all()
        assert log.previous_value.iloc[0]==10000
        assert np.allclose(log.cost_fraction,.001*log.turnover,rtol=0,atol=1e-15)
        measured=ledger_metrics(log)
        for k,value in measured.items():assert np.isclose(getattr(row,k),value,rtol=1e-10,atol=1e-10),(row.model,row.seed,k)
        if row.model in ['Fixed50_50','HistoricalAdaptiveCore']:
            for field,model in [('ac_run_id','AC_TD'),('dqn_run_id','DQN')]:
                matched=next(r for r in lock['fits'] if r['model']==model and r['seed']==row.seed)
                assert log[field].eq(matched['path']).all(),(field,row.seed)
        logs.append(dict(model=row.model,seed=row.seed,path=str(path),sha256=sha256(path),sessions=len(log),
                         start=str(dates[0].date()),end=str(dates[-1].date()),metrics_recomputed=True))
    summary=pd.read_csv(evaluation/'SUMMARY_MEAN_STD.csv')
    for row in summary.itertuples():
        values=results.loc[results.model==row.model,row.metric].to_numpy()
        assert len(values)==5
        assert np.isclose(row.mean,np.mean(values),rtol=1e-10,atol=1e-10)
        assert np.isclose(row.sample_std,np.std(values,ddof=1),rtol=1e-10,atol=1e-10)
    paired=pd.read_csv(evaluation/'PAIRED_SEED_DIFFERENCES.csv')
    for row in paired.itertuples():
        subset=results.loc[results.seed==row.seed].set_index('model')
        for metric in METRICS:
            actual=subset.loc['HistoricalAdaptiveCore',metric]-subset.loc['Fixed50_50',metric]
            assert np.isclose(getattr(row,metric),actual,rtol=1e-10,atol=1e-10)
    fits=[]
    torch.set_num_threads(1)
    for ref in lock['fits']:
        path=Path(ref['path']);training=json.loads((path/'training.json').read_text())
        metadata=json.loads((path/'run.json').read_text())
        assert metadata['git_sha']==manifest['git_sha']
        assert metadata['dataset_manifest_hash']==sha256(root/'MANIFEST.json')
        assert metadata['config']==cfg
        fit_completion=json.loads((path/'completion.json').read_text())
        assert pd.Timestamp(fit_completion['completed_at'])<=pd.Timestamp(lock['locked_at'])
        assert len(training['history'])==20
        assert all(row['steps']==1168 for row in training['history'])
        best=max(training['history'],key=lambda x:x['validation']['sharpe'])
        assert best['episode']==training['best_episode']
        checkpoint=torch.load(path/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert checkpoint['best_episode']==best['episode']
        for field in ['config_hash','scaler_hash','panel_hash']:
            assert checkpoint[field]==manifest[field]
        assert json.loads((path/'scaler.json').read_text())==json.loads((root/'SCALER.json').read_text())
        assert json.loads((path/'split.json').read_text())==split
        def expected_updates(epochs):
            return {'DQN':epochs*292-15,'AC_TD':epochs*293,'SAC':epochs*1168-127}[ref['model']]
        optimizer_steps={}
        optimizer_settings={}
        for name,state in checkpoint['state'].items():
            if 'param_groups' not in state:continue
            for group in state['param_groups']:
                assert group['lr']==cfg['learning_rate'] and group['weight_decay']==cfg['weight_decay']
            optimizer_settings[name]=[{k:group[k] for k in ['lr','weight_decay','betas','eps']} for group in state['param_groups']]
            values=sorted({int(v['step']) for v in state['state'].values() if 'step' in v})
            assert values==[expected_updates(best['episode'])],(name,values,ref)
            optimizer_steps[name]=values[0]
        env=environment(panel,split['test_start'],split['test_end'],ref['seed'],str(path))
        agent=make_agent(env,ref['model']);restore(agent,checkpoint['state'])
        replay=evaluate(env,agent,ref['model'])
        saved=pd.read_csv(evaluation/f"{ref['model']}_seed{ref['seed']}_trades.csv",float_precision='round_trip')
        assert np.array_equal(replay.action_index,saved.action_index)
        assert np.allclose(replay.next_value,saved.next_value,rtol=0,atol=1e-9)
        fits.append(dict(**ref,best_episode=training['best_episode'],training_elapsed_seconds=training['elapsed_seconds'],
            git_sha=manifest['git_sha'],config_hash=manifest['config_hash'],scaler_hash=manifest['scaler_hash'],
            panel_hash=manifest['panel_hash'],train_start=split['train_start'],train_end=split['train_end'],
            validation_start=split['validation_start'],validation_end=split['validation_end'],
            test_start=split['test_start'],test_end=split['test_end'],training_transitions=23360,
            per_run_scaler_hash=sha256(path/'scaler.json'),per_run_split_hash=sha256(path/'split.json'),
            selected_checkpoint_optimizer_steps=json.dumps(optimizer_steps,sort_keys=True),
            selected_checkpoint_optimizer_settings=json.dumps(optimizer_settings,sort_keys=True),
            full_fit_optimizer_updates_per_optimizer=expected_updates(20),
            selection='VALIDATION_ONLY_EARLIEST_MAX_SHARPE'))
    pd.DataFrame(logs).to_csv(output/'TRADE_LOG_MANIFEST.csv',index=False)
    pd.DataFrame(fits).to_csv(output/'FIT_LINEAGE.csv',index=False)
    preservation=preserve()
    unchanged=subprocess.check_output(['git','diff','--name-only','859ea40b5e37bfc845617bdb766eb7a2b2fbc9e7','--','docs/research/manuscript_audit_20260929'],text=True)
    assert not unchanged.strip(),'Historical audit artifacts modified'
    receipt=dict(status='PASS',executed_at=datetime.now(timezone.utc).isoformat(),code_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
       experiment_sha=manifest['git_sha'],script_sha256=sha256(__file__),training_fits=len(fits),evaluation_logs=len(logs),
       common_sessions=360,metrics_recomputed_from_logs=True,sample_std_ddof=1,same_seed_pairing=True,
       validation_checkpoint_criterion_verified=True,checkpoint_action_and_equity_replays=15,
       lock_before_evaluation=True,historical_preservation=preservation,
       historical_audit_git_diff='EMPTY',lockbox_2025='CLOSED',files={p.name:sha256(p) for p in output.iterdir() if p.is_file()})
    (output/'VERIFICATION_RECEIPT.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
