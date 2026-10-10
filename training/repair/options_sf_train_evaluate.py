"""Locked fresh checkpoint evaluation, independent environment parity and summaries."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import options_sf_train as train
from training.repair.options_sf_train import o,e2e,environment,write,csv,sha256,verify_hashes
from training.repair.options_self_financing import export
from training.repair.shared_bootstrap import paired_many
from training.v1.statistics import METRICS

COMPARISONS=[(a,b) for a in ['MetaCap0.15','PositiveEvidence15'] for b in ['Fixed50_50','Constant15']]
COMPARISONS.append(('PositiveEvidence15','MetaCap0.15'))


def evaluate(root):
    started=time.perf_counter();root=Path(root);panel,cfg,split,lock=train.load(root);torch.set_num_threads(1)
    refs=[train.verify_fit(root,m,s) for s in o.SEEDS for m in o.ALGORITHMS]
    registry=dict(fits=[{k:r[k] for k in ['model','seed','checkpoint','checkpoint_hash','best_epoch']} for r in refs],
                  identity=sha256(root/'CONFIG_LOCK.json'),locked_at=o.now())
    regpath=root/'REGISTRY_LOCK.json'
    if regpath.exists():
        old=json.loads(regpath.read_text());assert old['fits']==registry['fits'] and old['identity']==registry['identity'];registry=old
    else:write(regpath,registry)
    out=root/'evaluation'
    write(out/'OPEN.json',dict(opened_at=o.now(),registry_hash=sha256(regpath),git_sha=o.core.clean_sha()))
    def factory(model,env,seed):
        r=next(r for r in registry['fits'] if r['model']==model and r['seed']==seed)
        assert sha256(r['checkpoint'])==r['checkpoint_hash']
        state=torch.load(r['checkpoint'],weights_only=False,map_location='cpu')
        assert state['identity']==registry['identity'] and not state['pilot']
        agent=o.core.make_agent(env,o.ALGORITHMS[model]);o.core.restore(agent,state['state'])
        if hasattr(agent,'epsilon'):agent.epsilon=0.
        for module in vars(agent).values():
            if isinstance(module,torch.nn.Module):module.eval()
        return agent
    timeline=pd.read_csv(root/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    all_records=[];man=[];checks=[]
    for group,folds in cfg['eval_groups'].items():
        logs={};records=[]
        for fold in folds:
            for seed in o.SEEDS:
                result=e2e.rollout(panel,timeline,fold,seed,factory)
                repeat=e2e.rollout(panel,timeline,fold,seed,factory)
                for model,log in result.items():
                    pd.testing.assert_frame_equal(log,repeat[model],check_exact=True)
                    if model in o.ALGORITHMS:
                        env=environment(panel,fold['start'],fold['end'],seed,'parity',model)
                        direct=o.core.evaluate(env,factory(model,env,seed),o.ALGORITHMS[model])
                        for k in ['action_index','next_value','cost_dollars','turnover']:
                            np.testing.assert_array_equal(direct[k],log[k])
                    assert np.max(abs(log.cashflow_residual))<1e-7 and np.max(abs(log.equity_residual))<1e-7
                    assert log.date.tolist()==[str(x) for x in panel.loc[fold['start']:fold['end']].index]
                    path=out/group/'logs'/f'fold{fold["fold"]}_{model}_seed{seed}.csv';export(path,log)
                    man.append(dict(group=group,fold=fold['fold'],seed=seed,model=model,path=str(path),sha256=sha256(path)))
                    records.append(dict(group=group,fold=fold['fold'],seed=seed,model=model,sessions=len(log),**o.ledger_metrics(log)))
                    logs[(fold['fold'],seed,model)]=log
                    checks.append(dict(group=group,fold=fold['fold'],seed=seed,model=model,replay='EXACT_PASS',environment_parity='EXACT_PASS' if model in o.ALGORITHMS else 'NOT_EXPERT'))
                print('fresh checkpoint replay',group,fold['fold'],seed,flush=True)
        frame=pd.DataFrame(records);all_records.extend(records)
        csv(out/group/'PER_FOLD_SEED.csv',frame)
        per=frame.groupby(['model','seed'])[list(METRICS)].mean().reset_index();csv(out/group/'PER_SEED.csv',per)
        csv(out/group/'SUMMARY.csv',pd.DataFrame([dict(model=m,metric=k,mean=g[k].mean(),sample_sd=g[k].std(ddof=1)) for m,g in per.groupby('model') for k in METRICS]))
        differences=[]
        for a,b in COMPARISONS:
            for fold in folds:
                for seed in o.SEEDS:
                    ma=o.ledger_metrics(logs[(fold['fold'],seed,a)]);mb=o.ledger_metrics(logs[(fold['fold'],seed,b)])
                    differences.append(dict(model=a,comparator=b,fold=fold['fold'],seed=seed,**{k:ma[k]-mb[k] for k in METRICS}))
        csv(out/group/'PAIRED_COMPARISONS.csv',pd.DataFrame(differences))
        csv(out/group/'CI.csv',paired_many(logs,COMPARISONS,**cfg['bootstrap']))
        if group=='development':write(out/'COST_GATE.json',e2e.candidate.select(frame))
    csv(out/'PER_SEED.csv',pd.DataFrame(all_records));csv(out/'LOG_MANIFEST.csv',pd.DataFrame(man));csv(out/'REPLAY_RECEIPT.csv',pd.DataFrame(checks))
    audits=[]
    for r in refs:
        key=Path(r['checkpoint']).parent;state=torch.load(r['checkpoint'],weights_only=False,map_location='cpu');resume=torch.load(key/'RESUME.pt',weights_only=False,map_location='cpu')
        optimizers=[k for k,v in state['state'].items() if isinstance(v,dict) and 'param_groups' in v]
        assert optimizers and all(state['state'][k]['state'] for k in optimizers)
        memory=resume['attributes'].get('memory',[])
        if r['model'] in ['DQN','SAC','OptionsDQN']:assert len(memory)>0
        audits.append(dict(model=r['model'],seed=r['seed'],epochs=len(r['history']),best_epoch=r['best_epoch'],
            checkpoint=r['checkpoint'],sha256=r['checkpoint_hash'],optimizer_modules=json.dumps(optimizers),
            replay_transitions=len(memory),resume_sha256=sha256(key/'RESUME.pt'),scaler_sha256=sha256(key/'SCALER.json'),
            seconds=r['seconds'],status='PASS'))
    csv(out/'CHECKPOINT_AUDIT.csv',pd.DataFrame(audits))
    verify_hashes(lock['protected']);verify_hashes(lock['source']);verify_hashes(lock['inputs'])
    write(out/'COMPLETE.json',dict(fits=25,epochs=500,evaluation_seconds=time.perf_counter()-started,
        training_seconds=sum(r['seconds'] for r in refs),historical=o.core.preserve(),protected=len(lock['protected']),
        vendor_delivery_revision='UNKNOWN',lockbox_2025='CLOSED',completed_at=o.now()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=train.ROOT);a=p.parse_args();evaluate(a.root)
