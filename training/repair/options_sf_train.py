"""Single preregistered fresh 25-fit experiment; no beta search or old-fit fallback."""
import argparse
import copy
import json
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import options_assumed as o
from training.repair import options_sf_e2e as e2e
from training.repair.sf_training_env import environment
from training.repair.options_cap_study import SOURCE, write, csv
from training.repair.options_v2 import verify_hashes
from training.v1.data import FoldScaler
from training.v1.local_data import sha256

DOC = Path('docs/research/options_sf_train_20261010')
ROOT = Path('artifacts/options_sf_train_20261010')
OLD = Path('docs/research/options_sf_e2e_20261008')


def audit_a():
    source = Path('artifacts/options_sf_e2e_20261008')
    daily = pd.read_csv(source/'DAILY_POLICY_DIFF.csv', float_precision='round_trip')
    rows = []
    for (fold, seed, model), all_days in daily.groupby(['fold', 'seed', 'model']):
        g = all_days.loc[~all_days.terminal]; b = g.beta_delta.abs()
        rows.append(dict(fold=fold, seed=seed, model=model, decision_days=len(g),
            max_abs_beta=b.max(), median_abs_beta=b.median(), beta_gt_1e6=int((b>1e-6).sum()),
            beta_gt_1e3=int((b>1e-3).sum()), beta_gt_1e12=int((b>1e-12).sum()),
            changed_targets=int((g.target_l1_delta>1e-12).sum()),
            changed_executed=int((g.executed_l1_delta>1e-12).sum()),
            terminal_executed_changes=int((all_days.loc[all_days.terminal].executed_l1_delta>1e-12).sum()),
            wealth_delta=all_days.equity_delta.iloc[-1], cost_delta=all_days.cost_delta.sum(),
            cost_absolute_daily_delta=all_days.cost_delta.abs().sum(),
            old_cost=all_days.old_cost.sum(), new_cost=all_days.new_cost.sum()))
    csv(DOC/'PART_A_FOLD_SEED.csv', pd.DataFrame(rows))
    write(DOC/'PART_A_INPUTS.json', {str(p):sha256(p) for p in [source/'DAILY_POLICY_DIFF.csv',
        source/'DAILY_ACTION_DIFF.csv', source/'ROLLOUTS_FINISHED_BEFORE_OLD_LOG_ANALYSIS.json',
        Path('training/repair/options_sf_e2e.py')]})


def prepare(root):
    root = Path(root)
    if root.exists(): raise FileExistsError(root)
    old_lock = json.loads((OLD/'LOCK.json').read_text())
    protected = old_lock['protected'].copy()
    protected.update(json.loads((OLD/'OUTPUT_MANIFEST.json').read_text()))
    protected[str(OLD/'OUTPUT_MANIFEST.json')] = sha256(OLD/'OUTPUT_MANIFEST.json')
    verify_hashes(protected)
    root.mkdir(parents=True)
    for name in ['panel.parquet', 'SPLIT.json', 'TIMELINE.csv', 'APPLIED_CONFIG.json', 'SOURCES.json']:
        if (SOURCE/name).exists(): shutil.copyfile(SOURCE/name, root/name)
    cfg = json.loads((SOURCE/'CONFIG.json').read_text())
    cfg.update(name='FRESH_SELF_FINANCING_20261010', ledger='post_fee_target_from_drifted_holdings',
        episodes=20, teacher_epochs=0, checkpoint_selection='maximum validation net Sharpe; earliest exact tie',
        eval_groups={'development':e2e.d.FOLDS, 'exploratory_2021_2022':[
            dict(fold=2, start='2021-07-28', end='2022-12-29')]},
        gate_scope='original two 2020 folds ONLY; no tuning on either evaluation group',
        gate=e2e.candidate.CONFIG, beta_search=False, initial_checkpoint='NONE_FRESH_INITIALIZATION',
        bootstrap=e2e.CONFIG['bootstrap'])
    split = json.loads((root/'SPLIT.json').read_text())
    panel = pd.read_parquet(root/'panel.parquet')
    scaler = FoldScaler().fit(panel[cfg['features']], split['train_start'], split['train_end'],
                              fold=0, run_id=cfg['name'])
    scaler.save(root/'SCALER.json')
    write(root/'CONFIG.json', cfg)
    sources = old_lock['source'].copy()
    for p in [Path('training/repair/options_sf_train.py'), Path('training/repair/sf_training_env.py'),
              Path('training/repair/options_sf_train_evaluate.py'), Path('tests/repair/test_sf_training.py')]:
        sources[p.as_posix()] = sha256(p)
    inputs = {str(p):sha256(p) for p in root.iterdir() if p.is_file()}
    lock = dict(config=cfg, source=sources, protected=protected, inputs=inputs, locked_at=o.now(),
                parent='8d88fbe116c8a6b826a8aac69b838ed9470c5845', historical=o.core.preserve(),
                vendor_delivery_revision='UNKNOWN', lockbox_2025='CLOSED')
    write(root/'CONFIG_LOCK.json', lock); write(DOC/'CONFIG_LOCK.json', lock)
    return lock


def load(root):
    root = Path(root); lock = json.loads((root/'CONFIG_LOCK.json').read_text())
    verify_hashes(lock['source']); verify_hashes(lock['inputs'])
    cfg = lock['config']; split = json.loads((root/'SPLIT.json').read_text())
    panel = pd.read_parquet(root/'panel.parquet'); scaler = json.loads((root/'SCALER.json').read_text())
    if panel.index.max() >= pd.Timestamp('2025-01-01'): raise ValueError('Lockbox')
    assert scaler['feature_names']==cfg['features'] and scaler['fit_row_count']==split['train_n']
    assert pd.Timestamp(scaler['fit_end'])==pd.Timestamp(split['train_end'])
    panel[cfg['features']] = (panel[cfg['features']]-scaler['mean'])/scaler['scale']
    panel.attrs['core_features'] = cfg['core_features']
    return panel, cfg, split, lock


def fit(root, model, seed, pilot=False):
    root=Path(root); panel,cfg,split,lock=load(root)
    assert model in o.ALGORITHMS and seed in o.SEEDS
    key=root/('pilot' if pilot else 'fits')/f'{model}_seed{seed}'
    identity=sha256(root/'CONFIG_LOCK.json'); budget=1 if pilot else 20
    with o.fit_lock(key/'process.lock'):
        if (key/'COMPLETE.json').exists(): return verify_fit(root,model,seed,pilot)
        torch.set_num_threads(1); o.seed_everything(seed); started=time.perf_counter()
        train=panel.loc[:split['train_end']]
        env=environment(train,train.index[30],train.index[-1],seed,str(key),model)
        val=environment(panel,split['validation_start'],split['validation_end'],seed,str(key),model)
        algorithm=o.ALGORITHMS[model]; agent=o.core.make_agent(env,algorithm)
        history=[]; best=-np.inf; best_epoch=0; prior=0.
        resume=key/'RESUME.pt'
        if resume.exists():
            state=torch.load(resume,weights_only=False,map_location='cpu')
            assert (state['identity'],state['model'],state['seed'],state['pilot'])==(identity,model,seed,pilot)
            o.core.restore(agent,state['agent'])
            for k,v in state['attributes'].items(): setattr(agent,k,v)
            o.restore_rng(state['rng']); history=state['history']; best=state['best']; best_epoch=state['best_epoch']; prior=state['seconds']
        o.dump(key/'IDENTITY.json',dict(identity=identity,model=model,seed=seed,pilot=pilot,algorithm=algorithm))
        o.dump(key/'SCALER.json',json.loads((root/'SCALER.json').read_text()));o.dump(key/'SPLIT.json',split)
        for epoch in range(len(history),budget):
            record=o.core.train_epoch(env,agent,algorithm)
            validation=o.ledger_metrics(o.core.evaluate(val,agent,algorithm))
            score=validation['sharpe']
            if not np.isfinite(score): raise ValueError('Nonfinite validation')
            if score>best:
                best=score;best_epoch=epoch+1
                o.atomic_save(key/f'BEST_epoch{best_epoch:02d}.pt',dict(state=o.core.snapshot(agent),
                    model=model,seed=seed,epoch=best_epoch,identity=identity,pilot=pilot))
            history.append(dict(epoch=epoch+1,validation=validation,**record))
            seconds=prior+time.perf_counter()-started
            attributes={k:getattr(agent,k) for k in ['memory','epsilon','learn_step'] if hasattr(agent,k)}
            o.atomic_save(resume,dict(agent=o.core.snapshot(agent),attributes=attributes,rng=o.rng_state(),
                history=history,best=best,best_epoch=best_epoch,seconds=seconds,identity=identity,model=model,seed=seed,pilot=pilot))
            o.dump(key/f'EPOCH_{epoch+1:02d}.json',dict(epoch=epoch+1,steps=record['steps'],best_epoch=best_epoch))
            print(f'{model} seed={seed} epoch={epoch+1}/{budget} seconds={seconds:.3f}',flush=True)
        checkpoint=key/f'BEST_epoch{best_epoch:02d}.pt'
        o.dump(key/'COMPLETE.json',dict(model=model,seed=seed,pilot=pilot,identity=identity,history=history,
            best_epoch=best_epoch,checkpoint=str(checkpoint),checkpoint_hash=sha256(checkpoint),
            seconds=prior+time.perf_counter()-started,finished_at=o.now()))
        return verify_fit(root,model,seed,pilot)


def verify_fit(root,model,seed,pilot=False):
    root=Path(root);key=root/('pilot' if pilot else 'fits')/f'{model}_seed{seed}'
    r=json.loads((key/'COMPLETE.json').read_text());n=1 if pilot else 20
    assert (r['identity'],r['model'],r['seed'],r['pilot'])==(sha256(root/'CONFIG_LOCK.json'),model,seed,pilot)
    assert len(r['history'])==n and all(x['steps']==1168 for x in r['history'])
    assert r['best_epoch']==int(np.argmax([h['validation']['sharpe'] for h in r['history']]))+1
    assert sha256(r['checkpoint'])==r['checkpoint_hash']
    state=torch.load(r['checkpoint'],weights_only=False,map_location='cpu')
    assert (state['identity'],state['model'],state['seed'],state['epoch'],state['pilot'])==(r['identity'],model,seed,r['best_epoch'],pilot)
    resume=torch.load(key/'RESUME.pt',weights_only=False,map_location='cpu')
    assert len(resume['history'])==n and resume['history']==r['history']
    assert resume['rng'].keys()=={'python','numpy','torch'}
    return r


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['audit','prepare','fit']);p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--model',choices=list(o.ALGORITHMS));p.add_argument('--seed',type=int);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    if a.command=='audit':audit_a()
    elif a.command=='prepare':prepare(a.root)
    else:fit(a.root,a.model,a.seed,a.pilot)

if __name__=='__main__': main()
