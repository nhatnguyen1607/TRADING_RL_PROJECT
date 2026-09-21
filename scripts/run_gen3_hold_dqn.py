"""Frozen Gen3 execution coordinator; all100 fits precede development reporting."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from training.v1.gen3_hold_dqn import HoldPortfolioEnv,HoldDQNAgent,future_plan
from training.v1.seeds import seed_everything


def dry_run():
    torch.set_num_threads(1);seed_everything(42)
    index=pd.bdate_range('2010-01-01',periods=40)
    frame=pd.DataFrame({f'feature{i}':np.zeros(40) for i in range(48)},index=index)
    assets=['Close_SPY','Close_SH','Close_TLT']
    for name in assets:frame[name]=100.
    frame.attrs=dict(feature_cols=[f'feature{i}' for i in range(48)],asset_cols=assets)
    env=HoldPortfolioEnv(frame,score_start=index[30],score_end=index[-1])
    model=HoldDQNAgent(env.observation_space.shape)
    with torch.no_grad():shape=list(model.policy_net(torch.tensor(env.reset()).unsqueeze(0)).shape)
    plan=future_plan()
    return dict(label='SYNTHETIC_SOFTWARE_DRY_RUN_NOT_RESEARCH',output_shape=shape,
        observation_shape=list(env.observation_space.shape),primary_fits=50,hold_only_fits=50,
        total_future_fits=len(plan),plan=plan,optimizer_steps=0,research_training_started=False,
        real_fold_performance_accessed=False,FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)


def worker(job):
    from training.v1 import gen3_execution as execution
    kind,args=job
    return getattr(execution,kind)(*args)


def run(workers):
    import os,sys,time
    from concurrent.futures import ProcessPoolExecutor,as_completed
    from datetime import datetime,timezone
    import psutil
    from training.v1 import gen3_registry as reg
    from training.v1 import gen3_execution as execution
    from training.v1.gen3_reporting import repeat_report
    from training.v1.registry import canonical_json
    if workers!=4:raise ValueError('This execution is frozen at4 workers')
    if reg.Path(sys.executable).resolve()!=reg.Path(r'C:\Users\ADMIN\anaconda3\python.exe').resolve():raise ValueError('Wrong interpreter')
    with reg.file_lock(reg.ROOT/'coordinator.lock'):
        m=reg.frozen();old=reg.ROOT/'COORDINATOR.json'
        if old.exists():
            prior=reg.read(old)
            if reg.alive(prior):raise RuntimeError('Prior coordinator still alive')
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        status=dict(pid=os.getpid(),created=psutil.Process().create_time(),boot_time=psutil.boot_time(),workers=workers,
            manifest_hash=reg.sha256(reg.MANIFEST),stage='PREFLIGHT',fold=None,method=None,completed=0,
            primary_complete=0,hold_only_complete=0,completed_runs_reused=0,technical_reruns=0,
            RETRAINS_DUE_TO_PERFORMANCE=0,PERFORMANCE_SUMMARY_ACCESSED_DURING_FIT='NO',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)
        def update(**kw):
            status.update(kw)
            # Mutable monitor is not scientific evidence; append-only launch/final receipts are separate.
            temp=reg.ROOT/('monitor_'+stamp+'.tmp');temp.write_text(canonical_json(status),encoding='utf-8');os.replace(temp,old)
        reg.write_once(reg.ROOT/'receipts'/('coordinator_'+stamp+'.json'),canonical_json(status));update()
        try:
            complete=reg.fit_records();status['completed']=len(complete)
            status['primary_complete']=sum(r['mode']=='V3_PRIMARY' for r in complete)
            status['hold_only_complete']=sum(r['mode']=='V3_HOLD_ONLY' for r in complete)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for k in range(5):
                    for mode in reg.MODES:
                        update(stage='TRAINING',fold=k,method=mode)
                        jobs=[('train',(k,mode,s)) for s in reg.SEEDS]
                        futures=[pool.submit(worker,j) for j in jobs]
                        for future in as_completed(futures):
                            result=future.result()
                            if result['reused']:status['completed_runs_reused']+=1
                            else:
                                status['completed']+=1
                                status['primary_complete' if mode=='V3_PRIMARY' else 'hold_only_complete']+=1
                            status['technical_reruns']=len(list(reg.ROOT.glob('*/*/replacement.json')))
                            update()
                reg.training_complete();update(stage='DEVELOPMENT_EVALUATION',fold=None,method=None)
                for k in range(5):
                    update(fold=k)
                    list(pool.map(worker,[('evaluate',(k,mode,s)) for mode in reg.MODES for s in reg.SEEDS]))
                    list(pool.map(worker,[('ensemble',(k,s)) for s in reg.SEEDS]))
                    execution.fold_index(k)
                    print(f'Fold {k}:75 development records verified;2025 untouched',flush=True)
            update(stage='REPORTING',fold=None,method=None)
            summary=repeat_report();update(stage='COMPLETE',VERDICT=summary['VERDICT'])
            reg.write_once(reg.ROOT/'receipts'/('completed_'+stamp+'.json'),canonical_json(status))
            print(json.dumps(summary,indent=2,sort_keys=True),flush=True)
        except BaseException as exc:
            update(stage='TECHNICAL_FAILURE',error_type=type(exc).__name__,error=str(exc))
            reg.write_once(reg.ROOT/'receipts'/('failure_'+stamp+'.json'),canonical_json(status))
            raise


def main():
    import sys
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--dry-run',action='store_true')
    group.add_argument('--stage',choices=['freeze','run','report'])
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if args.dry_run:print(json.dumps(dry_run(),indent=2,sort_keys=True));return
    if Path(sys.executable).resolve()!=Path(r'C:\Users\ADMIN\anaconda3\python.exe').resolve():raise ValueError('Wrong interpreter')
    from training.v1 import gen3_registry as reg
    if args.stage=='freeze':
        with reg.file_lock(reg.ROOT/'coordinator.lock'):
            reg.freeze();print('EXPERIMENT_MANIFEST_SHA='+reg.sha256(reg.MANIFEST))
    elif args.stage=='run':run(args.workers)
    else:
        from training.v1.gen3_reporting import repeat_report
        with reg.file_lock(reg.ROOT/'coordinator.lock'):print(json.dumps(repeat_report(),indent=2,sort_keys=True))


if __name__=='__main__':main()
