"""Preregister, train and evaluate development only. No lockbox flag exists."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import json
import torch
from training.v1.metagate_pipeline import (ROOT,SEEDS,ENV,inputs,preregister,registration,
    prefix_expert,prediction,gate_run,baseline_run,test_gate,classical_run,select_candidate,digest)
from training.v1.metagate import GateConfig
from training.v1.registry import canonical_json
from training.v1.local_data import write_once,sha256


def worker(job):
    torch.set_num_threads(1)
    kind,args=job
    if kind=='expert':return prefix_expert(*args)
    if kind=='gate':return gate_run(*args)
    if kind=='baseline':return baseline_run(*args)
    if kind=='test':return test_gate(*args)
    if kind=='classical':return classical_run(*args)
    raise ValueError(kind)


def execute(jobs,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result=list(pool.map(worker,jobs))
    return result


def development(workers):
    reg=registration();_,folds,_=inputs()
    for fold in folds:
        materialize_predictions(fold, 'validation')
        path=ROOT/'configs'/f'fold{fold["fold_id"]}_selection.json'
        if path.exists():selected=json.loads(path.read_text())
        else:
            g0_paths=execute([('baseline',(fold,seed,'G0','validation')) for seed in SEEDS],workers)
            g0=[json.loads((Path(p)/'metrics.json').read_text()) for p in g0_paths]
            selected=dict(fold=fold,variants={},preregistration_hash=sha256(ROOT/'METAGATE_PREREGISTRATION.json'))
            architecture=None;switching=None
            for variant in ('G2','G3','G4','G5'):
                if variant=='G2':configs=[GateConfig(variant=variant,architecture=a) for a in reg['architectures']]
                elif variant=='G3':configs=[GateConfig(variant=variant,architecture=architecture,max_alpha_delta=d,lambda_switch=l) for d,l in reg['switching']]
                else:configs=[GateConfig(variant=variant,architecture=architecture,max_alpha_delta=switching[0],lambda_switch=switching[1])]
                records={};paths={};by_id={}
                for cfg in configs:
                    cid=digest(asdict(cfg))[:12];by_id[cid]=cfg
                    runs=execute([('gate',(fold,seed,cfg)) for seed in SEEDS],workers)
                    paths[cid]={str(s):p for s,p in zip(SEEDS,runs)}
                    records[cid]=[dict(json.loads((Path(p)/'metrics.json').read_text()),seed=s,architecture=cfg.architecture) for s,p in zip(SEEDS,runs)]
                choice=select_candidate(records,g0)
                cid=choice['selected']['candidate'];cfg=by_id[cid]
                selected['variants'][variant]=dict(choice,config=asdict(cfg),runs=paths[cid],all_candidate_runs=paths)
                if variant=='G2':architecture=cfg.architecture
                if variant=='G3':switching=(cfg.max_alpha_delta,cfg.lambda_switch)
                print(f'Fold {fold["fold_id"]} {variant}: validation selection frozen ({cid})',flush=True)
            write_once(path,canonical_json(selected))
        # All candidates for this fold are locked before any outer-test invocation.
        materialize_predictions(fold, 'test')
        jobs=[('baseline',(fold,seed,variant,'test')) for variant in ('DQN','AC','G0','G1') for seed in SEEDS]
        jobs += [('test',(fold,seed,variant,selected['variants'][variant]['runs'][str(seed)])) for variant in ('G2','G3','G4','G5') for seed in SEEDS]
        jobs += [('classical',(fold,v)) for v in ('BuyHold','EqualWeight','RiskParity','MinVariance','VolTarget')]
        execute(jobs,workers)
        print(f'Fold {fold["fold_id"]}: 85 development test runs complete; 2025 untouched',flush=True)


def materialize_predictions(fold, partition):
    """Single coordinator creates shared streams before downstream worker fan-out.

    Test streams are only materialized after the fold selection is frozen.
    OOF streams are disjoint across seeds and candidate batches are sequential.
    """
    if partition not in ('validation', 'test'):
        raise ValueError('Development partitions only')
    prefix = int(str(fold['train_end'])[:4])
    year = int(str(fold[partition + '_start'])[:4])
    if year > 2024:
        raise ValueError('Lockbox prediction prohibited')
    for seed in SEEDS:
        for model in ('DQN', 'AC'):
            prediction(prefix, year, seed, model)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['preregister','experts','development','report'])
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.workers<=4:raise ValueError('One to four CPU workers only')
    torch.set_num_threads(1)
    if args.stage=='preregister':
        preregister();print('Preregistration frozen',sha256(ROOT/'METAGATE_PREREGISTRATION.json'),flush=True)
    elif args.stage=='experts':
        registration()
        jobs=[('expert',(year,seed,model)) for year in range(2015,2023) for seed in SEEDS for model in ('DQN','AC')]
        execute(jobs,args.workers)
    elif args.stage=='development':development(args.workers)
    else:
        from training.v1.metagate_reporting import report
        report()


if __name__=='__main__':main()
