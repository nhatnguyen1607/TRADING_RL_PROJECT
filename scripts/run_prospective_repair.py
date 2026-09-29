"""Explicit phase CLI; subprocess fits use the committed source and one CPU thread."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from training.repair.experiment import clean_sha, dump, prepare, train, lock, evaluate_all, load, environment, make_agent, train_epoch, snapshot
from training.repair.data import build_options
from training.v1.local_data import sha256

SUITE=['tests.v1.test_core','tests.v1.test_legacy','tests.v1.test_registry_stats',
       'tests.v1.test_manuscript_audit','tests.repair.test_protocol']


def software_gate(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    sha=clean_sha();start=time.monotonic()
    command=[sys.executable,'-m','unittest',*SUITE,'-v']
    r=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (output/'stdout.txt').write_text(r.stdout,encoding='utf-8')
    (output/'stderr.txt').write_text(r.stderr,encoding='utf-8')
    receipt=dict(command=command,git_sha=sha,exit_code=r.returncode,elapsed_seconds=time.monotonic()-start,
        python=sys.executable,packages={n:importlib.metadata.version(n) for n in ['torch','numpy','pandas','scikit-learn','pyarrow']},
        stdout_sha256=sha256(output/'stdout.txt'),stderr_sha256=sha256(output/'stderr.txt'))
    dump(output/'SOFTWARE_GATE.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)
    if r.returncode:raise RuntimeError('Software gate failed')


def execute(root,workers):
    root=Path(root);manifest=json.loads((root/'MANIFEST.json').read_text())
    if clean_sha()!=manifest['git_sha']:raise ValueError('Wrong execution SHA')
    cfg=json.loads((root/'CONFIG.json').read_text());receipts=root/'receipts'
    receipts.mkdir(exist_ok=False)
    start=time.monotonic()
    dump(receipts/'LAUNCH.json',dict(git_sha=clean_sha(),workers=workers,python=sys.executable,
        started_at=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha256(root/'MANIFEST.json')))
    def worker(model,seed):
        command=[sys.executable,'-m','scripts.run_prospective_repair','fit','--root',str(root),'--model',model,'--seed',str(seed)]
        with (receipts/f'{model}_{seed}.stdout.txt').open('x',encoding='utf-8') as stdout, (receipts/f'{model}_{seed}.stderr.txt').open('x',encoding='utf-8') as stderr:
            r=subprocess.run(command,stdout=stdout,stderr=stderr,
                env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        return dict(model=model,seed=seed,exit_code=r.returncode)
    outcomes=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,m,s) for s in cfg['seeds'] for m in cfg['models']]
        for future in as_completed(futures):
            result=future.result();outcomes.append(result);print(json.dumps(result),flush=True)
    dump(receipts/'TRAINING_OUTCOMES.json',dict(outcomes=outcomes,wall_seconds=time.monotonic()-start))
    if any(r['exit_code'] for r in outcomes):raise RuntimeError('Technical failures preserved; no evaluation or automatic retrain')
    lock(root);evaluate_all(root)
    dump(receipts/'FINISH.json',dict(elapsed_seconds=time.monotonic()-start,verdict='COMPLETE_EXPLORATORY',
        finished_at=datetime.now(timezone.utc).isoformat(),lockbox_2025='CLOSED'))


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['test','prepare','execute','fit','options','pilot'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--software-receipt',type=Path)
    p.add_argument('--model',choices=['DQN','AC_TD','SAC']);p.add_argument('--seed',type=int)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--chunksize',type=int,default=500000)
    args=p.parse_args()
    if args.phase=='test':software_gate(args.root)
    elif args.phase=='prepare':prepare(args.root,args.software_receipt)
    elif args.phase=='execute':
        if not 1<=args.workers<=4:raise ValueError('Use 1–4 workers')
        execute(args.root,args.workers)
    elif args.phase=='fit':train(args.root,args.model,args.seed)
    elif args.phase=='pilot':
        import torch
        from training.v1.seeds import seed_everything
        panel,cfg,split,manifest=load(args.root)
        if clean_sha()!=manifest['git_sha']:raise ValueError('Wrong pilot source')
        output=args.root/'pilot';output.mkdir(exist_ok=False)
        torch.set_num_threads(1);records=[]
        prefix=panel.loc[:split['train_end']]
        for model in cfg['models']:
            seed_everything(11)
            env=environment(prefix,prefix.index[30],prefix.index[-1],11,'PILOT_NOT_RESEARCH_RESULT')
            agent=make_agent(env,model);start=time.monotonic()
            result=train_epoch(env,agent,model)
            result.update(model=model,seed=11,episodes=1,seconds=time.monotonic()-start)
            torch.save(snapshot(agent),output/f'{model}.pt');records.append(result)
            print(json.dumps(result),flush=True)
        dump(output/'PILOT_RECEIPT.json',dict(scope='TRAIN_ONLY_ONE_EPISODE_PER_MODEL_NO_VALIDATION_NO_TEST',
            records=records,git_sha=manifest['git_sha'],manifest_hash=sha256(args.root/'MANIFEST.json'),
            no_protocol_changes_based_on_pilot=True,checkpoint_hashes={p.name:sha256(p) for p in output.glob('*.pt')}))
    else:
        args.root.mkdir(parents=True,exist_ok=False)
        source=Path('data/external/spy_eod_total.csv');start=time.monotonic()
        result=build_options(source,chunksize=args.chunksize)
        result.to_parquet(args.root/'spy_daily_repaired.parquet',index=True)
        dump(args.root/'BUILD_RECEIPT.json',dict(input_path=str(source),input_sha256=sha256(source),
            output_sha256=sha256(args.root/'spy_daily_repaired.parquet'),chunksize=args.chunksize,rows=len(result),
            git_sha=clean_sha(),elapsed_seconds=time.monotonic()-start,
            status='BUILDER_REPAIRED_AVAILABILITY_UNKNOWN_NOT_TRADE_ELIGIBLE',
            quote_clock='UTC stored; America/New_York date checked',
            built_at='current processing time; NOT historical available_at'))


if __name__=='__main__':main()
