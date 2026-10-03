"""Separate options-assumed runner. No network, no historical output writes."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from training.repair import options_assumed as exp
from training.repair.experiment import clean_sha
from training.v1.local_data import sha256

SUITE=['tests.v1.test_core','tests.v1.test_legacy','tests.v1.test_registry_stats','tests.v1.test_manuscript_audit','tests.repair.test_protocol','tests.repair.test_options_assumed']

def gate(root):
    root.mkdir(parents=True,exist_ok=False);sha=clean_sha();start=time.monotonic()
    command=[sys.executable,'-m','unittest',*SUITE,'-v']
    r=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace')
    for n,s in [('stdout',r.stdout),('stderr',r.stderr)]: (root/f'{n}.txt').write_text(s,encoding='utf-8')
    receipt=dict(git_sha=sha,command=command,exit_code=r.returncode,seconds=time.monotonic()-start,
      python=sys.executable,packages={n:importlib.metadata.version(n) for n in ['torch','numpy','pandas','scikit-learn','pyarrow']},
      output_hashes={n:sha256(root/n) for n in ['stdout.txt','stderr.txt']})
    exp.dump(root/'SOFTWARE_GATE.json',receipt)
    if r.returncode:raise RuntimeError(r.stderr)
    return receipt

def execute(root,workers):
    _,cfg,_,manifest=exp.load(root)
    if clean_sha()!=manifest['git_sha']:raise ValueError('Execution source changed')
    with exp.fit_lock(root/'COORDINATOR.lock'):
        run=root/'receipts'/exp.now().replace(':','').replace('.','_');run.mkdir(parents=True)
        start=time.monotonic()
        exp.dump(run/'START.json',dict(started_at=exp.now(),workers=workers,git_sha=clean_sha(),manifest_hash=sha256(root/'MANIFEST.json')))
        def worker(model,seed):
            command=[sys.executable,'-m','scripts.run_options_assumed','fit','--root',str(root),'--model',model,'--seed',str(seed)]
            with (run/f'{model}_{seed}.stdout.txt').open('x') as out,(run/f'{model}_{seed}.stderr.txt').open('x') as err:
                r=subprocess.run(command,stdout=out,stderr=err,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            result=dict(model=model,seed=seed,exit_code=r.returncode);exp.dump(run/f'{model}_{seed}.json',result);return result
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(worker,m,s) for s in exp.SEEDS for m in exp.ALGORITHMS]
            outcomes=[f.result() for f in as_completed(futures)]
        exp.dump(run/'OUTCOMES.json',dict(outcomes=outcomes,seconds=time.monotonic()-start))
        if any(r['exit_code'] for r in outcomes):raise RuntimeError('Preserved technical failure; resume same config, no evaluation yet')
        exp.lock(root);exp.evaluate_all(root);exp.verify(root)
        exp.dump(run/'FINISH.json',dict(finished_at=exp.now(),seconds=time.monotonic()-start,status='COMPLETE_EXPLORATORY',lockbox_2025='CLOSED'))
        return dict(status='COMPLETE_EXPLORATORY',receipt=str(run/'FINISH.json'))

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['test','prepare','pilot','fit','execute','verify'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--software-receipt',type=Path)
    p.add_argument('--model',choices=list(exp.ALGORITHMS));p.add_argument('--seed',type=int);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if args.phase=='test':result=gate(args.root)
    elif args.phase=='prepare':result=exp.prepare(args.root,args.software_receipt)
    elif args.phase=='pilot':
        start=time.monotonic();rows=[exp.train(args.root,m,11,pilot=True) for m in exp.ALGORITHMS]
        result=dict(fits=[{k:v for k,v in r.items() if k!='history'} for r in rows],seconds=time.monotonic()-start,scope='TRAIN_ONLY_ONE_EPOCH_NO_SELECTION',protocol_changed=False)
        exp.dump(args.root/'PILOT_RECEIPT.json',result)
    elif args.phase=='fit':result=exp.train(args.root,args.model,args.seed)
    elif args.phase=='execute':result=execute(args.root,args.workers)
    else:result=exp.verify(args.root)
    print(json.dumps(result,default=str,indent=2),flush=True)

if __name__=='__main__':main()
