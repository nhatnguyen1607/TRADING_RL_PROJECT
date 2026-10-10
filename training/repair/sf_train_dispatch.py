"""Bounded process scheduling only; training identity/budgets stay in locked runner."""
import argparse,json,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from training.repair.options_sf_train import o,ROOT,write,sha256

def dispatch(root,workers):
    root=Path(root)
    pilot=json.loads((root/'PILOT_RECEIPT.json').read_text())
    if len(pilot['fits'])!=5:raise ValueError('Complete timing pilot required')
    started=time.perf_counter();stamp=o.now().replace(':','').replace('.','')
    folder=root/'dispatch'/stamp;folder.mkdir(parents=True)
    write(folder/'START.json',dict(started_at=o.now(),workers=workers,lock_sha256=sha256(root/'CONFIG_LOCK.json'),
        git_sha=o.core.clean_sha(),pilot=pilot,policy='same 25 fits; resume completed epochs only'))
    def job(model,seed):
        command=[sys.executable,'-m','training.repair.options_sf_train','fit','--root',str(root),'--model',model,'--seed',str(seed)]
        with (folder/f'{model}_{seed}.stdout.log').open('x',encoding='utf-8') as out:
            result=subprocess.run(command,stdout=out,stderr=subprocess.STDOUT)
        return dict(model=model,seed=seed,exit_code=result.returncode)
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(job,m,s) for s in o.SEEDS for m in o.ALGORITHMS]
        for future in as_completed(futures):
            r=future.result();results.append(r);print(r,flush=True)
    write(folder/'COMPLETE.json',dict(results=results,seconds=time.perf_counter()-started,finished_at=o.now()))
    if any(r['exit_code'] for r in results):raise RuntimeError('Failed fits remain failed; no checkpoint substitution')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if not 1<=a.workers<=3:raise ValueError('Memory bounded workers 1..3')
    dispatch(a.root,a.workers)
