"""Single Gen2 coordinator: fixed fits, validation locks, development, deterministic report."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback
import torch
from training.v1.gen2_execution import (ROOT, MANIFEST, SEEDS, CANDIDATES, freeze,
    frozen_manifest, train, evaluate, ensemble, select_fold, fold_index, sha256, existing)
from training.v1.registry import canonical_json


def status(stage,fold=None,**extra):
    path=ROOT/'COORDINATOR_STATUS.json';temporary=path.with_suffix('.tmp')
    data=dict(pid=os.getpid(),updated_at=datetime.now(timezone.utc).isoformat(),stage=stage,fold=fold,
        expert_runs_expected=100,retrains_due_to_performance=0,FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0,**extra)
    temporary.write_text(canonical_json(data),encoding='utf-8');os.replace(temporary,path)


def worker(job):
    torch.set_num_threads(1);kind,args=job
    if kind=='fit':return train(*args)
    if kind=='evaluate':return evaluate(*args)
    if kind=='ensemble':return ensemble(*args)
    raise ValueError('Unknown execution stage')


def execute(jobs,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,j) for j in jobs]
        try:
            for future in as_completed(futures):future.result()
        except BaseException:
            for future in futures:future.cancel()
            raise


def run(workers):
    m=frozen_manifest()
    for k in range(5):
        status('TRAINING',k)
        execute([('fit',(k,c,s)) for c in CANDIDATES for s in SEEDS],workers)
        status('VALIDATION',k)
        execute([('evaluate',(k,c,s,'validation')) for c in CANDIDATES for s in SEEDS],workers)
        choice=select_fold(k);c=choice['selected_candidate']
        print(f'Fold {k} selection frozen: {c}, {choice["FOLD_SELECTION_STATUS"]}',flush=True)
        status('DEVELOPMENT_TEST',k)
        execute([('evaluate',(k,c,s,'test')) for s in SEEDS],workers)
        # Each shared stream now exists before ensemble fan-out.
        execute([('ensemble',(k,c,s)) for s in SEEDS],workers)
        fold_index(k);print(f'Fold {k}: 45 development runs verified; 2025 untouched',flush=True)
    status('REPORTING')
    from training.v1.gen2_reporting import report
    report();first=sha256(ROOT/'report_v1_deterministic/REPORT_HASHES.json')
    result=report()
    if sha256(ROOT/'report_v1_deterministic/REPORT_HASHES.json')!=first:raise ValueError('Nondeterministic report')
    status('COMPLETE',verdict=result['VERDICT'],report_repeat_byte_identical=True)
    print(canonical_json(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['freeze','run','report'])
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    if not 1<=args.workers<=4:raise ValueError('One to four CPU workers required')
    if Path(sys.executable).resolve()!=Path(r'C:\Users\ADMIN\anaconda3\python.exe').resolve():raise ValueError('Wrong interpreter')
    torch.set_num_threads(1);ROOT.mkdir(parents=True,exist_ok=True)
    # OS-owned lock is automatically released after a crash; never start a second coordinator.
    with (ROOT/'coordinator.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
        import msvcrt
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if args.stage=='freeze':freeze();print('Manifest frozen '+sha256(MANIFEST),flush=True)
            elif args.stage=='run':run(args.workers)
            else:
                from training.v1.gen2_reporting import report
                report();report()
        except BaseException as exc:
            status('TECHNICAL_FAILURE',error=str(exc),traceback=traceback.format_exc())
            raise
        finally:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':main()
