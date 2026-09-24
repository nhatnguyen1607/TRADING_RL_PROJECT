"""Frozen50-fit Gen4 coordinator; automatic development/report, never2025."""
import argparse
import os
import sys
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed
import psutil
from training.v1 import gen4_execution as ex
from training.v1.registry import canonical_json


def worker(job):
    kind,k,seed=job
    if kind=='fit':return ex.train(k,seed)
    if kind=='evaluate':return ex.evaluate(k,seed)
    raise ValueError('No expert training or lockbox stage')


def run(workers):
    if workers!=4:raise ValueError('Frozen coordinator requires4 workers')
    with ex.file_lock(ex.ROOT/'coordinator.lock'):
        m=ex.frozen();monitor=ex.ROOT/'COORDINATOR.json'
        if monitor.exists() and ex.o.prior.alive(ex.read(monitor)):raise RuntimeError('Existing live coordinator')
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        status=dict(pid=os.getpid(),created=psutil.Process().create_time(),boot_time=psutil.boot_time(),workers=workers,experiment_id=ex.EXPERIMENT_ID,training_manifest_sha=ex.sha256(ex.MANIFEST),stage='PREFLIGHT',completed_gate_fits=0,TECHNICAL_RERUNS=0,RETRAINS_DUE_TO_PERFORMANCE=0,PERFORMANCE_SUMMARY_ACCESSED_DURING_FIT='NO',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)
        def update(**kw):
            status.update(kw);temp=ex.ROOT/('monitor_'+stamp+'.tmp');temp.write_text(canonical_json(status),encoding='utf-8');os.replace(temp,monitor)
        ex.write_once(ex.ROOT/'receipts'/('launch_'+stamp+'.json'),canonical_json(status));update()
        try:
            ex.o.check_final(ex.read(ex.o.MANIFEST)['final_experts'])
            pending=[]
            for k in range(5):
                for seed in m['seeds']:
                    if ex.fit_path(k,seed,m) is None:pending.append((k,seed))
                    else:status['completed_gate_fits']+=1
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for k in range(5):
                    seeds=[seed for fold,seed in pending if fold==k]
                    update(stage='GATE_TRAINING',current_fold=k,expert_seeds=seeds)
                    futures=[pool.submit(worker,('fit',k,seed)) for seed in seeds]
                    for future in as_completed(futures):
                        try:future.result()
                        except BaseException:
                            for f in futures:f.cancel()
                            raise
                        status['completed_gate_fits']+=1;update(TECHNICAL_RERUNS=len(list(ex.ROOT.glob('fit_*/*/replacement.json'))))
                        print(f"GATE_FITS_COMPLETE={status['completed_gate_fits']}/50",flush=True)
                fits=ex.require_fits(m);ex.write_once(ex.ROOT/'GATE_TRAINING_COMPLETE.json',canonical_json(dict(training_manifest_sha=ex.sha256(ex.MANIFEST),fits=fits,gate_fits=50)))
                update(stage='DEVELOPMENT_EVALUATION',current_fold=None,expert_seeds=[],evaluations_complete=0)
                futures=[pool.submit(worker,('evaluate',k,seed)) for k in range(5) for seed in m['seeds']]
                for future in as_completed(futures):
                    try:future.result()
                    except BaseException:
                        for f in futures:f.cancel()
                        raise
                    status['evaluations_complete']+=1;update()
            update(stage='PAIRED_STATISTICS_AND_REPORT')
            from training.v1.gen4_research_report import repeat_report
            summary=repeat_report();update(stage='COMPLETE',VERDICT=summary['VERDICT'],TECHNICAL_RERUNS=summary['TECHNICAL_RERUNS'])
            ex.write_once(ex.ROOT/'receipts'/('completed_'+stamp+'.json'),canonical_json(summary))
            ex.write_once(Path('docs/research/GEN4_DEVELOPMENT_REPORT.md'),(ex.ROOT/'report_v1/REPORT.md').read_text(encoding='utf-8'))
            with Path('docs/research/TASK_STATUS.md').open('a',encoding='utf-8') as handle:
                handle.write('\n## Gen4 development completed\n\nGEN4_STATUS='+summary['VERDICT']+'\nGEN4_GATE_TRAINING=COMPLETE_50_OF_50\nFINAL_LOCKBOX_2025=CLOSED\nstrategy_metric_access_count=0\n\nSee GEN4_DEVELOPMENT_REPORT.md and immutable report_v1. Evidence POST_DEVELOPMENT_EXPLORATORY_EVIDENCE. Execution SHA='+m['git_sha']+'. No push.\n')
            print(canonical_json(summary),flush=True)
        except BaseException as exc:
            update(stage='TECHNICAL_FAILURE',VERDICT='GEN4_TECHNICAL_FAILURE',error_type=type(exc).__name__,error=str(exc))
            ex.write_once(ex.ROOT/'receipts'/('failure_'+stamp+'.json'),canonical_json(status));raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['freeze','run'],required=True);p.add_argument('--workers',type=int,default=4);args=p.parse_args(argv)
    if Path(sys.executable).resolve()!=ex.o.INTERPRETER.resolve():raise ValueError('Wrong interpreter')
    if args.stage=='freeze':
        with ex.file_lock(ex.ROOT/'coordinator.lock'):
            m=ex.freeze();print(canonical_json(dict(TRAINING_MANIFEST_SHA=ex.sha256(ex.MANIFEST),EXPECTED_GATE_FITS=m['expected_gate_fits'])))
    else:run(args.workers)


if __name__=='__main__':main()
