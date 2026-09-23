"""Run auxiliary OOF fits and materialize coverage; never implement/train a gate."""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import psutil
from training.v1 import gen4_oof as o
from training.v1.registry import canonical_json


def worker(job):
    kind,key=job
    if kind=='fit':return o.train(key)
    if kind=='predict':return o.predict(key)
    raise ValueError('Only auxiliary fit/prediction jobs allowed')


def run(workers):
    if workers!=4:raise ValueError('Exactly4 workers required')
    with o.file_lock(o.ROOT/'coordinator.lock'):
        m=o.frozen();monitor=o.ROOT/'COORDINATOR.json'
        if monitor.exists() and o.prior.alive(o.read(monitor)):raise RuntimeError('Coordinator still alive')
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        status=dict(pid=os.getpid(),created=psutil.Process().create_time(),boot_time=psutil.boot_time(),workers=workers,stage='PREFLIGHT',manifest_sha=o.sha256(o.MANIFEST),counts=m['counts'],new_complete=0,TECHNICAL_RERUNS=0,RETRAINS_DUE_TO_PERFORMANCE=0,GEN4_PERFORMANCE_ACCESSED='NO',GEN4_GATE_TRAINING_STARTED='NO',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)
        def update(**kwargs):
            status.update(kwargs);temp=o.ROOT/('monitor_'+stamp+'.tmp');temp.write_text(canonical_json(status),encoding='utf-8');os.replace(temp,monitor)
        o.write_once(o.ROOT/'receipts'/('launch_'+stamp+'.json'),canonical_json(status));update()
        try:
            o.check_final(m['final_experts'])
            missing=[]
            for pk,s in m['specs'].items():
                if s['source'] is not None:o.source_for(s,m)
                else:
                    path=o.complete(o.ROOT/'dqn_v3'/o.run_key(s,m))
                    if path is None:missing.append(pk)
                    else:o.source_for(s,m);status['new_complete']+=1
            missing.sort(key=lambda pk:(m['specs'][pk]['prefix_end'],m['specs'][pk]['lambda_change'],list(o.SEEDS).index(m['specs'][pk]['seed'])))
            with ProcessPoolExecutor(max_workers=workers) as pool:
                update(stage='AUXILIARY_TRAINING',scheduled=[dict(prefix=m['specs'][pk]['prefix_end'],lambda_change=m['specs'][pk]['lambda_change'],seed=m['specs'][pk]['seed']) for pk in missing])
                futures={pool.submit(worker,('fit',pk)):pk for pk in missing}
                for future in as_completed(futures):
                    try:future.result()
                    except BaseException:
                        for pending in futures:pending.cancel()
                        raise
                    status['new_complete']+=1
                    update(TECHNICAL_RERUNS=len(list(o.ROOT.glob('dqn_v3/*/*/replacement.json'))))
                    print(f"AUXILIARY_FITS_COMPLETE={status['new_complete']}/{m['counts']['DQN_V3']['new']}",flush=True)
                # All sources COMPLETE before any OOF materialization; no reporting stage.
                for s in m['specs'].values():o.source_for(s,m)
                o.write_once(o.ROOT/'receipts/AUXILIARY_FITS_COMPLETE.json',canonical_json(dict(manifest_sha=o.sha256(o.MANIFEST),new_complete=status['new_complete'],unique_complete=200)))
                update(stage='OOF_PREDICTION_MATERIALIZATION',predictions_complete=0)
                predictions=[pool.submit(worker,('predict',pk)) for pk in m['specs']]
                for future in as_completed(predictions):
                    try:future.result()
                    except BaseException:
                        for pending in predictions:pending.cancel()
                        raise
                    status['predictions_complete']+=1;update()
            summary=o.finish(m);update(stage='COMPLETE',VERDICT=summary['VERDICT'],TECHNICAL_RERUNS=summary['TECHNICAL_RERUNS'])
            o.write_once(o.ROOT/'receipts'/('completed_'+stamp+'.json'),canonical_json(summary))
            # Documentation only after every worker exits and all coverage checks pass.
            doc=Path('docs/research/GEN4_OOF_COVERAGE_COMPLETION.md')
            o.write_once(doc,'# Gen4 OOF coverage completion\n\n```json\n'+canonical_json(summary)+'```\n\nNo Gen4 portfolio performance calculated. No gate implemented or trained. All500 logical requirements are verified in the immutable OOF_COVERAGE_COMPLETE.json receipt.\n')
            with Path('docs/research/TASK_STATUS.md').open('a',encoding='utf-8') as handle:
                handle.write('\n## Gen4 auxiliary coverage completed\n\nGEN4_STATUS=OOF_COVERAGE_COMPLETE_GATE_NOT_IMPLEMENTED\nGEN4_OOF_AUXILIARY_TRAINING=COMPLETE\nGEN4_GATE_IMPLEMENTATION=NOT_STARTED\nGEN4_GATE_TRAINING=NOT_STARTED\nFINAL_LOCKBOX_2025=CLOSED\nstrategy_metric_access_count=0\n\nSee GEN4_OOF_COVERAGE_COMPLETION.md and the immutable coverage receipt. Execution SHA='+m['git_sha']+'. No push.\n')
            print(canonical_json(summary),flush=True)
        except BaseException as exc:
            update(stage='TECHNICAL_FAILURE',error_type=type(exc).__name__,error=str(exc))
            o.write_once(o.ROOT/'receipts'/('failure_'+stamp+'.json'),canonical_json(status));raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['audit','freeze','run'],required=True);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if Path(sys.executable).resolve()!=o.INTERPRETER.resolve():raise ValueError('Wrong interpreter')
    if args.stage=='audit':
        a,_=o.audit();print(canonical_json(dict(counts=a['counts'],reclassification=a['reclassification'],logical=500,unique=200)))
    elif args.stage=='freeze':
        with o.file_lock(o.ROOT/'coordinator.lock'):
            m=o.freeze();print(canonical_json(dict(manifest_sha=o.sha256(o.MANIFEST),counts=m['counts'])))
    else:run(args.workers)


if __name__=='__main__':main()
