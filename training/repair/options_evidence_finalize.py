"""Read-only evidence verification, with a new receipt; no training or selection search."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import options_evidence as d
from training.repair import options_positive_evidence as c
from training.repair.options_evidence_verify import equal
from training.repair.options_cap_study import SOURCE,write,csv
from training.repair.options_v2 import verify_hashes
from training.v1.local_data import sha256
from training.v1.statistics import METRICS

def finalize(root,lock_path):
    started=time.perf_counter();lock=json.loads(lock_path.read_text());verify_hashes(lock['source']);verify_hashes(lock['protected']);verify_hashes(lock['diagnostic'])
    candidate=root/'candidate';opened=json.loads((candidate/'OPEN.json').read_text())
    assert opened['lock_sha256']==sha256(lock_path)
    assert pd.Timestamp(opened['opened_at'])>pd.Timestamp(lock['locked_at'])
    panel,*_=d.o.load(SOURCE);results=pd.read_csv(candidate/'PER_FOLD_SEED.csv');manifest=pd.read_csv(candidate/'LOG_MANIFEST.csv');checks=[]
    for fold in d.FOLDS:
        for seed in d.o.SEEDS:
            def env():
                e=d.o.environment(panel,fold['start'],fold['end'],seed,'final_verification');e.fold=fold['fold'];return e
            logs={}
            for m in [*d.BASES,c.CONFIG['name']]:
                row=manifest[(manifest.fold==fold['fold'])&(manifest.seed==seed)&(manifest.model==m)].iloc[0]
                assert sha256(row.path)==row.sha256
                log=d.load_log(row.path);logs[m]=log;e=env();e.reset()
                for target in log.target_weights:e.step(target)
                equal(log,d.o.ledger_frame(e.rows));metrics=d.o.ledger_metrics(log)
                record=results[(results.fold==fold['fold'])&(results.seed==seed)&(results.model==m)].iloc[0]
                for k in METRICS:np.testing.assert_allclose(record[k],metrics[k],rtol=1e-12,atol=1e-10)
                checks.append(dict(fold=fold['fold'],seed=seed,model=m,status='PASS'))
            replay=c.gate(env(),logs['Fixed50_50'],logs['OptionsEnsemble']);equal(logs[c.CONFIG['name']],replay)
            np.testing.assert_array_equal(logs[c.CONFIG['name']].beta,replay.beta)
    assert c.select(results)==json.loads((candidate/'SELECTION.json').read_text())
    summary=pd.read_csv(candidate/'SUMMARY.csv');perseed=results.groupby(['model','seed'])[list(METRICS)].mean()
    for row in summary.itertuples():
        x=perseed.loc[row.model,row.metric];np.testing.assert_allclose([row.mean,row.sample_sd],[x.mean(),x.std(ddof=1)],rtol=1e-12,atol=1e-10)
    previous=json.loads((root/'diagnostic/REPLAY_RECEIPT.json').read_text());assert previous['status']=='PASS' and previous['diagnostic_logs']==180
    csv(root/'FINAL_REPLAY_CHECKS.csv',pd.DataFrame(checks))
    write(root/'FINAL_VERIFICATION.json',dict(status='PASS_WITH_LIMITATIONS',finished_at=d.o.now(),seconds=time.perf_counter()-started,
        historical=d.o.core.preserve(),protected_files=len(lock['protected']),candidate_logs=50,diagnostic_logs=180,source_hashes_unchanged=True,
        candidate_selection=c.select(results),lockbox_2025='CLOSED',source_lock_sha256=sha256(lock_path)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();finalize(a.output,a.lock)
