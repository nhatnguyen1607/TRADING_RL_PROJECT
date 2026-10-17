"""Pre-fit input/checkpoint/scaler/test lock; no gate fitting or evaluation."""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import train_only_netgate as g
from training.v1.data import FoldScaler


def prepare():
    started=time.perf_counter();m=g.m;old=Path('docs/research/options_marginal_sleeve_20261016')
    prior=json.loads((old/'CONFIG_LOCK.json').read_text());protected=prior['protected'].copy()
    protected.update(json.loads((old/'PORTABLE_OUTPUT_MANIFEST.json').read_text()))
    protected[str(old/'PORTABLE_OUTPUT_MANIFEST.json')]=m.sha256(old/'PORTABLE_OUTPUT_MANIFEST.json')
    for p in [Path('training/repair/options_marginal_sleeve.py'),Path('training/repair/options_marginal_preflight.py'),Path('tests/repair/test_options_marginal_sleeve.py')]:
        protected[str(p)]=m.sha256(p)
    m.verify_hashes(protected);m.verify_hashes(prior['inputs']);m.verify_hashes(prior['source'])
    panel,cfg,split,train_lock=m.train.load(m.OLD)
    raw=pd.read_parquet(m.OLD/'panel.parquet');saved=json.loads((m.OLD/'SCALER.json').read_text())
    ref=FoldScaler().fit(raw[cfg['features']],split['train_start'],split['train_end'],fold=0,run_id='verify_only').snapshot()
    for k in ['mean','scale','variance']:np.testing.assert_array_equal(ref[k],saved[k])
    mutated=raw[cfg['features']].copy();mutated.loc[mutated.index>pd.Timestamp(split['train_end'])]+=1e6
    other=FoldScaler().fit(mutated,split['train_start'],split['train_end'],fold=0,run_id='mutation_only').snapshot()
    for k in ['mean','scale','variance']:np.testing.assert_array_equal(other[k],saved[k])
    registry=json.loads((m.OLD/'REGISTRY_LOCK.json').read_text());checkpoints=[]
    assert len(registry['fits'])==25
    for r in registry['fits']:
        assert m.sha256(r['checkpoint'])==r['checkpoint_hash']
        cp=torch.load(r['checkpoint'],map_location='cpu',weights_only=False)
        assert cp['identity']==registry['identity'] and not cp['pilot']
        assert (cp['model'],cp['seed'],cp['epoch'])==(r['model'],r['seed'],r['best_epoch'])
        fit=json.loads((Path(r['checkpoint']).parent/'COMPLETE.json').read_text())
        assert max(fit['history'],key=lambda x:x['validation']['sharpe'])['epoch']==r['best_epoch']
        checkpoints.append(dict(**r,status='PASS',expert_train_end=split['train_end'],expert_selection_end=split['validation_end']))
    timeline=pd.read_csv(m.OLD/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    rows=[]
    for name,fold,count in [('gate_fit',g.CONFIG['fit'],916),('gate_validation',g.CONFIG['validation'],252),
        *[('development',f,[125,128][f['fold']]) for f in g.CONFIG['folds']]]:
        env=m.e.d.o.environment(panel,fold['start'],fold['end'],11,'preflight','DQN')
        dates=env.dates[env.start_cutoff:env.end_index+1];assert len(dates)-1==count
        assert dates.is_unique and dates.is_monotonic_increasing
        for cut in dates[:-1]:m.e.validate_clock(timeline.loc[cut],cut)
        rows.append(dict(group=name,fold=fold['fold'],first_decision=str(dates[0]),first_execution=str(dates[1]),last_execution=str(dates[-1]),sessions=count))
    command=[sys.executable,'-m','unittest','tests.repair.test_train_only_netgate','tests.repair.test_options_sf_e2e',
        'tests.repair.test_self_financing','tests.repair.test_options_marginal_sleeve']
    t=time.perf_counter();tests=subprocess.run(command,capture_output=True,text=True)
    m.write(g.DOC/'TESTS.txt',tests.stdout+tests.stderr)
    if tests.returncode:raise RuntimeError('Tests failed; BLOCKED before fitting')
    m.csv(g.DOC/'CHECKPOINT_AUDIT.csv',pd.DataFrame(checkpoints));m.csv(g.DOC/'SPLITS.csv',pd.DataFrame(rows))
    m.write(g.DOC/'PREFLIGHT.json',dict(seconds=time.perf_counter()-started,test_seconds=time.perf_counter()-t,test_command=command,
        status='PASS',expert_scaler_train_only='EXACT_AND_FUTURE_MUTATION_PASS',checkpoint_count=25,
        protected=len(protected),historical=m.e.d.o.core.preserve(),python=sys.version,platform=platform.platform(),
        torch=torch.__version__,gate_fit_run=False,gate_evaluation_run=False,finished_at=m.e.d.o.now()))
    source=train_lock['source'].copy()
    for p in [Path('training/repair/train_only_netgate.py'),Path('training/repair/train_only_netgate_preflight.py'),
        Path('tests/repair/test_train_only_netgate.py'),g.DOC/'EXPERIMENT_PREREGISTRATION.md',g.DOC/'RERUN.ps1']:
        source[str(p)]=m.sha256(p)
    inputs=prior['inputs'].copy();inputs.update({str(p):m.sha256(p) for p in g.DOC.iterdir() if p.is_file()})
    m.write(g.DOC/'CONFIG_LOCK.json',dict(config=g.CONFIG,source=source,inputs=inputs,protected=protected,
        parent='dda402143fec32e8036e7aad721a01174ec6412d',locked_at=m.e.d.o.now(),candidate_count=1))
    print('Preflight PASS; no gate fit or evaluation opened',flush=True)


if __name__=='__main__':prepare()
