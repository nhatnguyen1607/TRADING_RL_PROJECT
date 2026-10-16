"""Metadata/scaler/checkpoint preflight; never evaluates the market candidate."""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import options_marginal_sleeve as m
from training.v1.data import FoldScaler


def prepare():
    started=time.perf_counter();doc=m.DOC;prior=Path('docs/research/options_signal_audit_20261016')
    spec=prior/'EXPERIMENT_PREREGISTRATION.md';old=json.loads((prior/'INPUT_LOCK.json').read_text())
    assert m.sha256(spec)==old['proposal_spec_sha256']
    protected=json.loads((prior/'PROTECTED.json').read_text())
    protected.update(json.loads((prior/'OUTPUT_MANIFEST.json').read_text()))
    protected[str(prior/'OUTPUT_MANIFEST.json')]=m.sha256(prior/'OUTPUT_MANIFEST.json')
    m.verify_hashes(protected);m.verify_hashes(old['inputs']);m.verify_hashes(old['checkpoints'])
    panel,cfg,split,lock=m.train.load(m.OLD)
    assert cfg['eval_groups']['development']==m.CONFIG['folds'] and m.CONFIG['seeds']==m.e.d.o.SEEDS
    unscaled=pd.read_parquet(m.OLD/'panel.parquet');saved=json.loads((m.OLD/'SCALER.json').read_text())
    fit=FoldScaler().fit(unscaled[cfg['features']],split['train_start'],split['train_end'],fold=0,run_id='verification_only').snapshot()
    for k in ['mean','scale','variance']:np.testing.assert_array_equal(fit[k],saved[k])
    for k in ['fit_start','fit_end','fit_row_count','fit_index_hash','feature_names']:assert fit[k]==saved[k]
    # Mutation regression: future-only feature changes cannot change train moments.
    altered=unscaled[cfg['features']].copy();altered.loc[altered.index>pd.Timestamp(split['train_end'])]+=1e6
    mutated=FoldScaler().fit(altered,split['train_start'],split['train_end'],fold=0,run_id='mutation_only').snapshot()
    for k in ['mean','scale','variance']:np.testing.assert_array_equal(mutated[k],saved[k])
    assert saved['fit_row_count']==1198 and len(cfg['core_features'])==48 and len(cfg['features'])==51
    registry=json.loads((m.OLD/'REGISTRY_LOCK.json').read_text());assert len(registry['fits'])==25
    assert {(r['model'],r['seed']) for r in registry['fits']}=={(model,s) for model in m.e.EXPERTS for s in m.CONFIG['seeds']}
    checkpoints=[]
    for ref in registry['fits']:
        assert m.sha256(ref['checkpoint'])==ref['checkpoint_hash']==old['checkpoints'][ref['checkpoint']]
        state=torch.load(ref['checkpoint'],map_location='cpu',weights_only=False)
        assert state['identity']==registry['identity'] and not state['pilot']
        assert (state['seed'],state['model'],state['epoch'])==(ref['seed'],ref['model'],ref['best_epoch'])
        complete=json.loads((Path(ref['checkpoint']).parent/'COMPLETE.json').read_text())
        history=complete['history'];best=max(history,key=lambda r:r['validation']['sharpe'])
        assert best['epoch']==ref['best_epoch']
        checkpoints.append(dict(**ref,identity=state['identity'],hash_status='PASS',selection='validation max Sharpe earliest tie PASS'))
    timeline=pd.read_csv(m.OLD/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    calendars=[]
    for fold in m.CONFIG['folds']:
        env=m.e.d.o.environment(panel,fold['start'],fold['end'],11,'preflight','DQN')
        dates=env.dates[env.start_cutoff:env.end_index+1]
        assert dates.is_unique and dates.is_monotonic_increasing
        for cut in dates[:-1]:m.e.validate_clock(timeline.loc[cut],cut)
        n=len(dates)-1;assert n==[125,128][fold['fold']]
        calendars.append(dict(fold=fold['fold'],sessions=n,first_execution=str(dates[1]),last_execution=str(dates[-1]),availability='ASSUMED_PASS_NOT_VENDOR_PROOF'))
    command=[sys.executable,'-m','unittest','tests.repair.test_options_marginal_sleeve',
        'tests.repair.test_options_sf_e2e','tests.repair.test_self_financing']
    test_start=time.perf_counter();test=subprocess.run(command,capture_output=True,text=True)
    m.write(doc/'PREFLIGHT_TESTS.txt',test.stdout+test.stderr)
    if test.returncode:raise RuntimeError('Preflight tests failed; preserve receipt, no candidate run')
    m.csv(doc/'CHECKPOINT_AUDIT.csv',pd.DataFrame(checkpoints));m.csv(doc/'CALENDAR_PREFLIGHT.csv',pd.DataFrame(calendars))
    m.write(doc/'PREFLIGHT.json',dict(completed_at=m.e.d.o.now(),seconds=time.perf_counter()-started,test_seconds=time.perf_counter()-test_start,
        test_command=command,test_returncode=test.returncode,scaler='EXACT_TRAIN_ONLY_AND_FUTURE_MUTATION_PASS',
        fit_row_count=1198,fit_end=saved['fit_end'],feature_order=saved['feature_names'],checkpoints=25,
        historical=m.e.d.o.core.preserve(),protected=len(protected),python=sys.version,platform=platform.platform(),
        torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,candidate_evaluated=False))
    sources=lock['source'].copy()
    for p in [Path('training/repair/options_marginal_sleeve.py'),Path(__file__),Path('tests/repair/test_options_marginal_sleeve.py'),
        doc/'TIMING_PROTOCOL.md',doc/'RERUN.ps1',spec]:sources[str(p.relative_to(Path.cwd()) if p.is_absolute() else p)]=m.sha256(p)
    inputs={**old['inputs'],**old['checkpoints']}
    inputs.update({str(p):m.sha256(p) for p in doc.iterdir() if p.is_file()})
    m.write(doc/'CONFIG_LOCK.json',dict(config=m.CONFIG,source=sources,inputs=inputs,protected=protected,
        locked_at=m.e.d.o.now(),parent='dd8e0716fa5877c5aebacc0f3dc29f055a805923',spec_sha256=old['proposal_spec_sha256'],
        changes='Timing event semantics clarified; no formula/guard/data/checkpoint change',candidate_count=1))
    print('PREFLIGHT PASS: 25 checkpoints, train-only scaler, calendars, tests, protected hashes',flush=True)


if __name__=='__main__':prepare()
