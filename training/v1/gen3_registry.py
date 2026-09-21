"""Gen3 execution identities, source reuse and append-only crash recovery."""
import json,os,platform,re,subprocess
from contextlib import contextmanager
from pathlib import Path
import psutil
import numpy as np
import pandas as pd
import torch
from .gen3_hold_dqn import ROOT as BASE,HoldConfig,SEEDS,INHERITED_LAMBDAS
from .metagate_pipeline import ENV,PANEL_HASH,FOLD_PATH,inputs,digest
from .gen2_execution import source_receipt,verify_source
from .data import FoldScaler
from .registry import RunRegistry,canonical_json
from .local_data import sha256,write_once
from .lockbox import guard_dates

EXPERIMENT_ID='generation3_hold_dqn_v1'
ROOT=BASE/EXPERIMENT_ID
MANIFEST=ROOT/'EXPERIMENT_MANIFEST.json'
FROZEN_IMPLEMENTATION='69c12f00fc53576872b77d70d081e22dee568f7b'
GEN2=Path('artifacts/upgrade_v1/gen2_dqn/generation2_dqn_gap_v1')
GEN2_HASH='fee09280adaf5f02fca5a5c55ca00a551c841746c88c3950987f7fda644457a1'
MODES=('V3_PRIMARY','V3_HOLD_ONLY')
SELECTION_HASHES=(
'a85ca4ebfb5745e7ca0b94361eb2aa623329e502af97b2dd32762ccb4e8df869',
'cd52dca703c3c7241c258a7c26e4e140a75af4db46262998aa3924e7b760f352',
'381b3fba612985be2bb728ce5323da75fb76656198f1d3edb9ba54a277ede729',
'457e26b1ba38065140522b89f580cc4742917bc79e5d34b0749d23a2ce017a26',
'2163b9a4adab1dd05da9c2be37d1b3cd9379f1d7c13bcd0fc93bb6a3445ef723')
CLASSICAL=('BuyHold','EqualWeight','RiskParity','MinVariance','VolTarget')
DOCS=[f'docs/research/GEN3_HOLD_DQN_{s}.md' for s in ('DESIGN','PREREGISTRATION','IMPLEMENTATION_AUDIT')]
METHOD_FILES=['training/v1/gen3_hold_dqn.py','training/v1/gen2_dqn.py','training/v1/experts.py',
 'training/v1/environment.py','training/v1/accounting.py','training/v1/data.py','training/v1/seeds.py',
 'training/v1/statistics.py','training/v1/classical.py','training/v1/metagate.py',
 'agents/dqn_agent.py','agents/ac_agent.py','models/dqn_net.py','models/research_layers.py','envs/trading_env.py','training/v1/registry.py','training/v1/lockbox.py','training/v1/local_data.py','training/v1/panels.py','training/v1/metagate_pipeline.py','training/v1/gen2_execution.py','training/v1/gen2_reporting.py',*DOCS]


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
def fit_key(k,mode,seed):return f'fit_fold{k}_{mode}_seed{seed}'


def frozen():
    m=read(MANIFEST)
    if sha256(MANIFEST)!=(ROOT/'EXPERIMENT_MANIFEST.sha256').read_text().strip():raise ValueError('Manifest changed')
    if git('rev-parse','HEAD')!=m['git_sha'] or git('status','--porcelain'):raise ValueError('Exact clean code identity required')
    for p,h in m['frozen_files'].items():
        if sha256(p)!=h:raise ValueError('Frozen input changed: '+p)
    if git('branch','--show-current')!='research/adaptive-meta-upgrade-v1':raise ValueError('Wrong research branch')
    if m['FINAL_LOCKBOX_2025']!='CLOSED' or m['strategy_metric_access_count']!=0:raise ValueError('Lockbox violation')
    return m


def freeze():
    if MANIFEST.exists():return frozen()
    if git('status','--porcelain') or git('branch','--show-current')!='research/adaptive-meta-upgrade-v1':raise ValueError('Wrong branch/dirty source')
    for p in METHOD_FILES:
        if git('rev-parse',FROZEN_IMPLEMENTATION+':'+p)!=git('rev-parse','HEAD:'+p):raise ValueError('Research method changed: '+p)
    if sha256(GEN2/'EXPERIMENT_MANIFEST.json')!=GEN2_HASH:raise ValueError('Gen2 identity changed')
    prior=read(GEN2/'EXPERIMENT_MANIFEST.json');panel,folds,active=inputs()
    if folds!=prior['folds'] or list(SEEDS)!=prior['seeds']:raise ValueError('Fold/seed change')
    if active['manifest_sha256']!=prior['dataset_manifest_hash']:raise ValueError('Dataset mismatch')
    selections={};sources={};experts={}
    checked={}
    def checked_source(record):
        path=str(Path(record['path']))
        if path not in checked:
            p=verify_source(record);meta=RunRegistry.verify(p)
            if meta['dataset_manifest_hash']!=active['manifest_sha256']:raise ValueError('Comparator data mismatch')
            checked[path]=meta
        return checked[path]
    for key,record in prior['expert_sources'].items():
        meta=checked_source(record);p=Path(record['path']);cfg=meta['config'];k=int(key.split('_')[0]);f=folds[k]
        if cfg['expert']!=prior['expert_config'] or cfg['environment']!=ENV or cfg['dataset_hash']!=PANEL_HASH:raise ValueError('Expert config mismatch')
        if sha256(p/'checkpoint.pt')!=record['checkpoint_hash'] or sha256(p/'scaler.json')!=record['scaler_hash']:raise ValueError('Expert checkpoint mismatch')
        # Reconfirm the exact prefix-fitted scaler without inspecting outcomes.
        snapshot=read(p/'scaler.json');prefix=panel.loc[f['train_start']:f['train_end']]
        expected=FoldScaler().fit(prefix[prior['features']],prefix.index[0],prefix.index[-1],fold=k,run_id='read_only_reuse_check').snapshot()
        for name in ('feature_names','mean','scale','fit_index_hash','fit_row_count','fit_start','fit_end'):
            if snapshot[name]!=expected[name]:raise ValueError('Scaler mismatch: '+name)
        experts[key]=record
    for k,f in enumerate(folds):
        sp=GEN2/f'GEN2_FOLD_{k}_SELECTION.json';choice=read(sp)
        if sha256(sp)!=SELECTION_HASHES[k]:raise ValueError('Preregistered selection hash changed')
        if choice['selected_lambda']!=INHERITED_LAMBDAS[k] or choice['manifest_hash']!=GEN2_HASH:raise ValueError('Inherited selection mismatch')
        selections[str(k)]=dict(path=str(sp),sha256=sha256(sp),lambda_change=choice['selected_lambda'])
        for seed in SEEDS:
            rec=prior['sources'][f'{k}_test_AC_{seed}'];meta=checked_source(rec)
            if meta['config']['checkpoint_hash']!=experts[f'{k}_AC_{seed}']['checkpoint_hash']:raise ValueError('AC stream checkpoint mismatch')
            sources[f'{k}_AC_{seed}']=rec
        index=read(GEN2/f'fold{k}_test_index.json')
        if len(index)!=45:raise ValueError('Comparator matrix incomplete')
        for row in index:
            meta=checked_source(row);cfg=meta['config'];model=row['model'];seed=row['seed']
            if meta['fold']!=f or cfg['dataset_hash']!=PANEL_HASH or cfg['environment']!=ENV:raise ValueError('Comparator fold/accounting mismatch')
            if model=='DQN_V2':
                if cfg['lambda_change']!=INHERITED_LAMBDAS[k] or cfg['selection_hash']!=sha256(sp):raise ValueError('V2 source not selected')
                ep=Path(cfg['expert_path']);em=RunRegistry.verify(ep)
                if em['config']['lambda_change']!=INHERITED_LAMBDAS[k] or em['config']['expert']!=prior['expert_config']:raise ValueError('V2 fit mismatch')
                if sha256(ep/'checkpoint.pt')!=cfg['checkpoint_hash']:raise ValueError('V2 checkpoint hash')
                experts[f'{k}_DQN_V2_{seed}']=source_receipt(ep)
            if model in CLASSICAL and cfg['classical']!=dict(lookback=60,min_observations=20,shrinkage=.1,ridge=1e-6,target_daily_vol=.01):raise ValueError('Classical definition changed')
            sources[f'{k}_{model}_{seed}']=source_receipt(row['path'])
    if len(sources)!=275 or len(experts)!=150:raise ValueError('Wrong source matrix')
    execution=['training/v1/gen3_registry.py','training/v1/gen3_execution.py','training/v1/gen3_reporting.py','scripts/run_gen3_hold_dqn.py']
    frozen_files={p:sha256(p) for p in METHOD_FILES+execution+[str(FOLD_PATH),str(GEN2/'EXPERIMENT_MANIFEST.json'),str(active['manifest_path']),'artifacts/upgrade_v1/data_manifest/ACTIVE_DATASET.json']}
    for r in selections.values():frozen_files[r['path']]=r['sha256']
    m=dict(experiment_id=EXPERIMENT_ID,git_sha=git('rev-parse','HEAD'),frozen_implementation_sha=FROZEN_IMPLEMENTATION,
        ORIGINAL_RESEARCH_HEAD_SHA='40da5866d145765e2d21c0c2dbfde036a1bc9fff',frozen_files=frozen_files,
        preregistration_hash=sha256(DOCS[1]),design_hash=sha256(DOCS[0]),implementation_audit_hash=sha256(DOCS[2]),
        dataset_hash=PANEL_HASH,dataset_manifest_hash=active['manifest_sha256'],features=prior['features'],
        preprocessing='EXACT_REUSED_PREFIX_ONLY_SCALER',environment=ENV,accounting_version='v1_causal',
        reward=prior['reward'],regularizer=prior['regularizer'],action_count=9,hold_action_index=8,
        HOLD='q=u=current internal holdings at decision cutoff; unchanged canonical PnL',
        policy='A=max(Q[0:8])-Q[8]; trade iff A>0; otherwise HOLD; exact ties HOLD; no tolerance',
        advantage_threshold=0,inherited_selections=selections,hold_only_lambda=0,hold_only_candidate_eligible=False,
        folds=folds,seeds=list(SEEDS),expert_config=prior['expert_config'],dqn_architecture=prior['dqn_architecture']+'_9_OUTPUTS',
        dqn_optimizer=prior['dqn_optimizer'],dqn_constructor_signature=prior['dqn_constructor_signature'],
        statistics=prior['statistics'],expert_sources=experts,sources=sources,expected_fits=100,
        completed_comparator_reuse_records=275,training_order='ALL100_BEFORE_EVALUATION_OR_INTERPRETATION',
        interpretation='POST_PHASE5_AND_GEN2_DEVELOPMENT_NOT_INDEPENDENT_CONFIRMATION',
        high_distance_diagnostic_threshold=.70,
        runtime_versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,psutil=psutil.__version__),
        interpreter=r'C:\Users\ADMIN\anaconda3\python.exe',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)
    write_once(MANIFEST,canonical_json(m));write_once(ROOT/'EXPERIMENT_MANIFEST.sha256',sha256(MANIFEST)+'\n')
    return m


@contextmanager
def file_lock(path):
    import msvcrt
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if path.stat().st_size==0:f.write(b'0');f.flush()
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def alive(owner):
    try:return abs(psutil.Process(owner['pid']).create_time()-owner['created'])<.001
    except psutil.NoSuchProcess:return False
    # AccessDenied is not evidence of death: propagate and STOP.


def verified(key):
    good=[]
    for p in sorted((ROOT/key).glob('*/completion.json')):
        if RunRegistry.verify(p.parent)['status']=='COMPLETE':good.append(p.parent)
    if len(good)>1:raise ValueError('Duplicate semantic completion')
    return good[0] if good else None


def same_identity(meta,model,config,fold,seed,m):
    if (meta['model']!=model or meta['config']!=config or meta['fold']!=fold or meta['seed']!=seed or
        meta['dataset_manifest_hash']!=m['dataset_manifest_hash'] or meta['git_sha']!=m['git_sha']):
        raise ValueError('Retry/reuse identity changed')


def begin(key,model,config,fold,seed,m):
    """Caller holds OS semantic-key lock for the entire attempt."""
    if not re.fullmatch('[A-Za-z0-9_-]+',key):raise ValueError('Unsafe semantic key')
    found=verified(key)
    if found:
        same_identity(RunRegistry.verify(found),model,config,fold,seed,m);return found,None
    previous=[]
    for rp in sorted((ROOT/key).glob('*/run.json')):
        p=rp.parent;meta=read(rp);same_identity(meta,model,config,fold,seed,m)
        if digest(meta['config'])!=meta['config_hash']:raise ValueError('Prior metadata corrupt')
        if not (p/'completion.json').exists():
            owner=read(p/'owner.json') if (p/'owner.json').exists() else None
            if owner is not None and alive(owner):raise RuntimeError('Prior creator still alive')
            # Semantic OS lock is held; a missing owner means creator crashed
            # between registry initialization and its first provenance write.
            audit=dict(reason='MACHINE_SHUTDOWN' if owner and owner['boot_time']!=psutil.boot_time() else 'PROCESS_CRASH',
                owner=owner,preserved_files={q.name:sha256(q) for q in p.iterdir() if q.is_file()},performance_driven=False)
            old=object.__new__(RunRegistry);old.path=p;old.run_id=meta['run_id'];old.metadata=meta
            if not (p/'failure.json').exists():old.write_json('failure.json',audit)
            old.complete('FAILED')
        status=RunRegistry.verify(p)
        failure=read(p/'failure.json')
        if status['status']!='FAILED' or failure.get('reason') not in ('MACHINE_SHUTDOWN','PROCESS_CRASH','FILESYSTEM_FAILURE','ENVIRONMENT_FAILURE','REGISTRY_FAILURE','DETERMINISTIC_IMPLEMENTATION_BUG'):
            raise RuntimeError('Failure is not an authorized technical retry')
        previous.append(dict(path=str(p),completion_hash=sha256(p/'completion.json'),reason=failure['reason']))
    run=RunRegistry(ROOT/key,model=model,config=config,fold=fold,seed=seed,dataset_manifest_hash=m['dataset_manifest_hash'])
    run.write_json('owner.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),boot_time=psutil.boot_time()))
    if previous:run.write_json('replacement.json',dict(previous=previous,RETRAINS_DUE_TO_PERFORMANCE=0))
    return None,run


def fail(run,exc):
    if not (run.path/'completion.json').exists():
        reason='FILESYSTEM_FAILURE' if isinstance(exc,OSError) else 'ENVIRONMENT_FAILURE'
        if not (run.path/'failure.json').exists():run.write_json('failure.json',dict(reason=reason,type=type(exc).__name__,message=str(exc),performance_driven=False))
        run.complete('FAILED')


def fit_records():
    rows=[]
    for k in range(5):
        for mode in MODES:
            for seed in SEEDS:
                p=verified(fit_key(k,mode,seed))
                if p:rows.append(dict(fold=k,mode=mode,seed=seed,**source_receipt(p)))
    return rows


def training_complete():
    m=frozen();rows=fit_records()
    if len(rows)!=100:raise RuntimeError('All100 verified fits required before evaluation/report')
    for r in rows:
        meta=RunRegistry.verify(r['path'])
        if meta['config']['manifest_hash']!=sha256(MANIFEST):raise ValueError('Fit belongs to another experiment')
    value=dict(manifest_hash=sha256(MANIFEST),fits=rows,primary=50,hold_only=50)
    write_once(ROOT/'TRAINING_COMPLETE.json',canonical_json(value));return value
