"""Frozen Gen4 execution orchestration; no changes to the gate or experts."""
import json
import os
import time
from pathlib import Path
from contextlib import contextmanager
from types import FunctionType
import pandas as pd
import torch
from . import gen4_oof as o
from . import gen4_metagate as gate
from . import gen4_reporting as reporting
from .registry import RunRegistry,canonical_json
from .local_data import sha256,write_once
from .metagate_pipeline import inputs,environment,expert_features,digest,completed
from .lockbox import guard_dates

EXPERIMENT_ID='generation4_anchored_residual_v1'
ROOT=Path('artifacts/upgrade_v1/gen4_residual_metagate')/EXPERIMENT_ID
MANIFEST=ROOT/'GEN4_RESEARCH_TRAINING_MANIFEST.json'
IMPLEMENTATION_SHA='ba41b917c21f584dac3f30cb68b101f432af5984'
METHOD_FILES=['training/v1/gen4_metagate.py','training/v1/gen4_reporting.py','tests/v1/test_gen4_metagate.py','docs/research/GEN4_RESIDUAL_METAGATE_PREREGISTRATION.md','docs/research/GEN4_RESIDUAL_METAGATE_DESIGN.md','docs/research/GEN4_RESIDUAL_METAGATE_IMPLEMENTATION_AUDIT.md']
read=o.read
file_lock=o.file_lock
STEP_RECEIPT='STEP1.json'
PATCH_FILES=('training/v1/gen4_execution.py','tests/v1/test_gen4_execution.py')


def same_identity(meta,model,config,fold,seed,m):
    allowed=m.get('technical_code_lineage',[m['git_sha']])
    if meta['git_sha'] not in allowed:raise ValueError('Unapproved execution code lineage')
    o.prior.same_identity(dict(meta,git_sha=m['git_sha']),model,config,fold,seed,m)


class _ExecutionPrior:
    def __getattr__(self,name):return same_identity if name=='same_identity' else getattr(o.prior,name)

# Bind the tested registry functions to a new namespace; never mutate OOF globals.
_registry=dict(o.begin.__globals__,ROOT=ROOT,PURPOSE='GEN4_RESEARCH_GATE_ONLY',prior=_ExecutionPrior())
for _name in ('isolated','complete','begin','fail'):
    _fn=getattr(o,_name);_registry[_name]=FunctionType(_fn.__code__,_registry,_name,_fn.__defaults__)
complete=_registry['complete'];begin=_registry['begin'];fail=_registry['fail']


def source_record(path):
    path=Path(path);meta=RunRegistry.verify(path)
    if meta['status']!='COMPLETE':raise ValueError('Source not complete')
    return dict(path=str(path),completion_hash=sha256(path/'completion.json'),config_hash=meta['config_hash'],git_sha=meta['git_sha'],trades_hash=sha256(path/'trades.csv'))


def source_path(record):
    p=Path(record['path']);meta=RunRegistry.verify(p)
    if meta['status']!='COMPLETE' or sha256(p/'completion.json')!=record['completion_hash'] or meta['config_hash']!=record['config_hash'] or sha256(p/'trades.csv')!=record['trades_hash']:raise ValueError('Frozen source changed')
    return p


def freeze():
    if MANIFEST.exists():return frozen()
    if o.prior.git('status','--porcelain') or o.prior.git('branch','--show-current')!='research/adaptive-meta-upgrade-v1':raise ValueError('Clean research branch required')
    for p in METHOD_FILES:
        if o.prior.git('rev-parse',IMPLEMENTATION_SHA+':'+p)!=o.prior.git('rev-parse','HEAD:'+p):raise ValueError('Frozen gate method changed')
    coverage=gate.verify_coverage();panel,folds,active=inputs();old=read(o.prior.MANIFEST);gate.market_context(panel)
    if o.runtime_versions()!=old['runtime_versions']:raise ValueError('Runtime mismatch')
    sources={};finals={};optional_g1={}
    training=read(o.prior.ROOT/'TRAINING_COMPLETE.json')['fits']
    for k,f in enumerate(folds):
        index=read(o.prior.ROOT/f'fold{k}_test_index.json')
        for seed in o.SEEDS:
            fit=next(x for x in training if x['mode']=='V3_PRIMARY' and x['fold']==k and x['seed']==seed)
            ac=old['expert_sources'][f'{k}_AC_{seed}'];dp=Path(fit['path']);ap=Path(ac['path'])
            finals[f'{k}_{seed}']=dict(DQN_V3=dict(path=str(dp),checkpoint_hash=sha256(dp/'checkpoint.pt')),AC=dict(path=str(ap),checkpoint_hash=sha256(ap/'checkpoint.pt')))
            for name in ('G0_V3','G0_V2','G0_V1','DQN_V3'):
                row=next(x for x in index if x['model']==name and x['seed']==seed)
                sources[f'{k}_{name}_{seed}']=source_record(row['path'])
            sources[f'{k}_AC_{seed}']=source_record(old['sources'][f'{k}_AC_{seed}']['path'])
            # Provenance only. No new financial metric, evaluation or fit here.
            for name in ('AC','DQN_V3'):
                gate.load_final_stream(sources[f'{k}_{name}_{seed}']['path'],name,k,seed,f,'test')
            candidate=completed(Path('artifacts/upgrade_v1/metagate/test')/f'fold{k}_G1_seed{seed}')
            if candidate:optional_g1[f'{k}_G1_{seed}']=source_record(candidate)
        for name in reporting.CLASSICAL:
            row=next(x for x in index if x['model']==name)
            sources[f'{k}_{name}_42']=source_record(row['path'])
    if len(optional_g1)==50:sources.update(optional_g1)
    for key,record in sources.items():
        meta=RunRegistry.verify(record['path']);k=int(key.split('_')[0]);f=folds[k]
        if meta['dataset_manifest_hash']!=active['manifest_sha256']:raise ValueError('Comparator dataset mismatch')
        if meta['protocol_version']!='v1_causal' or meta['cost_mode']!='proportional_target_L1':raise ValueError('Comparator accounting mismatch')
        dates=pd.read_csv(Path(record['path'])/'trades.csv',usecols=['date']).date
        guard_dates(dates)
        if not pd.DatetimeIndex(dates).equals(panel.loc[f['test_start']:f['test_end']].index):raise ValueError('Comparator calendar mismatch')
    files=METHOD_FILES+['training/v1/gen4_execution.py','training/v1/gen4_research_report.py','scripts/run_gen4_research.py','tests/v1/test_gen4_execution.py','docs/research/GEN4_RESEARCH_EXECUTION_AUDIT.md']
    m=dict(experiment_id=EXPERIMENT_ID,git_sha=o.prior.git('rev-parse','HEAD'),implementation_sha=IMPLEMENTATION_SHA,OOF_manifest_sha=gate.OOF_MANIFEST_SHA,OOF_receipt_sha=gate.OOF_RECEIPT_SHA,
        frozen_files=dict(coverage.manifest['frozen_files'],**{p:sha256(p) for p in files}),implementation_audit_hash=sha256(METHOD_FILES[-1]),preregistration_hash=sha256(METHOD_FILES[3]),dataset_hash=o.PANEL_HASH,dataset_manifest_hash=active['manifest_sha256'],final_experts=finals,sources=sources,folds=folds,seeds=list(o.SEEDS),expected_gate_fits=50,
        equation='alpha_DQN=0.50+0.10*tanh(b+theta^T*z)',bounds=[.4,.6],features=list(gate.FEATURES),hidden_layers=0,stateful_alpha=False,missing_context='ANCHOR_0.50_NO_NEW_IMPUTATION',standardization='FINITE_UNIQUE_OOF_TRAIN_ONLY;STRICTLY_BEFORE_EVALUATION',
        objective='NEGATIVE_CANONICAL_NET_LOG_GROWTH_EQUAL_OOF_BLOCK_MEAN',optimizer=gate.OPTIMIZER,epochs=20,gradient_clip=1,initialization='ALL_ZERO',precision='float64;canonical_float32_targets',batching='FULL_BATCH_EQUAL_BLOCKS',environment=o.ENV,
        statistics=reporting.BOOTSTRAP,success_criteria=dict(median_paired_sharpe='>0',favorable_folds='>=4/5',median_paired_turnover='<=0',median_paired_cost='<=0',median_paired_absolute_drawdown='<=0',every_fold_median_paired_absolute_drawdown='<=0.015',integrity='PASS',performance_retrains=0),
        runtime_versions=o.runtime_versions(),interpreter=str(o.INTERPRETER),secondary_comparators=['G0_V2','G0_V1','DQN_V3','AC']+(['G1'] if len(optional_g1)==50 else []),G1_note='Historical older-expert-generation comparator' if len(optional_g1)==50 else 'No complete compatible50-run G1 matrix; omitted',
        EVIDENCE_LABEL='POST_DEVELOPMENT_EXPLORATORY_EVIDENCE',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0,ORIGINAL_RESEARCH_HEAD_SHA='40da5866d145765e2d21c0c2dbfde036a1bc9fff')
    write_once(MANIFEST,canonical_json(m));write_once(MANIFEST.with_suffix('.sha256'),sha256(MANIFEST)+'\n');return m


def frozen():
    m=read(MANIFEST)
    if sha256(MANIFEST)!=MANIFEST.with_suffix('.sha256').read_text().strip():raise ValueError('Training manifest changed')
    head=o.prior.git('rev-parse','HEAD')
    if o.prior.git('status','--porcelain'):raise ValueError('Exact clean research code required')
    overrides={}
    if head!=m['git_sha']:
        patch_path=ROOT/'WINDOWS_RECEIPT_EXECUTION_PATCH.json';patch=read(patch_path)
        if patch['reason']!='WINDOWS_MAX_PATH_PROGRESS_RECEIPT' or patch['training_manifest_sha']!=sha256(MANIFEST):raise ValueError('Unapproved technical patch')
        if patch['original_code_sha']!=m['git_sha'] or patch['execution_code_sha']!=head or o.prior.git('rev-parse','HEAD^')!=m['git_sha']:raise ValueError('Wrong technical code lineage')
        if set(patch['files'])!=set(PATCH_FILES):raise ValueError('Technical patch scope changed')
        for name,record in patch['files'].items():
            if record['original_sha256']!=m['frozen_files'][name] or record['patched_sha256']!=sha256(name):raise ValueError('Technical patch hash mismatch')
            overrides[name]=record['patched_sha256']
        m=dict(m,original_code_sha=m['git_sha'],git_sha=head,technical_code_lineage=[m['git_sha'],head],technical_patch_sha=sha256(patch_path))
    if o.prior.git('branch','--show-current')!='research/adaptive-meta-upgrade-v1':raise ValueError('Wrong branch')
    if o.runtime_versions()!=m['runtime_versions']:raise ValueError('Runtime changed')
    if sha256(o.MANIFEST)!=m['OOF_manifest_sha'] or sha256(o.ROOT/'receipts/OOF_COVERAGE_COMPLETE.json')!=m['OOF_receipt_sha']:raise ValueError('OOF identity changed')
    for p,h in m['frozen_files'].items():
        if sha256(p)!=overrides.get(p,h):raise ValueError('Frozen file changed: '+p)
    if m['FINAL_LOCKBOX_2025']!='CLOSED' or m['strategy_metric_access_count']!=0:raise ValueError('Lockbox violation')
    return m


def identity(k,seed,m):
    if k not in range(5) or seed not in m['seeds']:raise ValueError('Unregistered pairing')
    return dict(experiment_id=EXPERIMENT_ID,outer_fold=k,expert_seed=seed,gate_method='ANCHORED_RESIDUAL_LINEAR7',training_manifest_sha=sha256(MANIFEST),OOF_manifest_sha=m['OOF_manifest_sha'],final_experts=m['final_experts'][f'{k}_{seed}'])


def fit_key(k,seed,m):return 'fit_'+digest(identity(k,seed,m))


def fit_path(k,seed,m):
    p=complete(ROOT/fit_key(k,seed,m))
    if p is not None:same_identity(RunRegistry.verify(p),'GEN4_GATE',identity(k,seed,m),m['folds'][k],seed,m)
    return p


def coverage_reference():
    m=read(o.MANIFEST);r=read(o.ROOT/'receipts/OOF_COVERAGE_COMPLETE.json');gate.validate_receipt(m,r,sha256(o.MANIFEST))
    predictions={x['physical_fit_key']:dict(path=x['prediction_path'],sha256=x['prediction_hash']) for x in r['requirements']}
    return gate.Coverage(m,r,predictions)



@contextmanager
def operational_progress(k,seed,run):
    from torch.optim.optimizer import register_optimizer_step_post_hook
    started=time.monotonic();count=0
    def observed(optimizer,args,kwargs):
        nonlocal count
        count+=1
        if count==1:run.write_json(STEP_RECEIPT,dict(fold=k,expert_seed=seed,epoch=1,PERFORMANCE_SUMMARY_ACCESSED_DURING_FIT='NO'))
        if count==1 or count%5==0:print(f'gate fold={k} expert_seed={seed} epoch={count}/20 elapsed={time.monotonic()-started:.1f}s',flush=True)
    handle=register_optimizer_step_post_hook(observed)
    try:yield
    finally:handle.remove()


def train(k,seed):
    torch.set_num_threads(1);m=frozen();cfg=identity(k,seed,m);key=fit_key(k,seed,m);f=m['folds'][k]
    with file_lock(ROOT/'locks'/key):
        found,run=begin(ROOT/key,'GEN4_GATE',cfg,f,seed,m)
        if found:return str(found)
        try:
            print(f'START gate fold={k} expert_seed={seed} epoch=0/20; preparing verified OOF',flush=True);start=time.monotonic()
            coverage=coverage_reference();blocks=gate.assemble_oof(coverage,k,seed)
            # Frozen fit_gate performs a full500-cell registry/strict-date audit
            # again before its first optimization step and rebuilds training data.
            with operational_progress(k,seed,run):
                model,scaler,history=gate.fit_gate(blocks,f,seed,coverage=coverage)
            run.write_json('parameters.json',gate.parameter_record(model,scaler));scaler.save(run.path/'scaler.json')
            run.save_checkpoint('gate.pt',dict(state_dict=model.state_dict(),training_manifest_sha=sha256(MANIFEST),OOF_manifest_sha=m['OOF_manifest_sha'],fold=k,expert_seed=seed))
            run.write_json('history.json',history);run.complete()
            print(f'COMPLETE gate fold={k} expert_seed={seed} epoch=20/20 elapsed={time.monotonic()-start:.1f}s',flush=True);return str(run.path)
        except Exception as exc:fail(run,exc);raise


def require_fits(m):
    records=[]
    for k in range(5):
        for seed in m['seeds']:
            p=fit_path(k,seed,m)
            if p is None:raise ValueError('All50 gate fits required before evaluation/report')
            records.append(dict(fold=k,seed=seed,path=str(p),completion_hash=sha256(p/'completion.json'),checkpoint_hash=sha256(p/'gate.pt')))
    return records


def evaluate(k,seed):
    torch.set_num_threads(1);m=frozen();require_fits(m);f=m['folds'][k];fit=fit_path(k,seed,m)
    cfg=dict(identity(k,seed,m),stage='DEVELOPMENT_TEST',gate_checkpoint_hash=sha256(fit/'gate.pt'));key='test_'+digest(cfg)
    with file_lock(ROOT/'locks'/key):
        found,run=begin(ROOT/key,'GEN4_TEST',cfg,f,seed,m)
        if found:return str(found)
        try:
            streams={};paths={}
            for name in ('AC','DQN_V3'):
                src=source_path(m['sources'][f'{k}_{name}_{seed}']);streams[name],paths[name]=gate.load_final_stream(src,name,k,seed,f,'test')
            panel,_,_=inputs();panel.attrs['feature_cols']=expert_features(panel)
            context=gate.market_context(panel).loc[pd.DatetimeIndex(streams['AC'].decision_cutoff)]
            env=environment(panel,f['test_start'],f['test_end'],seed,k,run.run_id)
            model=gate.ResidualGate();ck=torch.load(fit/'gate.pt',map_location='cpu',weights_only=True)
            if ck['training_manifest_sha']!=sha256(MANIFEST):raise ValueError('Wrong gate checkpoint')
            model.load_state_dict(ck['state_dict']);scaler=gate.ContextScaler.load(fit/'scaler.json')
            log=gate.evaluate(env,streams['AC'],streams['DQN_V3'],context,model,scaler,final_paths=paths,stage='test')
            log['inner_block']=int(f['test_start'][:4]);log['dataset_manifest_hash']=m['dataset_manifest_hash'];log['training_manifest_sha']=sha256(MANIFEST)
            # Serialize nested provenance without changing scalar round-trip floats.
            for c in log:
                if any(isinstance(v,(dict,list)) for v in log[c]):log[c]=log[c].map(lambda v:json.dumps(v,sort_keys=True,allow_nan=False) if isinstance(v,(dict,list)) else v)
            run.write_csv('trades.csv',log);run.complete();return str(run.path)
        except Exception as exc:fail(run,exc);raise


def test_path(k,seed,m):
    fit=fit_path(k,seed,m)
    if fit is None:raise ValueError('Missing gate fit')
    cfg=dict(identity(k,seed,m),stage='DEVELOPMENT_TEST',gate_checkpoint_hash=sha256(fit/'gate.pt'));p=complete(ROOT/('test_'+digest(cfg)))
    if p is None:raise ValueError('Missing development evaluation')
    same_identity(RunRegistry.verify(p),'GEN4_TEST',cfg,m['folds'][k],seed,m);return p
