"""Gen4 auxiliary crossfit infrastructure only; no gate or portfolio reporting."""
import csv
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import psutil
import torch
from agents.ac_agent import ACAgent
from . import gen3_registry as prior
from .gen3_hold_dqn import HoldConfig, HoldDQNAgent, INHERITED_LAMBDAS, SEEDS
from .gen3_execution import fit_hold, hold_environment
from .metagate_pipeline import inputs, ENV, PANEL_HASH, scaled_frame, environment, digest
from .experts import ExpertConfig, evaluate_agent
from .data import FoldScaler
from .registry import RunRegistry, canonical_json
from .local_data import sha256, write_once
from .lockbox import guard_dates

ROOT = Path('artifacts/upgrade_v1/gen4_residual_metagate/oof_experts')
MATRIX = Path('docs/research/GEN4_OOF_EXPERT_COVERAGE_MATRIX.csv')
MANIFEST = ROOT/'manifests/GEN4_OOF_AUXILIARY_MANIFEST.json'
INTERPRETER = Path(r'C:\Users\ADMIN\anaconda3\python.exe')
PURPOSE = 'GEN4_OOF_CROSSFIT_ONLY'
PRIOR_HASH = '355681f438bf346a3bbd112318e446e20a8f6f9d8b79dd9277e7182f2e4022ee'
TECHNICAL = {'MACHINE_SHUTDOWN','PROCESS_CRASH','FILESYSTEM_FAILURE','ENVIRONMENT_FAILURE','REGISTRY_FAILURE','DETERMINISTIC_IMPLEMENTATION_BUG'}
read = prior.read
file_lock = prior.file_lock


def matrix_rows(path=MATRIX):
    with Path(path).open(encoding='utf-8-sig',newline='') as handle:
        rows=list(csv.DictReader(handle))
    if len(rows)!=500:raise ValueError('Coverage matrix must have500 logical rows')
    logical=set();physical={}
    for r in rows:
        k=int(r['outer_fold']);seed=int(r['seed']);year=int(r['oof_execution_start'][:4])
        if k not in range(5) or seed not in SEEDS or r['expert'] not in ('AC','DQN_V3'):raise ValueError('Unregistered requirement')
        if year not in range(2016,2019+k):raise ValueError('Changed OOF schedule')
        if r['expert']=='DQN_V3' and float(r['lambda'])!=INHERITED_LAMBDAS[k]:raise ValueError('Cross-lambda substitution')
        if r['expert']=='AC' and r['lambda']!='':raise ValueError('AC lambda forbidden')
        guard_dates([r[n] for n in ('outer_train_start','outer_train_end','required_expert_train_end','oof_prediction_start','oof_prediction_end','oof_execution_start','oof_execution_end')],fitting=True)
        if not r['required_expert_train_end']<r['oof_prediction_start']<r['oof_execution_start']<=r['oof_execution_end']<=r['outer_train_end']:raise ValueError('Invalid OOF boundary')
        key=(k,year,seed,r['expert'])
        if key in logical:raise ValueError('Duplicate logical requirement')
        logical.add(key)
        pk=r['physical_fit_key']
        if not re.fullmatch('[a-f0-9]{64}',pk):raise ValueError('Invalid physical key')
        signature=tuple(r[n] for n in ('expert','seed','lambda','outer_train_start','required_expert_train_end','checkpoint_path','checkpoint_hash','coverage_status','source_config_hash','source_scaler_hash','source_completion_hash'))
        if pk in physical and physical[pk]!=signature:raise ValueError('Incompatible physical aliases')
        physical[pk]=signature
    if len(physical)!=200:raise ValueError('Expected200 unique fits')
    if len({r['physical_fit_key'] for r in rows if r['expert']=='DQN_V3'})!=130:raise ValueError('Expected130 DQN fits')
    return rows


def semantic_scaler(s):return {k:v for k,v in s.items() if k not in ('run_id','fold')}


def verify_reuse(r,m,expected_scaler):
    p=Path(r['checkpoint_path']).parent;meta=RunRegistry.verify(p);c=meta['config']
    if meta['status']!='COMPLETE':raise ValueError('Source not COMPLETE')
    for name,col in [('checkpoint.pt','checkpoint_hash'),('scaler.json','source_scaler_hash'),('completion.json','source_completion_hash')]:
        if sha256(p/name)!=r[col]:raise ValueError('Source hash mismatch: '+name)
    if meta['config_hash']!=r['source_config_hash'] or meta['seed']!=int(r['seed']):raise ValueError('Source identity mismatch')
    if meta['dataset_manifest_hash']!=m['dataset_manifest_hash'] or c['dataset_hash']!=PANEL_HASH:raise ValueError('Source data mismatch')
    if c['expert']!=m['expert_config'] or c['environment']!=ENV or c['features']!=m['features']:raise ValueError('Source method mismatch')
    if meta['fold']['train_start']!=r['outer_train_start'] or meta['fold']['train_end']!=r['required_expert_train_end']:raise ValueError('Source prefix mismatch')
    if semantic_scaler(read(p/'scaler.json'))!=semantic_scaler(expected_scaler):raise ValueError('Source scaler mismatch')
    if r['expert']=='DQN_V3':
        if meta['model']!='V3_PRIMARY':raise ValueError('Not primary V3')
        hc=HoldConfig(int(c['fold_id']))
        if any(c.get(k)!=v for k,v in hc.identity().items()) or hc.lambda_change!=float(r['lambda']):raise ValueError('DQN identity/lambda mismatch')
        if c['stage']!='FIXED_FINAL_EPOCH_PREFIX_FIT':raise ValueError('Wrong fit stage')
    elif meta['model']!='AC' or c['stage']!='PREFIX_FIT' or c['selection']!='FIXED_FINAL_EPOCH_NO_VALIDATION':raise ValueError('AC identity mismatch')
    return dict(path=str(p),checkpoint_hash=sha256(p/'checkpoint.pt'),completion_hash=sha256(p/'completion.json'),config_hash=meta['config_hash'],scaler_hash=sha256(p/'scaler.json'),git_sha=meta['git_sha'])


def check_final(records):
    for rec in records:
        if sha256(Path(rec['path'])/'checkpoint.pt')!=rec['checkpoint_hash']:raise ValueError('Final expert mutated')


def audit():
    if sha256(prior.MANIFEST)!=PRIOR_HASH:raise ValueError('Gen3 manifest changed')
    old=read(prior.MANIFEST)
    for p,h in old['frozen_files'].items():
        if sha256(p)!=h:raise ValueError('Frozen method changed: '+p)
    if old['FINAL_LOCKBOX_2025']!='CLOSED' or old['strategy_metric_access_count']!=0:raise ValueError('Lockbox violation')
    rows=matrix_rows();panel,folds,active=inputs()
    if folds!=old['folds'] or active['manifest_sha256']!=old['dataset_manifest_hash']:raise ValueError('Chronology/data mismatch')
    scalers={};specs={};errors=[]
    for r in rows:
        k=int(r['outer_fold']);f=folds[k];end=r['required_expert_train_end'];seed=int(r['seed']);pk=r['physical_fit_key']
        if (r['outer_train_start'],r['outer_train_end'])!=(f['train_start'],f['train_end']):raise ValueError('Outer split changed')
        year=int(r['oof_execution_start'][:4]);dates=panel.index[panel.index.year==year]
        boundaries=[str(d.date()) for d in (dates[0],dates[-2],dates[1],dates[-1])]
        if boundaries!=[r[n] for n in ('oof_prediction_start','oof_prediction_end','oof_execution_start','oof_execution_end')]:raise ValueError('OOF calendar changed')
        prefix=panel.loc[:f'{year-1}-12-31']
        if end!=str(prefix.index[-1].date()):raise ValueError('Wrong prefix endpoint')
        if end not in scalers:
            scalers[end]=FoldScaler().fit(prefix[old['features']],prefix.index[0],prefix.index[-1],fold=year-1,run_id='auxiliary_identity_audit').snapshot()
        expected=scalers[end]
        lam='' if r['expert']=='AC' else float(r['lambda'])
        calculated=digest(dict(method=r['expert'],lambda_change=lam,prefix_start=r['outer_train_start'],prefix_end=end,seed=seed,data=active['manifest_sha256'],panel=PANEL_HASH,expert=old['expert_config'],environment=ENV,features=old['features'],preprocessing=semantic_scaler(expected),frozen_method_manifest=PRIOR_HASH))
        if calculated!=pk:raise ValueError('Semantic matrix key mismatch')
        if pk not in specs:
            source=None
            if r['coverage_status']=='REUSABLE':
                try:source=verify_reuse(r,old,expected)
                except (ValueError,OSError,KeyError) as exc:
                    if r['expert']=='AC':raise ValueError('BLOCKED_AC_OOF_IDENTITY_MISMATCH') from exc
                    errors.append(dict(physical_fit_key=pk,reason=str(exc),reclassified='MISSING'))
            elif r['coverage_status']!='MISSING_AUXILIARY_FIT':raise ValueError('Unresolved matrix cell')
            specs[pk]=dict(physical_fit_key=pk,expert=r['expert'],seed=seed,lambda_change=lam,prefix_start=r['outer_train_start'],prefix_end=end,source=source,scaler=expected,consumers=[])
        specs[pk]['consumers'].append({n:r[n] for n in ('outer_fold','outer_train_end','oof_prediction_start','oof_prediction_end','oof_execution_start','oof_execution_end')})
    finals=[]
    for rec in read(prior.ROOT/'TRAINING_COMPLETE.json')['fits']:
        if rec['mode']=='V3_PRIMARY':
            p=Path(rec['path']);meta=RunRegistry.verify(p)
            if meta['status']!='COMPLETE' or sha256(p/'completion.json')!=rec['completion_hash']:raise ValueError('Final V3 identity changed')
            finals.append(dict(expert='DQN_V3',path=str(p),checkpoint_hash=sha256(p/'checkpoint.pt')))
    for k in range(5):
        for seed in SEEDS:
            rec=old['expert_sources'][f'{k}_AC_{seed}'];meta=RunRegistry.verify(rec['path'])
            if meta['status']!='COMPLETE':raise ValueError('Final AC incomplete')
            finals.append(dict(expert='AC',path=rec['path'],checkpoint_hash=rec['checkpoint_hash']))
    if len(finals)!=100:raise ValueError('Final identity matrix incomplete')
    check_final(finals)
    counts={e:dict(required=sum(s['expert']==e for s in specs.values()),reusable=sum(s['expert']==e and s['source'] is not None for s in specs.values()),new=sum(s['expert']==e and s['source'] is None for s in specs.values())) for e in ('AC','DQN_V3')}
    if counts['AC']!={'required':70,'reusable':70,'new':0}:raise ValueError('BLOCKED_AC_OOF_IDENTITY_MISMATCH')
    return dict(specs=specs,logical_requirements=rows,counts=counts,reclassification=errors,final_experts=finals),old


def runtime_versions():
    return dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,psutil=psutil.__version__)


def frozen():
    m=read(MANIFEST)
    if sha256(MANIFEST)!=MANIFEST.with_suffix('.sha256').read_text().strip():raise ValueError('Manifest changed')
    if prior.git('rev-parse','HEAD')!=m['git_sha'] or prior.git('status','--porcelain'):raise ValueError('Exact clean execution SHA required')
    if prior.git('branch','--show-current')!='research/adaptive-meta-upgrade-v1':raise ValueError('Wrong branch')
    if Path(sys.executable).resolve()!=INTERPRETER.resolve():raise ValueError('Wrong interpreter')
    if runtime_versions()!=m['method']['runtime_versions']:raise ValueError('Frozen runtime changed')
    for p,h in m['frozen_files'].items():
        if sha256(p)!=h:raise ValueError('Frozen file changed: '+p)
    if m['FINAL_LOCKBOX_2025']!='CLOSED' or m['strategy_metric_access_count']!=0:raise ValueError('Lockbox violation')
    return m


def freeze():
    if MANIFEST.exists():return frozen()
    if prior.git('status','--porcelain') or prior.git('branch','--show-current')!='research/adaptive-meta-upgrade-v1':raise ValueError('Clean research branch required')
    if Path(sys.executable).resolve()!=INTERPRETER.resolve():raise ValueError('Wrong interpreter')
    a,old=audit()
    if runtime_versions()!=old['runtime_versions']:raise ValueError('Gen3 runtime mismatch')
    files=[str(MATRIX),'docs/research/GEN4_RESIDUAL_METAGATE_PREREGISTRATION.md','docs/research/GEN4_RESIDUAL_METAGATE_DESIGN.md','training/v1/gen4_oof.py','scripts/run_gen4_oof.py','tests/v1/test_gen4_oof.py']
    m=dict(a,git_sha=prior.git('rev-parse','HEAD'),purpose=PURPOSE,artifact_namespace=str(ROOT),gen3_manifest_hash=PRIOR_HASH,
        frozen_files=dict(old['frozen_files'],**{p:sha256(p) for p in files}),preregistration_sha256=sha256(files[1]),design_sha256=sha256(files[2]),coverage_matrix_sha256=sha256(MATRIX),
        final_experts_frozen=True,eligible_for_final_expert='NO',eligible_for_candidate_selection='NO',
        action_count=9,HOLD_ACTION_INDEX=8,strict_oof='expert_training_end < prediction_date = decision_cutoff < date <= outer_train_end',
        outer_fold_lambda_policy=dict(INHERITED_LAMBDAS),seeds=list(SEEDS),environment=ENV,expert_config=old['expert_config'],features=old['features'],dataset_manifest_hash=old['dataset_manifest_hash'],dataset_hash=PANEL_HASH,
        method={k:old[k] for k in ('dqn_architecture','dqn_optimizer','dqn_constructor_signature','reward','regularizer','policy','runtime_versions')},
        AC_method='UNCHANGED_PHASE5_EXISTING_GRU_64_ONLINE_TD_ACTOR_CRITIC_FIXED100',preprocessing='PREFIX_ONLY_STANDARD_SCALER',
        exploration=dict(epsilon_start=1.0,epsilon_end=.03,epsilon_decay=.985,uniform_actions=9),gamma=.995,episodes=100,
        interpreter=str(INTERPRETER),
        FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0,GEN4_PERFORMANCE_ACCESSED='NO',GEN4_GATE_IMPLEMENTATION='NOT_STARTED',GEN4_GATE_TRAINING='NOT_STARTED')
    write_once(MANIFEST,canonical_json(m));write_once(MANIFEST.with_suffix('.sha256'),sha256(MANIFEST)+'\n')
    return m


def fit_config(spec,m):
    return dict(expert='DQN_V3_PRIMARY',purpose=PURPOSE,physical_fit_key=spec['physical_fit_key'],prefix_train_end=spec['prefix_end'],prefix_train_start=spec['prefix_start'],seed=spec['seed'],lambda_change=spec['lambda_change'],
        method=m['method'],expert_config=m['expert_config'],features=m['features'],environment=ENV,scaler=semantic_scaler(spec['scaler']),dataset_manifest_hash=m['dataset_manifest_hash'],dataset_hash=PANEL_HASH,
        eligible_for_final_expert='NO',eligible_for_candidate_selection='NO',manifest_hash=sha256(MANIFEST))


def run_key(spec,m):return 'DQN_V3_PRIMARY_'+digest(fit_config(spec,m))


def fold_for(spec):
    c=spec['consumers'][0]
    return dict(fold_id=int(c['outer_fold']),train_start=spec['prefix_start'],train_end=spec['prefix_end'],validation_end=spec['prefix_end'],test_start=c['oof_execution_start'],test_end=c['oof_execution_end'])


def isolated(path):
    path=Path(path)
    if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Auxiliary namespace escape')
    return path


def complete(path):
    good=[]
    for p in isolated(path).glob('*/completion.json'):
        if RunRegistry.verify(p.parent)['status']=='COMPLETE':good.append(p.parent)
    if len(good)>1:raise ValueError('Duplicate COMPLETE semantic key')
    return good[0] if good else None


def begin(path,model,config,fold,seed,m):
    """Caller owns OS lock. Preserve dead attempts, never replace COMPLETE."""
    path=isolated(path);found=complete(path)
    def identity(meta):prior.same_identity(meta,model,config,fold,seed,m)
    if found:identity(RunRegistry.verify(found));return found,None
    previous=[]
    for rp in sorted(path.glob('*/run.json')):
        p=rp.parent;meta=read(rp);identity(meta)
        if digest(meta['config'])!=meta['config_hash']:raise ValueError('Corrupt prior identity')
        if not (p/'completion.json').exists():
            owner=read(p/'owner.json') if (p/'owner.json').exists() else None
            if owner is not None and prior.alive(owner):raise RuntimeError('Creator still alive')
            reason='MACHINE_SHUTDOWN' if owner and owner['boot_time']!=psutil.boot_time() else 'PROCESS_CRASH'
            old=object.__new__(RunRegistry);old.path=p;old.run_id=meta['run_id'];old.metadata=meta
            if not (p/'failure.json').exists():old.write_json('failure.json',dict(reason=reason,FAILURE_TYPE=reason,PURPOSE=PURPOSE,RERUN_AUTHORIZED='YES',preserved_files={q.name:sha256(q) for q in p.iterdir() if q.is_file()}))
            old.complete('FAILED')
        receipt=RunRegistry.verify(p);failure=read(p/'failure.json')
        if receipt['status']!='FAILED' or failure.get('reason') not in TECHNICAL or failure.get('RERUN_AUTHORIZED')!='YES':raise ValueError('Unauthorized retry')
        previous.append(dict(path=str(p),completion_hash=sha256(p/'completion.json'),reason=failure['reason']))
    run=RunRegistry(path,model=model,config=config,fold=fold,seed=seed,dataset_manifest_hash=m['dataset_manifest_hash'])
    run.write_json('owner.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),boot_time=psutil.boot_time()))
    if previous:run.write_json('replacement.json',dict(previous=previous,RETRAINS_DUE_TO_PERFORMANCE=0))
    return None,run


def fail(run,exc):
    if not (run.path/'completion.json').exists():
        reason='FILESYSTEM_FAILURE' if isinstance(exc,OSError) else 'ENVIRONMENT_FAILURE'
        run.write_json('failure.json',dict(reason=reason,FAILURE_TYPE=reason,PURPOSE=PURPOSE,RERUN_AUTHORIZED='YES',error_type=type(exc).__name__,error=str(exc)))
        run.complete('FAILED')


def prefix_frame(panel,spec,names):
    guard_dates([spec['prefix_start'],spec['prefix_end']],fitting=True)
    prefix=panel.loc[spec['prefix_start']:spec['prefix_end']].copy()
    if prefix.empty or str(prefix.index[-1].date())!=spec['prefix_end']:raise ValueError('Prefix boundary missing')
    expected=FoldScaler().fit(prefix[names],prefix.index[0],prefix.index[-1],fold=0,run_id='verify').snapshot()
    if semantic_scaler(expected)!=semantic_scaler(spec['scaler']):raise ValueError('Prefix scaler uses wrong rows')
    return scaled_frame(prefix,spec['scaler'])


def train(pk):
    torch.set_num_threads(1);m=frozen();s=m['specs'][pk]
    if s['expert']!='DQN_V3' or s['source'] is not None:raise ValueError('Training a reusable/AC fit prohibited')
    cfg=fit_config(s,m);fold=fold_for(s);key=run_key(s,m)
    with file_lock(ROOT/'locks'/key):
        found,run=begin(ROOT/'dqn_v3'/key,'DQN_V3_PRIMARY',cfg,fold,s['seed'],m)
        if found:return str(found)
        try:
            panel,_,_=inputs();frame=prefix_frame(panel,s,m['features'])
            run.write_json('scaler.json',s['scaler']);run.write_json('consumers.json',s['consumers'])
            k=int(s['consumers'][0]['outer_fold']);hc=HoldConfig(k)
            if hc.lambda_change!=s['lambda_change']:raise ValueError('Cross-lambda fit')
            env=hold_environment(frame,frame.index[30],frame.index[-1],s['seed'],k,run.run_id)
            f=SimpleNamespace(fold_id=k,train_start=frame.index[0],train_end=frame.index[-1]);start=time.monotonic()
            print(f"START prefix={s['prefix_end']} lambda={s['lambda_change']} seed={s['seed']} checkpoint={run.path}",flush=True)
            def progress(epoch,steps):
                if epoch==1 or epoch%10==0:print(f"prefix={s['prefix_end']} lambda={s['lambda_change']} seed={s['seed']} epoch={epoch}/100 elapsed={time.monotonic()-start:.1f}s",flush=True)
            agent,history=fit_hold(env,f,ExpertConfig(**m['expert_config']),hc,progress=progress)
            provenance=dict(agent.v1_provenance,purpose=PURPOSE,candidate_eligible=False,eligible_for_final_expert='NO',eligible_for_candidate_selection='NO',expert_train_start=s['prefix_start'],expert_train_end=s['prefix_end'],git_sha=m['git_sha'],dataset_hash=PANEL_HASH,config_hash=run.metadata['config_hash'],scaler_hash=sha256(run.path/'scaler.json'))
            run.save_checkpoint('checkpoint.pt',dict(state_dict=agent.policy_net.state_dict(),target_state_dict=agent.target_net.state_dict(),optimizer=agent.optimizer.state_dict(),provenance=provenance))
            run.write_json('training.json',dict(provenance=provenance,history=history));run.complete()
            print(f"COMPLETE prefix={s['prefix_end']} lambda={s['lambda_change']} seed={s['seed']}",flush=True)
            return str(run.path)
        except Exception as exc:fail(run,exc);raise


def source_for(s,m):
    if s['source']:
        rec=s['source'];p=Path(rec['path']);meta=RunRegistry.verify(p)
        if meta['status']!='COMPLETE' or sha256(p/'checkpoint.pt')!=rec['checkpoint_hash'] or sha256(p/'completion.json')!=rec['completion_hash']:raise ValueError('Reused source changed')
        return p
    p=complete(ROOT/'dqn_v3'/run_key(s,m))
    if p is None:raise ValueError('Required auxiliary fit missing')
    prior.same_identity(RunRegistry.verify(p),'DQN_V3_PRIMARY',fit_config(s,m),fold_for(s),s['seed'],m)
    return p


def validate_predictions(log,s,m):
    required={'date','decision_cutoff','prediction_date','expert_train_end','executed_weights','checkpoint_hash','physical_fit_key','seed','lambda','dataset_hash'}
    if not required<=set(log):raise ValueError('Prediction provenance missing')
    if log.empty:raise ValueError('Empty prediction block')
    dates=pd.to_datetime(log.date);cuts=pd.to_datetime(log.prediction_date);train=pd.to_datetime(log.expert_train_end)
    guard_dates(dates,fitting=True);guard_dates(cuts,fitting=True)
    if dates.duplicated().any() or not dates.is_monotonic_increasing or not ((train<cuts)&(cuts<dates)).all():raise ValueError('In-sample or invalid OOF prediction')
    if not (pd.to_datetime(log.decision_cutoff)==cuts).all():raise ValueError('Prediction cutoff mismatch')
    if not (log.expert_train_end.astype(str).str[:10]==s['prefix_end']).all() or not (log.physical_fit_key==s['physical_fit_key']).all():raise ValueError('Wrong source prefix/key')
    if not (log.seed==s['seed']).all() or not (log.dataset_hash==PANEL_HASH).all():raise ValueError('Prediction source mismatch')
    if s['expert']=='DQN_V3' and not (log['lambda']==s['lambda_change']).all():raise ValueError('Wrong prediction lambda')
    for c in s['consumers']:
        if not (str(cuts.iloc[0].date())==c['oof_prediction_start'] and str(cuts.iloc[-1].date())==c['oof_prediction_end'] and str(dates.iloc[0].date())==c['oof_execution_start'] and str(dates.iloc[-1].date())==c['oof_execution_end'] and (dates<=pd.Timestamp(c['outer_train_end'])).all()):raise ValueError('Prediction schedule mismatch')
    return int((cuts-train).dt.days.min())


def predict(pk):
    torch.set_num_threads(1);m=frozen();s=m['specs'][pk];source=source_for(s,m);c=s['consumers'][0]
    cfg=dict(purpose=PURPOSE,physical_fit_key=pk,source_path=str(source),checkpoint_hash=sha256(source/'checkpoint.pt'),scaler_hash=sha256(source/'scaler.json'),source_completion_hash=sha256(source/'completion.json'),consumers=s['consumers'],manifest_hash=sha256(MANIFEST),dataset_hash=PANEL_HASH)
    with file_lock(ROOT/'locks'/('predict_'+pk)):
        found,run=begin(ROOT/'predictions'/pk,'OOF_PREDICTION',cfg,fold_for(s),s['seed'],m)
        if found:return str(found)
        try:
            panel,_,_=inputs();year=int(c['oof_execution_start'][:4]);part=panel.loc[panel.index.year==year]
            frame=scaled_frame(panel.loc[:part.index[-1]],read(source/'scaler.json'))
            factory=hold_environment if s['expert']=='DQN_V3' else environment
            env=factory(frame,part.index[0],part.index[-1],s['seed'],int(c['outer_fold']),run.run_id)
            agent=HoldDQNAgent(env.observation_space.shape) if s['expert']=='DQN_V3' else ACAgent(state_dim=env.observation_space.shape,action_dim=env.action_space.n,encoder_type='gru',critic_target_mode='td')
            ck=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=False)
            (agent.policy_net if s['expert']=='DQN_V3' else agent.model).load_state_dict(ck['state_dict'])
            log=evaluate_agent(env,agent,'DQN' if s['expert']=='DQN_V3' else 'AC').iloc[1:].reset_index(drop=True).copy()
            log['prediction_date']=log.decision_cutoff
            for name,value in dict(expert=s['expert'],physical_fit_key=pk,expert_train_end=s['prefix_end'],expert_train_start=s['prefix_start'],checkpoint_hash=cfg['checkpoint_hash'],scaler_hash=cfg['scaler_hash'],fit_config_hash=RunRegistry.verify(source)['config_hash'],dataset_hash=PANEL_HASH,dataset_manifest_hash=m['dataset_manifest_hash'],git_sha=m['git_sha'],seed=s['seed'],**{'lambda':s['lambda_change']}).items():log[name]=value
            gap=validate_predictions(log,s,m)
            if len(log)!=len(part)-1:raise ValueError('Incomplete prediction calendar')
            run.write_csv('predictions.csv',log);run.write_json('provenance.json',dict(cfg,min_train_end_to_prediction_gap=gap,rows=len(log),IN_SAMPLE_OOF_ROWS=0))
            run.complete();return str(run.path)
        except Exception as exc:fail(run,exc);raise


def finish(m):
    records=[];physical_rows=0;logical_rows=0;gaps=[]
    for pk,s in m['specs'].items():
        source=source_for(s,m);p=complete(ROOT/'predictions'/pk)
        if p is None:raise ValueError('Missing OOF prediction')
        meta=RunRegistry.verify(p);cfg=meta['config']
        if cfg['manifest_hash']!=sha256(MANIFEST) or cfg['checkpoint_hash']!=sha256(source/'checkpoint.pt'):raise ValueError('Prediction identity changed')
        log=pd.read_csv(p/'predictions.csv',float_precision='round_trip');gaps.append(validate_predictions(log,s,m))
        if not (log.checkpoint_hash==sha256(source/'checkpoint.pt')).all():raise ValueError('Prediction fit hash mismatch')
        physical_rows+=len(log);logical_rows+=len(log)*len(s['consumers'])
        for c in s['consumers']:records.append(dict(physical_fit_key=pk,expert=s['expert'],seed=s['seed'],**c,fit_path=str(source),fit_hash=sha256(source/'checkpoint.pt'),prediction_path=str(p),prediction_hash=sha256(p/'predictions.csv'),status='COMPLETE',rows=len(log)))
    if len(records)!=500:raise ValueError('Incomplete logical coverage')
    check_final(m['final_experts'])
    technical=len(list(ROOT.glob('dqn_v3/*/*/replacement.json')))+len(list(ROOT.glob('predictions/*/*/replacement.json')))
    summary=dict(VERDICT='GEN4_OOF_COVERAGE_COMPLETE',code_sha=m['git_sha'],manifest_sha=sha256(MANIFEST),counts=m['counts'],UNIQUE_FITS_COMPLETE=200,LOGICAL_REQUIREMENTS_COMPLETE=500,OOF_PREDICTION_ROWS=physical_rows,LOGICAL_PREDICTION_ROWS=logical_rows,STRICT_OOF_ASSERTION='PASS',MIN_TRAIN_END_TO_PREDICTION_GAP=min(gaps),IN_SAMPLE_OOF_ROWS=0,DUPLICATE_COMPLETE_KEYS=0,TECHNICAL_RERUNS=technical,RETRAINS_DUE_TO_PERFORMANCE=0,FINAL_DQN_V3_EXPERT_HASHES_UNCHANGED='YES',FINAL_AC_HASHES_UNCHANGED='YES',GEN4_PERFORMANCE_ACCESSED='NO',GEN4_GATE_IMPLEMENTATION='NOT_STARTED',GEN4_GATE_TRAINING='NOT_STARTED',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0,PUSH_STATUS='NOT_PUSHED')
    write_once(ROOT/'receipts/OOF_COVERAGE_COMPLETE.json',canonical_json(dict(summary,requirements=records)))
    return summary
