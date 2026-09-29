"""Fresh common-panel fits with a validation lock before exploratory evaluation."""
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from agents.dqn_agent import DQNAgent
from agents.ac_agent import ACAgent
from agents.sac_agent import DiscreteSACAgent
from training.v1.data import FoldScaler
from training.v1.environment import CausalPortfolioEnv
from training.v1.accounting import ledger_frame, ledger_metrics
from training.v1.seeds import seed_everything
from training.v1.registry import RunRegistry, canonical_json
from training.v1.local_data import sha256, write_once
from training.v1.ensemble import evaluate_ensemble
from training.v1.statistics import paired_bootstrap, METRICS
from training.v1.folds import Fold
from scripts.run_meta_ensemble import _adaptive_options_weight
from .data import core_panel

SEEDS=[11,22,33,44,55]
MODELS=['DQN','AC_TD','SAC']
ENV=dict(window_size=30,max_total_allocation=.70,max_weight_delta=.08,transaction_cost=.001,cache_arrays=True)
CONFIG=dict(name='CORE48_REPAIR_20260929',label='PROSPECTIVE_REPAIR_EXPLORATORY_NOT_HISTORICAL_TABLE2',
    seeds=SEEDS,models=MODELS,episodes=20,environment=ENV,
    selection='CANONICAL_VALIDATION_SHARPE_EVERY_EPISODE_EARLIEST_TIE',
    early_stopping=False,teacher_epochs=0,ppo_epochs=4,ppo_minibatch=128,
    ppo_software_only=dict(clip_ratio=.2,gae_lambda=.95,entropy=.001,value_coef=.5,teacher_epochs=0),
    architecture='GRU_1x64_LayerNorm_shared64_heads64_categorical8',
    optimizer='AdamW',learning_rate=.0003,weight_decay=.0001,gamma=.995,
    dqn=dict(batch_size=64,replay_size=20000,train_every=4,tau=.01,epsilon=[1.,.03,.985]),
    ac=dict(algorithm='ONLINE_TD',update_every=4,entropy=.002,imitation=0.),
    sac=dict(batch_size=128,replay_size=50000,alpha=.05,tau=.01,train_every=1),
    outer_options=dict(enabled=False,cap=.15,max_weight_delta=.05,temperature=1.,window=20),
    bootstrap=dict(block_length=20,samples=2000,seed=11),initial_balance=10000.)


def dump(path,value):write_once(Path(path),canonical_json(value))


def clean_sha():
    if subprocess.check_output(['git','status','--porcelain'],text=True).strip():
        raise ValueError('Commit implementation before research execution')
    return subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()


def preserve():
    inventory=pd.read_csv('docs/research/manuscript_audit_20260929/FROZEN_HASH_VERIFICATION.csv')
    verified=inventory.loc[inventory.status=='MATCH']
    if len(verified)!=373:raise ValueError('Wrong historical evidence inventory')
    for row in verified.itertuples():
        if sha256(row.path)!=row.frozen_sha256:raise ValueError('Historical file changed: '+row.path)
    return dict(matched=373,original_sha='40da5866d145765e2d21c0c2dbfde036a1bc9fff')


def prepare(root,software_receipt):
    root=Path(root)
    if root.exists():raise FileExistsError('Fresh experiment namespace required')
    git_sha=clean_sha();original=preserve()
    check=json.loads(Path(software_receipt).read_text())
    if check.get('exit_code')!=0 or check.get('git_sha')!=git_sha:
        raise ValueError('Passing software gate at exact execution SHA required')
    panel,sources=core_panel()
    root.mkdir(parents=True)
    panel.to_parquet(root/'panel.parquet',index=True)
    pd.DataFrame(sources).to_csv(root/'SOURCE_MANIFEST.csv',index=False)
    train=panel.loc[:'2019-12-31'];val=panel.loc['2020-01-02':'2021-07-27'];test=panel.loc['2021-07-28':'2022-12-29']
    if len(test)!=360 or train.empty or val.empty:raise ValueError('Unexpected source calendar/splits')
    split=dict(fold_id=0,train_start=str(train.index[0]),train_end=str(train.index[-1]),
        validation_start=str(val.index[0]),validation_end=str(val.index[-1]),
        test_start=str(test.index[0]),test_end=str(test.index[-1]),train_n=len(train),validation_n=len(val),test_n=len(test))
    dump(root/'SPLIT.json',split)
    scaler=FoldScaler().fit(train[panel.attrs['feature_cols']],train.index[0],train.index[-1],fold=0,run_id=CONFIG['name'])
    scaler.save(root/'SCALER.json')
    dummy=environment(panel,split['validation_start'],split['validation_end'],11,'schema')
    config={**CONFIG,'features':panel.attrs['feature_cols'],'state_shape':list(dummy.observation_space.shape),
            'templates':[v.tolist() for v in dummy.portfolios], 'asset_order':['SPY','SH','TLT']}
    dump(root/'CONFIG.json',config)
    clocks=pd.DataFrame({'observation_session':panel.index.astype(str)})
    local=panel.index.tz_localize('America/New_York')
    clocks['available_at_assumed']=(local+pd.Timedelta(hours=23)).tz_convert('UTC').astype(str)
    clocks['decision_time']=(local+pd.Timedelta(hours=23,minutes=30)).tz_convert('UTC').astype(str)
    clocks['execution_session']=pd.Series(panel.index.astype(str)).shift(-1)
    clocks['execution_time']='NEXT_SESSION_CLOSE_EVENT_WALL_CLOCK_UNKNOWN'
    clocks.to_csv(root/'TIMELINE.csv',index=False)
    manifest=dict(git_sha=git_sha,config_hash=sha256(root/'CONFIG.json'),panel_hash=sha256(root/'panel.parquet'),
        source_manifest_hash=sha256(root/'SOURCE_MANIFEST.csv'),split_hash=sha256(root/'SPLIT.json'),
        scaler_hash=sha256(root/'SCALER.json'),software_receipt=str(software_receipt),
        software_receipt_hash=sha256(software_receipt),created_at=datetime.now(timezone.utc).isoformat(),
        original_preservation=original,scope=config['label'],lockbox_2025='CLOSED')
    dump(root/'MANIFEST.json',manifest)
    return manifest


def load(root):
    root=Path(root);m=json.loads((root/'MANIFEST.json').read_text())
    for filename,key in [('CONFIG.json','config_hash'),('panel.parquet','panel_hash'),('SPLIT.json','split_hash'),('SCALER.json','scaler_hash'),('SOURCE_MANIFEST.csv','source_manifest_hash')]:
        if sha256(root/filename)!=m[key]:raise ValueError('Frozen experiment input changed: '+filename)
    config=json.loads((root/'CONFIG.json').read_text());split=json.loads((root/'SPLIT.json').read_text())
    panel=pd.read_parquet(root/'panel.parquet')
    if panel.index.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Lockbox forbidden')
    scaler=json.loads((root/'SCALER.json').read_text())
    validate_protocol(config,split,scaler)
    names=config['features']
    panel[names]=(panel[names]-np.asarray(scaler['mean']))/np.asarray(scaler['scale'])
    panel.attrs=dict(feature_cols=names,asset_cols=['Close_SPY','Close_SH','Close_TLT'])
    return panel,config,split,m


def validate_protocol(config,split,scaler):
    Fold(fold_id=0,**{k:pd.Timestamp(split[k]) for k in ['train_start','train_end','validation_start','validation_end','test_start','test_end']},
         train_n=split['train_n'],val_n=split['validation_n'],test_n=split['test_n'])
    if pd.Timestamp(split['test_end'])>=pd.Timestamp('2025-01-01'):raise ValueError('Lockbox forbidden')
    if pd.Timestamp(scaler['fit_start'])!=pd.Timestamp(split['train_start']) or pd.Timestamp(scaler['fit_end'])!=pd.Timestamp(split['train_end']):
        raise ValueError('Scaler training boundary mismatch')
    if scaler['feature_names']!=config['features'] or scaler['fit_row_count']!=split['train_n']:
        raise ValueError('Scaler schema/row mismatch')
    if config['environment']!=ENV or config['seeds']!=SEEDS or config['models']!=MODELS or config['episodes']!=20:
        raise ValueError('Configuration differs from locked prospective protocol')


def environment(panel,start,end,seed,run_id):
    start=pd.Timestamp(start);end=pd.Timestamp(end)
    pos=panel.index.get_loc(start)
    f=panel.iloc[max(0,pos-30):panel.index.get_loc(end)+1].copy();f.attrs=dict(panel.attrs)
    return CausalPortfolioEnv(f,score_start=start,score_end=end,seed=seed,fold=0,run_id=run_id,**ENV)


def make_agent(env,model):
    kwargs=dict(state_dim=env.observation_space.shape,action_dim=env.action_space.n,encoder_type='gru')
    if model=='DQN':return DQNAgent(**kwargs)
    if model in ['AC_TD','AC_PPO']:return ACAgent(**kwargs,imitation_coef=0.)
    if model=='SAC':return DiscreteSACAgent(**kwargs)
    raise ValueError('Unknown algorithm')


def snapshot(agent):
    return {name:copy.deepcopy(value.state_dict()) for name,value in vars(agent).items()
            if isinstance(value,(torch.nn.Module,torch.optim.Optimizer))}


def restore(agent,state):
    for name,value in state.items():getattr(agent,name).load_state_dict(value)


def evaluate(env,agent,model):
    old=getattr(agent,'epsilon',None)
    if old is not None:agent.epsilon=0.
    modules=[v for v in vars(agent).values() if isinstance(v,torch.nn.Module)]
    modes=[v.training for v in modules]
    for v in modules:v.eval()
    state=env.reset()
    try:
        while not env.done:
            with torch.no_grad():
                action=agent.act(state) if model=='DQN' else agent.act(state,deterministic=True)
                if model.startswith('AC'):action=action[0]
            state,_,_,_=env.step(action)
            env.rows[-1]['action_index']=int(action)
        return ledger_frame(env.rows)
    finally:
        if old is not None:agent.epsilon=old
        for v,mode in zip(modules,modes):v.train(mode)


def train_epoch(env,agent,model):
    state=env.reset();step=0;losses=[];trajectory=[[],[],[],[],[]]
    while not env.done:
        if model=='DQN':action=agent.act(state)
        elif model=='SAC':action=agent.act(state,deterministic=False)
        else:action,log_prob,dist=agent.act(state)
        nxt,reward,done,_=env.step(action)
        if model in ['DQN','SAC']:
            agent.store_transition(state,action,reward,nxt,done)
            losses.append(agent.train_step())
        elif model=='AC_TD':
            if step%4==0 or done:losses.append(agent.train_step(state,log_prob,dist,reward,nxt,done))
        else:
            for target,value in zip(trajectory,[state,action,reward,done,float(log_prob.detach())]):target.append(value)
        state=nxt;step+=1
    if model=='DQN':agent.decay_epsilon()
    if model=='AC_PPO':losses.append(agent.train_trajectory(*trajectory,ppo_epochs=4,minibatch_size=128))
    if not np.isfinite(losses).all():raise ValueError('Nonfinite training')
    return dict(steps=step,mean_loss=float(np.mean(losses)))


def train(root,model,seed):
    root=Path(root);panel,config,split,manifest=load(root)
    if model not in config['models'] or seed not in config['seeds']:raise ValueError('Unregistered fit')
    if clean_sha()!=manifest['git_sha']:raise ValueError('Execution source changed')
    key=root/'fits'/f'{model}_seed{seed}'
    if key.exists():raise FileExistsError('Attempt already exists; no automatic overwrite/retrain')
    run=RunRegistry(key,model=model,config=config,dataset_manifest_hash=sha256(root/'MANIFEST.json'),fold=split,seed=seed)
    start=time.monotonic()
    try:
        torch.set_num_threads(1);seed_everything(seed)
        tr=panel.loc[:split['train_end']]
        env=environment(tr,tr.index[30],tr.index[-1],seed,run.run_id)
        val=environment(panel,split['validation_start'],split['validation_end'],seed,run.run_id)
        agent=make_agent(env,model);best=None;best_score=-np.inf;history=[]
        run.write_json('split.json',split);run.write_json('scaler.json',json.loads((root/'SCALER.json').read_text()))
        for episode in range(config['episodes']):
            record=train_epoch(env,agent,model)
            validation=ledger_metrics(evaluate(val,agent,model));score=validation['sharpe']
            if not np.isfinite(score):raise ValueError('Nonfinite selection score')
            if score>best_score:
                best_score=score;best=snapshot(agent);best_episode=episode+1
            history.append(dict(episode=episode+1,validation=validation,**record))
            print(f'{model} seed{seed} epoch{episode+1}/{config["episodes"]} elapsed={time.monotonic()-start:.1f}s',flush=True)
        run.save_checkpoint('checkpoint.pt',dict(state=best,model=model,seed=seed,best_episode=best_episode,
            config_hash=manifest['config_hash'],scaler_hash=manifest['scaler_hash'],panel_hash=manifest['panel_hash']))
        run.write_json('training.json',dict(history=history,best_episode=best_episode,
            elapsed_seconds=time.monotonic()-start,optimizer_state='MATCHES_SELECTED_CHECKPOINT',
            replay_resume='NOT_SUPPORTED; checkpoint is for evaluation',device='CPU',torch_threads=1))
        run.complete()
        return str(run.path)
    except Exception as exc:
        run.write_json('failure.json',dict(error=repr(exc),elapsed_seconds=time.monotonic()-start));run.complete('FAILED')
        raise


def fit_path(root,model,seed):
    paths=list((Path(root)/'fits'/f'{model}_seed{seed}').glob('*/completion.json'))
    if len(paths)!=1:raise ValueError('Missing/ambiguous fit')
    p=paths[0].parent;meta=RunRegistry.verify(p)
    if meta['status']!='COMPLETE' or meta['seed']!=seed or meta['model']!=model:raise ValueError('Wrong fit')
    return p


def lock(root):
    root=Path(root);_,cfg,_,manifest=load(root)
    if clean_sha()!=manifest['git_sha']:raise ValueError('Execution source changed')
    refs=[]
    for seed in cfg['seeds']:
        for model in cfg['models']:
            p=fit_path(root,model,seed)
            refs.append(dict(model=model,seed=seed,path=str(p),checkpoint_hash=sha256(p/'checkpoint.pt'),
                             completion_hash=sha256(p/'completion.json')))
    receipt=dict(git_sha=manifest['git_sha'],manifest_hash=sha256(root/'MANIFEST.json'),fits=refs,
        locked_at=datetime.now(timezone.utc).isoformat(),test_status='NOT_EVALUATED_BY_THIS_EXPERIMENT',
        historical_window_status='ALREADY_INSPECTED_EXPLORATORY',fixed_ac_weight=.5,options_enabled=False)
    dump(root/'EVALUATION_LOCK.json',receipt)
    return receipt


def verify_lock(root):
    root=Path(root);receipt=json.loads((root/'EVALUATION_LOCK.json').read_text())
    if receipt['manifest_hash']!=sha256(root/'MANIFEST.json'):raise ValueError('Lock/input mismatch')
    _,cfg,_,_=load(root)
    expected={(s,m) for s in cfg['seeds'] for m in cfg['models']}
    if {(r['seed'],r['model']) for r in receipt['fits']}!=expected or len(receipt['fits'])!=len(expected):raise ValueError('Incomplete lock')
    for ref in receipt['fits']:
        p=Path(ref['path']);RunRegistry.verify(p)
        if sha256(p/'checkpoint.pt')!=ref['checkpoint_hash'] or sha256(p/'completion.json')!=ref['completion_hash']:
            raise ValueError('Selected checkpoint changed')
    return receipt


def options_beta(returns,turnovers,index):
    """Explicit repaired outer cap; does not enable an unverified options branch."""
    return _adaptive_options_weight(returns,turnovers,index,20,1.,0.,.15)


def evaluate_options_overlay(env,baseline,options,*,availability_receipt):
    """Future provenance-gated adapter; never fabricate a replacement options stream."""
    if not availability_receipt or availability_receipt.get('status')!='VERIFIED_RELEASE_TIMESTAMPS':
        raise ValueError('OPTIONS_AVAILABILITY_UNKNOWN')
    source=Path(availability_receipt.get('path',''))
    if not source.is_file() or sha256(source)!=availability_receipt.get('sha256'):
        raise ValueError('Release evidence absent or changed')
    releases=pd.read_csv(source)
    if not {'date','max_feature_available_at'}<=set(releases) or len(releases)!=len(options):
        raise ValueError('Release evidence schema/coverage')
    if not pd.to_datetime(releases.date).equals(pd.to_datetime(options.date)):
        raise ValueError('Release evidence calendar mismatch')
    from .data import utc
    availability=utc(releases.max_feature_available_at)
    decision=pd.DatetimeIndex(pd.to_datetime(options.decision_cutoff)).tz_localize('America/New_York')+pd.Timedelta(hours=23,minutes=30)
    if (availability>decision.tz_convert('UTC')).any():raise ValueError('Options released after decision')
    if env.max_weight_delta!=.05:raise ValueError('Explicit outer per-asset delta .05 required')
    for log in [baseline,options]:
        ledger_metrics(log)
        if not (log.seed==env.seed_value).all() or not (log.protocol_version=='v1_causal').all():
            raise ValueError('Mixed seed/protocol')
    expected=env.dates[env.start_cutoff+1:env.end_index+1]
    if not pd.DatetimeIndex(options.date).equals(expected):raise ValueError('Environment/calendar mismatch')
    if not baseline.date.equals(options.date) or not baseline.decision_cutoff.equals(options.decision_cutoff):
        raise ValueError('Mismatched expert calendar')
    r=pd.DataFrame({'Baseline':baseline.net_return,'Options':options.net_return})
    t=pd.DataFrame({'Baseline':baseline.turnover,'Options':options.turnover})
    env.reset()
    for i in range(len(baseline)):
        beta=options_beta(r,t,i)
        target=(1-beta)*np.asarray(baseline.iloc[i].executed_weights)+beta*np.asarray(options.iloc[i].executed_weights)
        env.step(target);env.rows[-1]['outer_beta']=beta
    return ledger_frame(env.rows)


def evaluate_all(root):
    root=Path(root);receipt=verify_lock(root);panel,cfg,split,m=load(root)
    if clean_sha()!=receipt['git_sha']:raise ValueError('Evaluation source changed')
    output=root/'evaluation';output.mkdir(exist_ok=False)
    dump(output/'OPEN_RECEIPT.json',dict(lock_hash=sha256(root/'EVALUATION_LOCK.json'),
        opened_at=datetime.now(timezone.utc).isoformat(),scope=cfg['label'],lockbox_2025='CLOSED'))
    records=[];streams={}
    for seed in cfg['seeds']:
        logs={}
        for model in cfg['models']:
            path=fit_path(root,model,seed)
            ckpt=torch.load(path/'checkpoint.pt',map_location='cpu',weights_only=False)
            if ckpt['seed']!=seed or ckpt['model']!=model or ckpt['config_hash']!=m['config_hash']:
                raise ValueError('Checkpoint identity mismatch')
            env=environment(panel,split['test_start'],split['test_end'],seed,str(path))
            agent=make_agent(env,model);restore(agent,ckpt['state']);log=evaluate(env,agent,model)
            log.attrs['expert_provenance']=dict(expert_fit_end=split['train_end'],selection_end=split['validation_end'],
                transaction_cost=.001,max_total_allocation=.7,max_weight_delta=.08)
            logs[model]=log
        for name,adaptive in [('Fixed50_50',False),('HistoricalAdaptiveCore',True)]:
            env=environment(panel,split['test_start'],split['test_end'],seed,name+f'_seed{seed}')
            logs[name]=evaluate_ensemble(env,logs['AC_TD'],logs['DQN'],adaptive=adaptive)
        for name,log in logs.items():
            log['experiment']=cfg['name'];log['evidence_label']=cfg['label']
            log['decision_time']=pd.to_datetime(log.decision_cutoff).dt.tz_localize('America/New_York')+pd.Timedelta(hours=23,minutes=30)
            log['execution_time']='SESSION_CLOSE_EVENT_WALL_CLOCK_UNKNOWN'
            log.to_csv(output/f'{name}_seed{seed}_trades.csv',index=False)
            records.append(dict(model=name,seed=seed,fold=0,**ledger_metrics(log)))
            streams[(seed,name)]=log
    results=pd.DataFrame(records);results.to_csv(output/'PER_SEED_RESULTS.csv',index=False)
    rows=[]
    for model,g in results.groupby('model'):
        for metric in METRICS:
            mean=g[metric].mean();std=g[metric].std(ddof=1)
            rows.append(dict(model=model,metric=metric,mean=mean,sample_std=std,mean_plus_minus_std=f'{mean:.8g} ± {std:.8g}',
                             seeds=len(g),common_sessions=360,evidence_label=cfg['label']))
    pd.DataFrame(rows).to_csv(output/'SUMMARY_MEAN_STD.csv',index=False)
    paired=[]
    for seed in cfg['seeds']:
        a=results[(results.seed==seed)&(results.model=='HistoricalAdaptiveCore')].iloc[0]
        b=results[(results.seed==seed)&(results.model=='Fixed50_50')].iloc[0]
        paired.append(dict(seed=seed,**{k:a[k]-b[k] for k in METRICS}))
    pd.DataFrame(paired).to_csv(output/'PAIRED_SEED_DIFFERENCES.csv',index=False)
    provenance=dict(dataset_manifest_hash=sha256(root/'MANIFEST.json'),protocol_version='v1_causal',
                    cost_mode='proportional_target_L1',test_start=split['test_start'],test_end=split['test_end'])
    left={(0,s):(streams[(s,'HistoricalAdaptiveCore')],provenance) for s in cfg['seeds']}
    right={(0,s):(streams[(s,'Fixed50_50')],provenance) for s in cfg['seeds']}
    ci=paired_bootstrap(left,right,**cfg['bootstrap']);ci['block_length']=20
    ci['limitation']='shared market path; conditional policy uncertainty; exploratory post-development'
    ci.to_csv(output/'PAIRED_DAY_BOOTSTRAP.csv',index=False)
    dump(output/'COMPLETION.json',dict(verdict='COMPLETE_EXPLORATORY',runs=len(records),training_fits=15,
        finished_at=datetime.now(timezone.utc).isoformat(),files={p.name:sha256(p) for p in output.iterdir() if p.is_file()},
        historical_preservation=preserve()))
    return results
