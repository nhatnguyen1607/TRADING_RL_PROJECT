"""Generation-1 development orchestration. No lockbox option or data downloads."""
import json
import hashlib
import time
from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from agents.dqn_agent import DQNAgent
from agents.ac_agent import ACAgent
from .panels import load_active_panel
from .local_data import sha256,write_once
from .registry import RunRegistry,canonical_json
from .data import FoldScaler
from .environment import CausalPortfolioEnv
from .experts import ExpertConfig,fit_expert,evaluate_agent
from .accounting import ledger_metrics,ledger_frame,transition
from .classical import ClassicalPolicy
from .lockbox import guard_dates
from .metagate import (GateConfig,MetaGate,feature_names,market_context,context_rows,
    assert_oof,fit_gate,evaluate_gate,MARKET_FEATURES,RELATION_FEATURES,EXPERT_FEATURES)

ROOT=Path('artifacts/upgrade_v1/metagate')
SEEDS=[42,7,13,21,37,61,73,89,101,137]
PANEL_HASH='6272bdfa13104f898262abdcbe6851adc5b1b58007071304f99452dc3c06fcea'
FOLD_PATH=Path('artifacts/upgrade_v1/folds/authoritative_20260910/development_fold_plan.csv')
ENV=dict(window_size=30,transaction_cost=.001,max_total_allocation=.70,max_weight_delta=.08,cache_arrays=True)
LABEL='V1_CAUSAL_DEVELOPMENT_RESULT'


def digest(value):return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def inputs():
    p=load_active_panel();guard_dates(p.index)
    a=json.loads(Path('artifacts/upgrade_v1/data_manifest/ACTIVE_DATASET.json').read_text())
    if a['panel_sha256']!=PANEL_HASH:raise ValueError('Wrong authoritative panel')
    folds=pd.read_csv(FOLD_PATH).to_dict('records')
    if len(folds)!=5 or any(pd.Timestamp(f['test_end']).year!=2020+i for i,f in enumerate(folds)):
        raise ValueError('Wrong frozen development folds')
    return p,folds,a


def expert_features(panel):
    return [c for c in panel.attrs['feature_cols'] if c.startswith(('SPY_','SH_','TLT_'))]


def scaled_frame(panel,snapshot):
    f=panel.copy();names=snapshot['feature_names']
    f[names]=(f[names]-np.asarray(snapshot['mean']))/np.asarray(snapshot['scale'])
    f.attrs=dict(asset_cols=panel.attrs['asset_cols'],feature_cols=names)
    return f


def environment(frame,start,end,seed,fold,run_id):
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    guard_dates([start,end])
    i=frame.index.get_loc(start)
    context=frame.iloc[max(0,i-61):frame.index.get_loc(end)+1].copy()
    context.attrs=dict(frame.attrs)
    return CausalPortfolioEnv(context,score_start=start,score_end=end,seed=seed,fold=fold,run_id=run_id,**ENV)


def completed(root):
    root=Path(root)
    paths=sorted(root.glob('*/completion.json'))
    good=[]
    for p in paths:
        m=RunRegistry.verify(p.parent)
        if m['status']=='COMPLETE':good.append(p.parent)
    if len(good)>1:raise ValueError('Duplicate completed experiment key')
    return good[0] if good else None


def new_run(root,model,config,fold,seed,manifest):
    # An unfinished/failed attempt is never overwritten or silently discarded.
    previous=sorted(Path(root).glob('*/run.json'))
    for path in previous:
        if not (path.parent/'completion.json').exists():
            raise RuntimeError('Unfinished prior run requires explicit failure audit: '+str(path.parent))
    run=RunRegistry(root,model=model,config=config,dataset_manifest_hash=manifest,fold=fold,seed=seed)
    if previous:
        run.write_json('replacement.json',dict(original_run_ids=[str(p.parent) for p in previous],
            reason='RETRY_PREVIOUS_FAILED_COMPUTATION; see original failure.json'))
    return run


def fail(run,exc):
    if not (run.path/'completion.json').exists():
        run.write_json('failure.json',dict(type=type(exc).__name__,message=str(exc)))
        run.complete('FAILED')


def prefix_expert(year,seed,model,*,root=ROOT,episodes=100):
    torch.set_num_threads(1)
    panel,_,active=inputs();prefix=panel.loc[:f'{year}-12-31']
    key=Path(root)/'expert_streams'/f'{model}_prefix{year}_seed{seed}'
    found=completed(key)
    if found:
        metadata=RunRegistry.verify(found)
        if metadata['config']['expert']['episodes']!=episodes:raise ValueError('Expert config collision')
        return str(found)
    names=expert_features(panel)
    if len(names)!=48:raise ValueError('Expert feature contract changed')
    fold=dict(fold_id=year,train_start=str(prefix.index[0].date()),train_end=str(prefix.index[-1].date()),
        validation_end=str(prefix.index[-1].date()),test_start=f'{year+1}-01-01',test_end=f'{year+1}-12-31')
    cfg=ExpertConfig(episodes=episodes)
    config=dict(label=LABEL if episodes==100 else 'ENGINEERING_SMOKE_NOT_PAPER',expert=asdict(cfg),
        prefix_year=year,environment=ENV,features=names,dataset_hash=PANEL_HASH,
        selection='FIXED_FINAL_EPOCH_NO_VALIDATION',stage='PREFIX_FIT',torch_threads=1,device='CPU')
    run=new_run(key,model,config,fold,seed,active['manifest_sha256'])
    try:
        scaler=FoldScaler().fit(prefix[names],prefix.index[0],prefix.index[-1],fold=year,run_id=run.run_id)
        run.write_json('scaler.json',scaler.snapshot())
        frame=scaled_frame(prefix,scaler.snapshot())
        env=environment(frame,frame.index[30],frame.index[-1],seed,year,run.run_id)
        start=time.monotonic()
        def progress(ep,steps):
            if ep==1 or ep%10==0:print(f'{model} prefix{year} seed{seed}: epoch {ep}/{episodes}, elapsed {time.monotonic()-start:.1f}s',flush=True)
        f=SimpleNamespace(fold_id=year,train_start=prefix.index[0],train_end=prefix.index[-1])
        agent,history=fit_expert(env,None,f,model,cfg,fixed_prefix=True,progress=progress)
        net=agent.policy_net if model=='DQN' else agent.model
        provenance=dict(agent.v1_provenance,git_sha=run.metadata['git_sha'],dataset_hash=PANEL_HASH,
            config_hash=run.metadata['config_hash'],scaler_hash=sha256(run.path/'scaler.json'),
            expert_train_start=fold['train_start'],expert_train_end=fold['train_end'])
        run.save_checkpoint('checkpoint.pt',dict(state_dict=net.state_dict(),optimizer=agent.optimizer.state_dict(),
            target_state_dict=agent.target_net.state_dict() if model=='DQN' else None,provenance=provenance))
        run.write_json('training.json',dict(provenance=provenance,history=history,elapsed_seconds=time.monotonic()-start))
        run.complete();return str(run.path)
    except Exception as exc:fail(run,exc);raise


def prediction(year,score_year,seed,model,*,root=ROOT,episodes=100):
    key=Path(root)/'expert_streams'/f'{model}_prefix{year}_predict{score_year}_seed{seed}'
    found=completed(key)
    if found:return load_log(found),str(found)
    expert=Path(prefix_expert(year,seed,model,root=root,episodes=episodes))
    meta=RunRegistry.verify(expert);panel,_,active=inputs()
    part=panel.loc[panel.index.year==score_year]
    if part.empty or score_year>2024 or score_year<=year:raise ValueError('Invalid prediction year')
    fold=dict(meta['fold'],test_start=str(part.index[0].date()),test_end=str(part.index[-1].date()))
    config=dict(meta['config'],stage='PREFIX_PREDICTION',expert_run=str(expert),
        checkpoint_hash=sha256(expert/'checkpoint.pt'),score_year=score_year)
    run=new_run(key,model,config,fold,seed,active['manifest_sha256'])
    try:
        snapshot=json.loads((expert/'scaler.json').read_text())
        frame=scaled_frame(panel.loc[:part.index[-1]],snapshot)
        env=environment(frame,part.index[0],part.index[-1],seed,year,run.run_id)
        kwargs=dict(state_dim=env.observation_space.shape,action_dim=env.action_space.n,encoder_type='gru')
        agent=DQNAgent(**kwargs) if model=='DQN' else ACAgent(**kwargs,critic_target_mode='td')
        checkpoint=torch.load(expert/'checkpoint.pt',map_location='cpu',weights_only=False)
        net=agent.policy_net if model=='DQN' else agent.model;net.load_state_dict(checkpoint['state_dict'])
        log=evaluate_agent(env,agent,model)
        for k,v in dict(expert_train_start=fold['train_start'],expert_train_end=fold['train_end'],
            expert_name=model,checkpoint_hash=config['checkpoint_hash'],scaler_hash=sha256(expert/'scaler.json'),
            dataset_hash=PANEL_HASH,transaction_cost=.001,expert_stage=f'PREFIX_{year}',inner_block=score_year,
            expert_run=str(expert),git_sha=run.metadata['git_sha']).items():log[k]=v
        log['prediction_date']=log.decision_cutoff
        run.write_csv('trades.csv',log);run.write_json('metrics.json',ledger_metrics(log));run.complete()
        return log,str(run.path)
    except Exception as exc:fail(run,exc);raise


def load_log(path):
    RunRegistry.verify(path)
    log=pd.read_csv(Path(path)/'trades.csv',float_precision='round_trip')
    for c in ('previous_weights','target_weights','executed_weights','ac_target_weights','dqn_target_weights'):
        if c in log:log[c]=log[c].map(json.loads)
    return log


def block(panel,ac,dqn):
    context=context_rows(ac,dqn,market_context(panel))
    prices=panel[panel.attrs['asset_cols']]
    end=prices.loc[pd.DatetimeIndex(ac.date)].to_numpy()
    start=prices.loc[pd.DatetimeIndex(ac.decision_cutoff)].to_numpy()
    return context,ac,dqn,end/start-1


def oof_blocks(fold,seed,*,root=ROOT,episodes=100):
    panel,_,_=inputs();blocks=[];references=[]
    for year in range(2016,pd.Timestamp(fold['train_end']).year+1):
        ac,ap=prediction(year-1,year,seed,'AC',root=root,episodes=episodes)
        dqn,dp=prediction(year-1,year,seed,'DQN',root=root,episodes=episodes)
        ac=ac.iloc[1:].reset_index(drop=True).copy();dqn=dqn.iloc[1:].reset_index(drop=True).copy()
        for log in (ac,dqn):
            log['outer_fold']=fold['fold_id'];assert_oof(log,fold['train_end'])
        blocks.append(block(panel,ac,dqn));references.append(dict(year=year,AC=ap,DQN=dp))
    if len(blocks)<3:raise ValueError('At least three OOF blocks required')
    provenance_columns=['date','expert_name','expert_train_start','expert_train_end','prediction_date',
        'decision_cutoff','outer_fold','inner_block','seed','checkpoint_hash','scaler_hash','dataset_hash','expert_run']
    provenance=pd.concat([log[provenance_columns] for _,ac,dqn,_ in blocks for log in (ac,dqn)],ignore_index=True)
    write_once(Path(root)/'oof_streams'/f'fold{fold["fold_id"]}_seed{seed}_provenance.csv',provenance.to_csv(index=False,lineterminator='\n'))
    return blocks,references


def preregister(root=ROOT):
    root=Path(root);panel,folds,active=inputs()
    path=root/'METAGATE_PREREGISTRATION.json'
    if path.exists():return json.loads(path.read_text())
    # This prediction block is inside fold0 TRAIN, never outer validation/test.
    ac,ap=prediction(2015,2016,42,'AC',root=root)
    dqn,dp=prediction(2015,2016,42,'DQN',root=root)
    ac=ac.iloc[1:].reset_index(drop=True);dqn=dqn.iloc[1:].reset_index(drop=True)
    assert_oof(ac,folds[0]['train_end']);assert_oof(dqn,folds[0]['train_end'])
    _,_,_,r=block(panel,ac,dqn)
    probes={}
    for name in ('fixed','sinusoidal'):
        held=np.zeros(3);value=10000.;rows=[];previous=.5;switch=[]
        for i in range(len(ac)):
            alpha=.5 if name=='fixed' else .5+.1*np.sin(i/20)
            proposed=alpha*np.asarray(ac.executed_weights.iloc[i])+(1-alpha)*np.asarray(dqn.executed_weights.iloc[i])
            target=np.clip(held+np.clip(proposed-held,-.08,.08),0,1)
            if target.sum()>.7:target*=.7/target.sum()
            target=target.astype(np.float32).astype(float)
            if i==len(ac)-1:target=held
            row=transition(value,held,target,r[i],.001);rows.append(row);value=row['next_value'];held=target
            switch.append(abs(alpha-previous));previous=alpha
        log=pd.DataFrame(rows)
        probes[name]=dict(mean_abs_log_net=float(np.abs(np.log1p(log.net_return)).mean()),
            mean_squared_downside=float(np.minimum(log.net_return,0).pow(2).mean()),
            mean_turnover=float(log.turnover.mean()),mean_abs_alpha_change=float(np.mean(switch)))
    calibration=dict(label='TRAIN_OOF_MAGNITUDE_ONLY',fold=0,seed=42,year=2016,expert_refs=[ap,dp],
        probes=probes,coefficients=dict(lambda_down=1.,lambda_turn=.001),validation_inspected=False)
    write_once(root/'preregistration/CALIBRATION.json',canonical_json(calibration))
    write_once(root/'DEVELOPMENT_SEEDS.json',canonical_json(SEEDS))
    registration=dict(generation=1,created_before_gate_validation=True,folds=folds,seeds=SEEDS,
        seed_hash=sha256(root/'DEVELOPMENT_SEEDS.json'),dataset_hash=PANEL_HASH,
        manifest_hash=active['manifest_sha256'],fold_hash=sha256(FOLD_PATH),
        protocol_path='docs/research/METAGATE_DEVELOPMENT_PROTOCOL.md',
        protocol_hash=sha256('docs/research/METAGATE_DEVELOPMENT_PROTOCOL.md'),
        calibration_hash=sha256(root/'preregistration/CALIBRATION.json'),
        expert=asdict(ExpertConfig(episodes=100)),gate=asdict(GateConfig()),
        architectures=['M0','M1'],switching=[[.01,0.],[.02,.0001],[.05,.001]],
        candidate_count_per_fold=7,features=dict(expert=EXPERT_FEATURES,market=MARKET_FEATURES,relations=RELATION_FEATURES),
        alpha_bounds=[.25,.75],environment=ENV,selection=dict(metric='MEDIAN_VALIDATION_SHARPE',tie=.02,
            turnover_ratio=1.25,drawdown_margin=.02,hierarchical=True),
        success=dict(sharpe_vs_both='POSITIVE',positive_folds=3,turnover_ratio=1.15,drawdown_margin=.01,
            compensation_exception=False,validation_feasible_all_folds=True,ranking_sharpe_tie=.03),
        bootstrap=dict(samples=1000,block_length=20,seed=42),cost_sensitivity=[.001,.0015,.002],
        final_refit=False,final_setting_rule='SELECTED_VARIANT_FOLD4_VALIDATION_SETTINGS',
        lockbox_strategy_metric_access_count=0,device='CPU',torch_threads=1)
    write_once(path,canonical_json(registration))
    write_once(root/'preregistration/SHA256.json',canonical_json(dict(preregistration=sha256(path),
        seeds=sha256(root/'DEVELOPMENT_SEEDS.json'))))
    return registration


def registration(root=ROOT):
    root=Path(root);p=root/'METAGATE_PREREGISTRATION.json';hashes=json.loads((root/'preregistration/SHA256.json').read_text())
    if sha256(p)!=hashes['preregistration']:raise ValueError('Preregistration modified')
    reg=json.loads(p.read_text())
    if sha256(reg['protocol_path'])!=reg['protocol_hash'] or sha256(FOLD_PATH)!=reg['fold_hash']:
        raise ValueError('Frozen protocol/folds changed')
    if sha256(root/'DEVELOPMENT_SEEDS.json')!=reg['seed_hash']:raise ValueError('Seeds changed')
    return reg


def select_candidate(records,g0,*,tie=.02):
    reference=pd.DataFrame(g0).median(numeric_only=True);candidates=[]
    for candidate,rows in records.items():
        frame=pd.DataFrame(rows)
        if len(frame)!=len(SEEDS) or set(frame.seed)!=set(SEEDS):raise ValueError('Incomplete validation seeds')
        m=frame.median(numeric_only=True)
        feasible=bool(np.isfinite(frame[['sharpe','sortino','turnover','max_drawdown']]).all().all() and
            m.turnover<=1.25*reference.turnover+1e-15 and abs(m.max_drawdown)<=abs(reference.max_drawdown)+.02)
        candidates.append(dict(candidate=candidate,feasible=feasible,sharpe=float(m.sharpe),
            turnover=float(m.turnover),drawdown=float(abs(m.max_drawdown)),architecture=rows[0]['architecture']))
    eligible=[c for c in candidates if c['feasible']] or candidates
    best=max(c['sharpe'] for c in eligible)
    tied=[c for c in eligible if best-c['sharpe']<=tie]
    selected=min(tied,key=lambda c:(c['architecture']!='M0',c['turnover'],c['drawdown'],c['candidate']))
    return dict(selected=selected,candidates=candidates,selection_source='OUTER_VALIDATION_ONLY')


def gate_run(fold,seed,config,*,root=ROOT):
    root=Path(root);reg=registration(root);candidate=digest(asdict(config))[:12]
    key=root/'validation'/f'fold{fold["fold_id"]}_{config.variant}_{candidate}_seed{seed}'
    found=completed(key)
    if found:return str(found)
    panel,_,active=inputs();year=pd.Timestamp(fold['train_end']).year
    blocks,refs=oof_blocks(fold,seed,root=root)
    ac,ap=prediction(year,year+1,seed,'AC',root=root);dqn,dp=prediction(year,year+1,seed,'DQN',root=root)
    context,_,_,_=block(panel,ac,dqn)
    cfg=dict(label=LABEL,gate=asdict(config),preregistration_hash=sha256(root/'METAGATE_PREREGISTRATION.json'),
        oof_refs=refs,validation_experts=[ap,dp],environment=ENV,dataset_hash=PANEL_HASH,stage='MODEL_SELECTION')
    run=new_run(key,config.variant,cfg,fold,seed,active['manifest_sha256'])
    try:
        model,scaler,history=fit_gate(config,blocks,seed,fold)
        run.write_json('gate_scaler.json',scaler.snapshot())
        run.save_checkpoint('checkpoint.pt',dict(state_dict=model.state_dict(),config=asdict(config),
            git_sha=run.metadata['git_sha'],dataset_hash=PANEL_HASH,fold=fold,seed=seed,
            config_hash=run.metadata['config_hash'],training_cutoff=fold['train_end'],scaler_hash=sha256(run.path/'gate_scaler.json')))
        run.write_json('training.json',dict(history=history,OOF_blocks=len(blocks),references=refs))
        rawframe=panel.copy();rawframe.attrs=dict(asset_cols=panel.attrs['asset_cols'],feature_cols=expert_features(panel))
        env=environment(rawframe,fold['validation_start'],fold['validation_end'],seed,fold['fold_id'],run.run_id)
        log=evaluate_gate(env,ac,dqn,context,model,scaler,config.variant)
        run.write_csv('trades.csv',log);run.write_csv('gate_context.csv',context.reset_index())
        run.write_json('metrics.json',ledger_metrics(log));run.complete()
        return str(run.path)
    except Exception as exc:fail(run,exc);raise


def baseline_run(fold,seed,variant,partition,*,root=ROOT):
    root=Path(root);registration(root)
    key=root/partition/f'fold{fold["fold_id"]}_{variant}_seed{seed}'
    found=completed(key)
    if found:return str(found)
    panel,_,active=inputs();prefix=pd.Timestamp(fold['train_end']).year
    start,end=fold[partition+'_start'],fold[partition+'_end']
    year=pd.Timestamp(start).year
    ac,ap=prediction(prefix,year,seed,'AC',root=root);dqn,dp=prediction(prefix,year,seed,'DQN',root=root)
    context,_,_,_=block(panel,ac,dqn)
    cfg=dict(label=LABEL,stage=partition.upper(),expert_refs=[ap,dp],environment=ENV,dataset_hash=PANEL_HASH)
    run=new_run(key,variant,cfg,fold,seed,active['manifest_sha256'])
    try:
        raw=panel.copy();raw.attrs=dict(asset_cols=panel.attrs['asset_cols'],feature_cols=expert_features(panel))
        if variant in ('AC','DQN'):
            log=(ac if variant=='AC' else dqn).copy();log['fold']=fold['fold_id'];log['run_id']=run.run_id
        else:log=evaluate_gate(environment(raw,start,end,seed,fold['fold_id'],run.run_id),ac,dqn,context,variant=variant)
        run.write_csv('trades.csv',log);run.write_json('metrics.json',ledger_metrics(log));run.complete();return str(run.path)
    except Exception as exc:fail(run,exc);raise


def restore_gate(path):
    path=Path(path);RunRegistry.verify(path)
    checkpoint=torch.load(path/'checkpoint.pt',map_location='cpu',weights_only=False)
    model=MetaGate(GateConfig(**checkpoint['config']));model.load_state_dict(checkpoint['state_dict'])
    snapshot=json.loads((path/'gate_scaler.json').read_text())
    class FrozenScaler:
        def transform(self,frame):
            if list(frame)!=snapshot['feature_names']:raise ValueError('Gate scaler schema')
            return (frame-np.array(snapshot['mean']))/np.array(snapshot['scale'])
    return model,FrozenScaler()


def test_gate(fold,seed,variant,selected_path,*,root=ROOT):
    root=Path(root);registration(root)
    lock_path=root/'configs'/f'fold{fold["fold_id"]}_selection.json'
    selected=json.loads(lock_path.read_text())
    if selected['variants'][variant]['runs'][str(seed)]!=selected_path:raise ValueError('Unselected test candidate')
    key=root/'test'/f'fold{fold["fold_id"]}_{variant}_seed{seed}'
    found=completed(key)
    if found:return str(found)
    panel,_,active=inputs();prefix=pd.Timestamp(fold['train_end']).year;year=pd.Timestamp(fold['test_start']).year
    ac,ap=prediction(prefix,year,seed,'AC',root=root);dqn,dp=prediction(prefix,year,seed,'DQN',root=root)
    context,_,_,_=block(panel,ac,dqn);model,scaler=restore_gate(selected_path)
    config=dict(label=LABEL,stage='OUTER_TEST_FIXED_TRAIN_CHECKPOINT',selected_gate=selected_path,
        selection_hash=sha256(lock_path),expert_refs=[ap,dp],environment=ENV,dataset_hash=PANEL_HASH,gate=asdict(model.config))
    run=new_run(key,variant,config,fold,seed,active['manifest_sha256'])
    try:
        raw=panel.copy();raw.attrs=dict(asset_cols=panel.attrs['asset_cols'],feature_cols=expert_features(panel))
        env=environment(raw,fold['test_start'],fold['test_end'],seed,fold['fold_id'],run.run_id)
        log=evaluate_gate(env,ac,dqn,context,model,scaler,variant)
        run.write_csv('trades.csv',log);run.write_csv('gate_context.csv',context.reset_index())
        run.write_json('metrics.json',ledger_metrics(log))
        run.write_json('checkpoint_reference.json',dict(path=selected_path,sha256=sha256(Path(selected_path)/'checkpoint.pt')))
        if model.config.architecture=='M0':
            run.write_json('interpretation.json',dict(features=model.features,coefficients=model.net.weight.detach().numpy().ravel().tolist(),
                intercept=float(model.net.bias.detach()[0]),scale='OOF_STANDARDIZED_CONTEXT'))
        else:
            valid=context[model.features].dropna();x=torch.tensor(scaler.transform(valid).to_numpy(),requires_grad=True)
            model.net(x).sum().backward()
            run.write_json('interpretation.json',dict(features=model.features,mean_abs_logit_sensitivity=x.grad.abs().mean(0).tolist(),
                limitation='LOCAL_LOGIT_SENSITIVITY_NOT_CAUSAL_FEATURE_IMPORTANCE'))
        run.complete();return str(run.path)
    except Exception as exc:fail(run,exc);raise


def classical_run(fold,variant,*,root=ROOT):
    root=Path(root);registration(root);key=root/'test'/f'fold{fold["fold_id"]}_{variant}_deterministic'
    found=completed(key)
    if found:return str(found)
    panel,_,active=inputs();panel.attrs['feature_cols']=expert_features(panel)
    config=dict(label=LABEL,deterministic=True,environment=ENV,dataset_hash=PANEL_HASH,
        classical=dict(lookback=60,min_observations=20,shrinkage=.1,ridge=1e-6,target_daily_vol=.01))
    run=new_run(key,variant,config,fold,42,active['manifest_sha256'])
    try:
        env=environment(panel,fold['test_start'],fold['test_end'],42,fold['fold_id'],run.run_id)
        policy=ClassicalPolicy(variant,**config['classical'])
        while not env.done:env.step(policy(env))
        log=ledger_frame(env.rows);run.write_csv('trades.csv',log)
        run.write_json('metrics.json',ledger_metrics(log));run.write_json('diagnostics.json',policy.diagnostics)
        run.complete();return str(run.path)
    except Exception as exc:fail(run,exc);raise
