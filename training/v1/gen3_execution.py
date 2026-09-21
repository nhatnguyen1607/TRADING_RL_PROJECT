"""Execution adapters around the frozen nine-action learner and canonical ledger."""
import csv,json,random,time
from types import FunctionType,SimpleNamespace
import numpy as np
import pandas as pd
import torch
from . import gen3_registry as reg
from .gen3_hold_dqn import HoldConfig,HoldDQNAgent,HoldPortfolioEnv,greedy_decision,training_adapter
from .gen2_dqn import target_gap
from .experts import fit_expert,ExpertConfig,evaluate_agent
from .metagate_pipeline import inputs,scaled_frame,environment,expert_features,load_log,ENV,PANEL_HASH
from .accounting import ledger_metrics
from .metagate import evaluate_gate
from .local_data import sha256,write_once
from .registry import canonical_json,RunRegistry


def hold_environment(frame,start,end,seed,fold,run_id):
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    i=frame.index.get_loc(start)
    context=frame.iloc[max(0,i-61):frame.index.get_loc(end)+1].copy()
    context.attrs=dict(frame.attrs)
    return HoldPortfolioEnv(context,score_start=start,score_end=end,seed=seed,fold=fold,run_id=run_id,**ENV)


class Observer:
    """Observational trace; no global RNG draw, learning or ledger mutation."""
    def __init__(self,sink):self.sink=sink;self.last=None;self.episode=-1
    def attach(self,agent):
        original=agent.act
        def act(state):
            shadow=random.Random(0);shadow.setstate(random.getstate())
            exploration=shadow.random()<agent.epsilon
            with torch.no_grad():q=agent.policy_net(torch.as_tensor(state,dtype=torch.float32).unsqueeze(0)).squeeze(0)
            decision=greedy_decision(q)
            action=original(state)
            self.last=dict(decision,action=int(action),epsilon=float(agent.epsilon),exploration=exploration)
            return action
        agent.act=act
        return agent
    def emit(self,info,base,replay,lam):
        if self.last is None:raise RuntimeError('Missing action observation')
        d,t,p=target_gap(info['previous_weights'],info['target_weights'],info['executed_weights'],cancelled=info['terminal_order_cancelled'])
        self.sink(dict(self.last,episode=self.episode,date=str(info['date']),decision_cutoff=str(info['decision_cutoff']),
            held=info['previous_weights'],raw=info['target_weights'],executed=info['executed_weights'],
            terminal_order_cancelled=bool(info['terminal_order_cancelled']),target_distance=d,executed_movement=t,P=p,
            base_reward=float(base),replay_reward=float(replay),lambda_change=lam,
            gross_return=float(info['gross_return']),net_return=float(info['net_return']),
            transaction_cost=float(info['cost_dollars']),turnover=float(info['turnover'])))


class ObservedEnv:
    def __init__(self,env,observer,lam,training):self.env=env;self.observer=observer;self.lam=lam;self.training=training
    def __getattr__(self,name):return getattr(self.env,name)
    def reset(self,**kwargs):
        self.observer.episode+=1
        return self.env.reset(**kwargs)
    def step(self,action):
        state,reward,done,info=self.env.step(action)
        base=self.env.shaping_rows[-1]['base_reward'] if self.training else reward
        self.observer.emit(info,base,reward,self.lam)
        return state,reward,done,info


def csv_sink(handle):
    writer=None
    def emit(row):
        nonlocal writer
        row={k:json.dumps(np.asarray(v).tolist(),separators=(',',':')) if isinstance(v,(list,np.ndarray)) else v for k,v in row.items()}
        if writer is None:writer=csv.DictWriter(handle,fieldnames=list(row),lineterminator='\n');writer.writeheader()
        writer.writerow(row)
    return emit


def fit_hold(env,fold,config,hold_config,*,observer=None,progress=None):
    if (config.episodes,config.dqn_batch_size,config.dqn_train_every)!=(100,64,4):raise ValueError('Frozen fit configuration required')
    def factory(state_dim,action_dim,encoder_type,batch_size,train_every):
        if (action_dim,encoder_type,batch_size,train_every)!=(9,'gru',64,4):raise ValueError('Learner override prohibited')
        agent=HoldDQNAgent(state_dim)
        return observer.attach(agent) if observer else agent
    # Bind only the factory in a private globals dictionary; do not mutate the
    # shared fit function, imported module, or any learner math.
    fit=FunctionType(fit_expert.__code__,dict(fit_expert.__globals__,DQNAgent=factory),fit_expert.__name__,fit_expert.__defaults__)
    fit.__kwdefaults__=fit_expert.__kwdefaults__.copy()
    adapter=training_adapter(env,hold_config)
    wrapped=ObservedEnv(adapter,observer,hold_config.lambda_change,True) if observer else adapter
    agent,history=fit(wrapped,None,fold,'DQN',config,fixed_prefix=True,progress=progress)
    agent.v1_provenance.update(hold_config.identity())
    return agent,history


def train(k,mode,seed):
    torch.set_num_threads(1);m=reg.frozen();f=m['folds'][k];hc=HoldConfig(k,mode)
    source=reg.verify_source(m['expert_sources'][f'{k}_DQN_{seed}'])
    cfg=dict(hc.identity(),expert=m['expert_config'],environment=ENV,dataset_hash=PANEL_HASH,
        scaler_hash=sha256(source/'scaler.json'),scaler_source=str(source),features=m['features'],
        manifest_hash=sha256(reg.MANIFEST),stage='FIXED_FINAL_EPOCH_PREFIX_FIT',torch_threads=1,device='CPU')
    key=reg.fit_key(k,mode,seed)
    with reg.file_lock(reg.ROOT/'locks'/key):
        found,run=reg.begin(key,mode,cfg,f,seed,m)
        if found:return dict(path=str(found),reused=True,technical_rerun=False)
        try:
            panel,_,_=inputs();prefix=panel.loc[f['train_start']:f['train_end']]
            snapshot=reg.read(source/'scaler.json');run.write_json('scaler.json',snapshot)
            frame=scaled_frame(prefix,snapshot);env=hold_environment(frame,frame.index[30],frame.index[-1],seed,k,run.run_id)
            fold=SimpleNamespace(fold_id=k,train_start=prefix.index[0],train_end=prefix.index[-1]);started=time.monotonic()
            print(f'START fold={k} method={mode} seed={seed}; checkpoint={run.path}',flush=True)
            with (run.path/'training_decisions.csv').open('x',encoding='utf-8',newline='') as handle:
                observer=Observer(csv_sink(handle))
                def progress(epoch,steps):
                    handle.flush()
                    if epoch==1 or epoch%10==0:print(f'Fold {k} {mode} seed {seed}: epoch {epoch}/100; elapsed={time.monotonic()-started:.1f}s',flush=True)
                agent,history=fit_hold(env,fold,ExpertConfig(**m['expert_config']),hc,observer=observer,progress=progress)
            provenance=dict(agent.v1_provenance,git_sha=m['git_sha'],dataset_hash=PANEL_HASH,
                config_hash=run.metadata['config_hash'],scaler_hash=sha256(run.path/'scaler.json'),
                expert_train_start=f['train_start'],expert_train_end=f['train_end'])
            run.save_checkpoint('checkpoint.pt',dict(state_dict=agent.policy_net.state_dict(),target_state_dict=agent.target_net.state_dict(),optimizer=agent.optimizer.state_dict(),provenance=provenance))
            run.write_json('training.json',dict(history=history,provenance=provenance));run.complete()
            print(f'COMPLETE fold={k} method={mode} seed={seed}',flush=True)
            return dict(path=str(run.path),reused=False,technical_rerun=(run.path/'replacement.json').exists())
        except Exception as exc:reg.fail(run,exc);raise


def require_training():
    receipt=reg.read(reg.ROOT/'TRAINING_COMPLETE.json')
    expected={(k,mode,s) for k in range(5) for mode in reg.MODES for s in reg.SEEDS}
    if receipt['manifest_hash']!=sha256(reg.MANIFEST) or {(r['fold'],r['mode'],r['seed']) for r in receipt['fits']}!=expected or len(receipt['fits'])!=100:
        raise ValueError('All100 fits must precede evaluation')
    for r in receipt['fits']:
        p=reg.Path(r['path'])
        if sha256(p/'completion.json')!=r['completion_hash'] or reg.read(p/'completion.json')['status']!='COMPLETE':raise ValueError('Training receipt mismatch')
    return receipt


def test_key(k,mode,seed):return f'test_fold{k}_{mode}_seed{seed}'


def evaluate(k,mode,seed):
    torch.set_num_threads(1);m=reg.frozen();require_training();f=m['folds'][k];hc=HoldConfig(k,mode)
    expert=reg.verified(reg.fit_key(k,mode,seed))
    if expert is None:raise ValueError('Missing fit')
    cfg=dict(hc.identity(),stage='test',checkpoint_hash=sha256(expert/'checkpoint.pt'),expert_path=str(expert),environment=ENV,dataset_hash=PANEL_HASH,manifest_hash=sha256(reg.MANIFEST))
    key=test_key(k,mode,seed)
    with reg.file_lock(reg.ROOT/'locks'/key):
        found,run=reg.begin(key,mode,cfg,f,seed,m)
        if found:return str(found)
        try:
            panel,_,_=inputs();snapshot=reg.read(expert/'scaler.json');frame=scaled_frame(panel.loc[:f['test_end']],snapshot)
            env=hold_environment(frame,f['test_start'],f['test_end'],seed,k,run.run_id)
            agent=HoldDQNAgent(env.observation_space.shape)
            ck=torch.load(expert/'checkpoint.pt',map_location='cpu',weights_only=False);agent.policy_net.load_state_dict(ck['state_dict'])
            decisions=[];observer=Observer(decisions.append);observer.attach(agent)
            log=evaluate_agent(ObservedEnv(env,observer,hc.lambda_change,False),agent,'DQN')
            for name,value in dict(expert_name='DQN',expert_train_start=f['train_start'],expert_train_end=f['train_end'],checkpoint_hash=cfg['checkpoint_hash'],scaler_hash=sha256(expert/'scaler.json'),dataset_hash=PANEL_HASH,transaction_cost=.001,expert_stage=f"PREFIX_{f['train_end'][:4]}",inner_block=int(f['test_start'][:4]),expert_run=str(expert),git_sha=m['git_sha']).items():log[name]=value
            log['prediction_date']=log.decision_cutoff
            run.write_csv('trades.csv',log)
            with (run.path/'decisions.csv').open('x',encoding='utf-8',newline='') as handle:
                sink=csv_sink(handle)
                for row in decisions:sink(row)
            run.write_json('metrics.json',ledger_metrics(log));run.complete();return str(run.path)
        except Exception as exc:reg.fail(run,exc);raise


def ensemble(k,seed):
    m=reg.frozen();require_training();f=m['folds'][k]
    ap=reg.verify_source(m['sources'][f'{k}_AC_{seed}']);dp=reg.verified(test_key(k,'V3_PRIMARY',seed))
    if dp is None:raise ValueError('Missing V3 stream')
    cfg=dict(expert_refs=[reg.source_receipt(ap),reg.source_receipt(dp)],environment=ENV,dataset_hash=PANEL_HASH,manifest_hash=sha256(reg.MANIFEST),alpha=.5)
    key=test_key(k,'G0V3',seed)
    with reg.file_lock(reg.ROOT/'locks'/key):
        found,run=reg.begin(key,'G0_V3',cfg,f,seed,m)
        if found:return str(found)
        try:
            ac,dqn=load_log(ap),load_log(dp);panel,_,_=inputs();panel.attrs['feature_cols']=expert_features(panel)
            env=environment(panel,f['test_start'],f['test_end'],seed,k,run.run_id)
            log=evaluate_gate(env,ac,dqn,pd.DataFrame(index=pd.DatetimeIndex(ac.decision_cutoff)),variant='G0')
            run.write_csv('trades.csv',log);run.write_json('metrics.json',ledger_metrics(log));run.complete();return str(run.path)
        except Exception as exc:reg.fail(run,exc);raise


def fold_index(k):
    m=reg.frozen();require_training();rows=[]
    for model in ('DQN_V1','DQN_V2','DQN_V3','DQN_V3_HOLD_ONLY','G0_V1','G0_V2','G0_V3',*reg.CLASSICAL):
        for seed in (reg.SEEDS if model not in reg.CLASSICAL else [42]):
            mode={'DQN_V3':'V3_PRIMARY','DQN_V3_HOLD_ONLY':'V3_HOLD_ONLY','G0_V3':'G0V3'}.get(model)
            p=reg.verified(test_key(k,mode,seed)) if mode else reg.verify_source(m['sources'][f'{k}_{model}_{seed}'])
            if p is None:raise ValueError('Test incomplete')
            rows.append(dict(model=model,fold=k,seed=seed,**reg.source_receipt(p)))
    if len(rows)!=75:raise ValueError('Wrong fold matrix')
    write_once(reg.ROOT/f'fold{k}_test_index.json',canonical_json(rows));return rows

