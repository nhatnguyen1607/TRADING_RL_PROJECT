"""Account-state/neutral-cap diagnostics; no new candidate in this module."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scripts.run_meta_ensemble import _rolling_score,_adaptive_options_weight
from training.repair import options_assumed as o
from training.repair.options_cap_study import SOURCE,coordinate,constraints,write,csv
from training.repair.options_v2 import save_log,verify_hashes,CONFIG as V2
from training.repair.shared_bootstrap import paired_many
from training.v1.local_data import sha256
from training.v1.statistics import METRICS

FOLDS=V2['folds'];PRIOR=Path('artifacts/options_v2_20261007')
BASES=['Fixed50_50','OptionsEnsemble','MetaCap0.15','Constant15']
STATIC={'Cash':[0,0,0],'StaticSPY70':[.7,0,0],'StaticSH70':[0,.7,0],'StaticTLT70':[0,0,.7],'StaticEqual70':[.7/3]*3}

def load_log(path):
    f=pd.read_csv(path,float_precision='round_trip')
    for c in ['previous_weights','target_weights','executed_weights']:f[c]=f[c].map(json.loads)
    return f

def score_details(base,opt,i):
    r=pd.DataFrame(dict(Baseline=base.net_return,Options=opt.net_return));t=pd.DataFrame(dict(Baseline=base.turnover,Options=opt.turnover))
    qb=_rolling_score(r,t,i,'Baseline',20);qo=_rolling_score(r,t,i,'Options',20)
    raw=_adaptive_options_weight(r,t,i,20,1.,0.,1.);beta=min(raw,.15)
    return dict(q_base=qb,q_opt=qo,score_gap=qo-qb,beta_before_cap=raw,beta_after_cap=beta,
        cap_hit=raw>=.15,score_options_better=qo>qb,
        window_options_net_better=bool(opt.net_return.iloc[max(0,i-20):i].mean()>base.net_return.iloc[max(0,i-20):i].mean()) if i else False)

def constant(env,base,opt):
    env.reset()
    for i in range(len(base)):env.step(.85*np.asarray(base.iloc[i].executed_weights)+.15*np.asarray(opt.iloc[i].executed_weights))
    return o.ledger_frame(env.rows)

def agent_for(env,model,seed):
    fit=o.verify_fit(SOURCE,model,seed);cp=torch.load(fit['checkpoint'],map_location='cpu',weights_only=False)
    if cp['seed']!=seed or cp['model']!=model:raise ValueError('Seed/model mismatch')
    a=o.core.make_agent(env,o.ALGORITHMS[model]);o.core.restore(a,cp['state'])
    if hasattr(a,'epsilon'):a.epsilon=0.
    for value in vars(a).values():
        if isinstance(value,torch.nn.Module):value.eval()
    return a

def act(a,model,state):
    with torch.no_grad():x=a.act(state) if o.ALGORITHMS[model]=='DQN' else a.act(state,deterministic=True)
    return int(x[0] if o.ALGORITHMS[model].startswith('AC') else x)

def query_state(env,outer_weights,feedback):
    state=env._get_obs().copy()
    if feedback:state[:,-4:]=np.r_[1-np.sum(outer_weights),outer_weights]
    return state

def online(env_factory,seed,kind,feedback=True):
    """Only account INPUT is substituted; private expert/branch shadow books retained."""
    models=['AC','DQN','OptionsPPO','OptionsDQN'];envs={m:env_factory(m) for m in models}
    agents={m:agent_for(envs[m],m,seed) for m in models};outer=env_factory();base=env_factory();opt=env_factory();trace=[]
    for e in [*envs.values(),outer,base,opt]:e.reset()
    while not outer.done:
        weights=outer.weights.copy();i=len(outer.rows)
        if kind=='MetaCap0.15':
            beta=.15 if i==0 else score_details(o.ledger_frame(base.rows),o.ledger_frame(opt.rows),i)['beta_after_cap']
        else:beta=0. if kind=='Fixed50_50' else 1. if kind=='OptionsEnsemble' else .15
        for m in models:
            e=envs[m];state=query_state(e,weights,feedback);action=act(agents[m],m,state)
            own=np.r_[1-e.weights.sum(),e.weights];given=state[-1,-4:].copy()
            e.step(action);e.rows[-1]['action_index']=action
            trace.append(dict(date=e.rows[-1]['date'],decision_cutoff=e.rows[-1]['decision_cutoff'],model=m,action=action,private_account=own.tolist(),supplied_account=given.tolist(),outer_previous_weights=weights.tolist(),expert_target=e.rows[-1]['target_weights'],expert_smoothed=e.rows[-1]['executed_weights']))
        base.step(.5*np.asarray(envs['AC'].rows[-1]['executed_weights'])+.5*np.asarray(envs['DQN'].rows[-1]['executed_weights']))
        opt.step(.5*np.asarray(envs['OptionsPPO'].rows[-1]['executed_weights'])+.5*np.asarray(envs['OptionsDQN'].rows[-1]['executed_weights']))
        outer.step((1-beta)*np.asarray(base.rows[-1]['executed_weights'])+beta*np.asarray(opt.rows[-1]['executed_weights']))
        outer.rows[-1].update(beta=beta,account_mode='ensemble_input_private_shadow_books' if feedback else 'private_input_private_shadow_books')
    return o.ledger_frame(outer.rows),pd.DataFrame(trace)

def attribution(panel,log,reference):
    dates=pd.DatetimeIndex(log.date);cut=pd.DatetimeIndex(log.decision_cutoff)
    prices=panel[['Close_SPY','Close_SH','Close_TLT']];ret=prices.loc[dates].to_numpy()/prices.loc[cut].to_numpy()-1
    raw=np.vstack([np.zeros(3),np.stack(log.target_weights)[:-1]])
    selection=((raw-np.stack(reference.previous_weights))*ret).sum(axis=1)
    smooth=((np.stack(log.previous_weights)-raw)*ret).sum(axis=1)
    gap=log.gross_return.to_numpy()-reference.gross_return.to_numpy()
    np.testing.assert_allclose(selection+smooth,gap,atol=1e-12)
    lg=np.log1p(log.gross_return)-np.log1p(reference.gross_return)
    factor=np.divide(lg,gap,out=1/(1+reference.gross_return.to_numpy()),where=abs(gap)>1e-14)
    costs=np.log1p(-log.cost_fraction)-np.log1p(-reference.cost_fraction)
    out=pd.DataFrame(dict(date=log.date,signal_log_gap=factor*selection,smoothing_log_gap=factor*smooth,cost_log_gap=costs))
    np.testing.assert_allclose(out.iloc[:,1:].to_numpy().sum(),np.log(log.next_value.iloc[-1]/reference.next_value.iloc[-1]),atol=1e-11)
    return out

def drift_diagnostic(panel,log):
    prices=panel[['Close_SPY','Close_SH','Close_TLT']];returns=prices.loc[pd.DatetimeIndex(log.date)].to_numpy()/prices.loc[pd.DatetimeIndex(log.decision_cutoff)].to_numpy()-1
    old=np.stack(log.previous_weights);target=np.stack(log.executed_weights);gross=(old*returns).sum(axis=1)
    drift=old*(1+returns)/(1+gross[:,None]);implied=abs(target-drift).sum(axis=1)
    return pd.DataFrame(dict(date=log.date,logged_turnover=log.turnover,drifted_pretrade_turnover=implied,logged_cost=log.cost_dollars,
        drift_fee_at_logged_wealth=log.previous_value*(1+gross)*.001*implied,terminal_order_cancelled=log.terminal_order_cancelled))

def summarize(root,records,logs,comparisons):
    result=pd.DataFrame(records);csv(root/'PER_FOLD_SEED.csv',result)
    perseed=result.groupby(['model','seed'])[list(METRICS)].mean().reset_index();csv(root/'PER_SEED.csv',perseed)
    csv(root/'SUMMARY.csv',pd.DataFrame([dict(model=m,metric=k,mean=g[k].mean(),sample_sd=g[k].std(ddof=1)) for m,g in perseed.groupby('model') for k in METRICS]))
    paired=[]
    for a,b in comparisons:
        for fold in FOLDS:
            for seed in o.SEEDS:
                ma=o.ledger_metrics(logs[(fold['fold'],seed,a)]);mb=o.ledger_metrics(logs[(fold['fold'],seed,b)])
                paired.append(dict(model=a,comparator=b,fold=fold['fold'],seed=seed,**{k:ma[k]-mb[k] for k in METRICS}))
    csv(root/'PAIRED.csv',pd.DataFrame(paired));csv(root/'CI.csv',paired_many(logs,comparisons))

def diagnostic(root,lock_path):
    started=time.perf_counter();torch.set_num_threads(1);sha=o.core.clean_sha();lock=json.loads(lock_path.read_text());verify_hashes(lock['protected']);verify_hashes(lock['source'])
    write(root/'OPEN.json',dict(git_sha=sha,opened_at=o.now(),lock_sha256=sha256(lock_path)))
    panel,c,s,m=o.load(SOURCE);timeline=pd.read_csv(SOURCE/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    all_logs={};records=[];manifest=[];daily=[];attributes=[];drifts=[];traces=[];parities=[]
    old_manifest=pd.read_csv(PRIOR/'LOG_MANIFEST.csv')
    for fold in FOLDS:
        for seed in o.SEEDS:
            def env(model='DQN'):
                e=o.environment(panel,fold['start'],fold['end'],seed,'evidence_diagnostic',model);e.fold=fold['fold'];return e
            logs={}
            for name in ['DQN','AC','SAC','OptionsDQN','OptionsPPO',*BASES[:3]]:
                path=PRIOR/'logs'/f'fold{fold["fold"]}_{name}_seed{seed}.csv'
                assert sha256(path)==old_manifest.loc[old_manifest.path==str(path),'sha256'].iloc[0]
                logs[name]=load_log(path)
            logs['Constant15']=constant(env(),logs['Fixed50_50'],logs['OptionsEnsemble'])
            for name,weights in STATIC.items():
                e=env();e.reset()
                while not e.done:e.step(weights)
                logs[name]=o.ledger_frame(e.rows)
            for name in BASES:
                parity,_=online(env,seed,name,False)
                np.testing.assert_allclose(parity.next_value,logs[name].next_value,atol=1e-10,rtol=1e-12)
                parities.append(dict(fold=fold['fold'],seed=seed,model=name,offline_online_private_parity='PASS'))
                feedback,t=online(env,seed,name,True);feedback_name='Feedback_'+name;logs[feedback_name]=feedback
                t['ensemble']=name;t['seed']=seed;t['fold']=fold['fold'];traces.append(t)
            for i,row in logs['MetaCap0.15'].iterrows():
                d=score_details(logs['Fixed50_50'],logs['OptionsEnsemble'],i)
                np.testing.assert_allclose(d['beta_after_cap'],row.outer_beta,atol=1e-14)
                target=np.asarray(row.target_weights);prev=np.asarray(row.previous_weights);done=bool(row.terminal_order_cancelled)
                daily.append(dict(fold=fold['fold'],seed=seed,date=row.date,**d,
                    target_delta_l1=float(abs(target-prev).sum()),executed_delta_l1=row.turnover,
                    delta_block=bool(np.any(abs(target-prev)>.05+1e-12)) and not done,
                    smoothing_l1=float(abs(target-np.asarray(row.executed_weights)).sum()),terminal_cancelled=done))
            for name,log in logs.items():
                path=root/'logs'/f'fold{fold["fold"]}_{name}_seed{seed}.csv';save_log(path,log,timeline);all_logs[(fold['fold'],seed,name)]=log
                metric=o.ledger_metrics(log);down=np.sqrt(np.mean(np.minimum(log.net_return.to_numpy(),0)**2))
                records.append(dict(fold=fold['fold'],seed=seed,model=name,**metric,sortino_target_rms=float(np.sqrt(252)*log.net_return.mean()/down) if down>0 else np.nan))
                manifest.append(dict(fold=fold['fold'],seed=seed,model=name,path=str(path),sha256=sha256(path)))
                if name in BASES or name in STATIC:
                    x=drift_diagnostic(panel,log);x['model']=name;x['fold']=fold['fold'];x['seed']=seed;drifts.append(x)
            for name,ref in [('MetaCap0.15','OptionsEnsemble'),('MetaCap0.15','Constant15'),('Constant15','Fixed50_50')]:
                x=attribution(panel,logs[name],logs[ref]);x['model']=name;x['comparator']=ref;x['fold']=fold['fold'];x['seed']=seed;attributes.append(x)
            print('diagnostic fold',fold['fold'],'seed',seed,flush=True)
    csv(root/'SCORE_DIAGNOSTIC.csv',pd.DataFrame(daily));csv(root/'ATTRIBUTION_DAILY.csv',pd.concat(attributes,ignore_index=True));csv(root/'DRIFT_DIAGNOSTIC.csv',pd.concat(drifts,ignore_index=True))
    trace=pd.concat(traces,ignore_index=True)
    for col in ['private_account','supplied_account','outer_previous_weights','expert_target','expert_smoothed']:trace[col]=trace[col].map(json.dumps)
    csv(root/'ACCOUNT_TRACE.csv',trace);csv(root/'PARITY.csv',pd.DataFrame(parities));csv(root/'LOG_MANIFEST.csv',pd.DataFrame(manifest))
    comparisons=[(m,'Fixed50_50') for m in [*BASES[1:],*STATIC,*['Feedback_'+n for n in BASES]]]+[('MetaCap0.15','Constant15')]+[('Feedback_'+n,n) for n in BASES[1:]]
    summarize(root,records,all_logs,comparisons);verify_hashes(lock['protected'])
    write(root/'COMPLETE.json',dict(status='PASS_WITH_LIMITATIONS',seconds=time.perf_counter()-started,finished_at=o.now(),git_sha=sha,logs=len(manifest),parity_checks=len(parities),historical=o.core.preserve(),protected_files=len(lock['protected']),independent_test='BLOCKED',lockbox_2025='CLOSED'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--lock',required=True,type=Path);a=p.parse_args();diagnostic(a.output,a.lock)
