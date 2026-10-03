"""Options exploratory experiment with explicit assumed availability (never vendor PIT)."""
import copy
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import pandas as pd
import torch
from training.repair import experiment as core
from training.repair.data import core_panel, build_options, RAW, parse_raw
from training.v1.data import FoldScaler
from training.v1.environment import CausalPortfolioEnv
from training.v1.accounting import ledger_frame, ledger_metrics
from training.v1.ensemble import evaluate_ensemble
from training.v1.local_data import sha256
from training.v1.seeds import seed_everything
from training.v1.statistics import METRICS, paired_bootstrap

SEEDS=[11,22,33,44,55]
ALGORITHMS={'DQN':'DQN','AC':'AC_TD','SAC':'SAC','OptionsDQN':'DQN','OptionsPPO':'AC_PPO'}
OPTIONS=['Options_SPY_PutCallRatio_Z20','Options_SPY_ATM_PutCallRatio_Z20','Options_SPY_IVSkew_Z20']
ENV={**core.ENV,'max_weight_delta':.05}
CONFIG={**copy.deepcopy(core.CONFIG),'name':'OPTIONS_ASSUMED_STRICT_20261003',
 'label':'EXPLORATORY_ASSUMED_AVAILABILITY_NOT_HISTORICAL_PIT',
 'models':list(ALGORITHMS),'environment':ENV,'teacher_epochs':0,
 'smoothing':'clip each delta; apply decreases; scale positive increments only to remaining risky capacity',
 'inner_hedge':'DISABLED; excluded historical stress composites, not a historical reproduction',
 'outer_options':dict(enabled=True,cap=.15,max_weight_delta=.05,temperature=1.,window=20,
 score='annualized Sharpe - 1.5 abs(MDD) - .35 mean turnover; prior rows only',
 warmup='fewer than 5 observations: equal scores, beta .15',mdd='cumprod window without initial unit equity'),
 'options_policy':dict(vendor_delivery='UNKNOWN',completion='quote session 23:00 America/New_York ASSUMED',
 eligibility='next observed SPY session 00:00; strictly previous-session quotes',
 decision='23:30 America/New_York',execution='following SPY close event; wall clock UNKNOWN',
 stale='maximum 7 calendar days since latest contributing quote',missing='backward carry only; fail internal gaps',
 extra='exclude non-SPY quote days BEFORE 20-observation rolling statistics',
 revision='retrieval vintage, not PIT revision archive'),
 'ppo':dict(epochs=4,minibatch=128,clip=.2,gae_lambda=.95,entropy=.001,value_coef=.5),
 'ac_action':dict(categorical=True,logits='unmodified categorical logits; stored agent cash/temperature fields inactive for discrete act'),
 'ensemble_weights':dict(fixed_ac=.5,options_ppo=.5), 'fresh_fits':25}
CONFIG.pop('ppo_software_only')

def dump(path,value):core.dump(path,value)
def now():return datetime.now(timezone.utc).isoformat()
def wall(dates,hour,minute=0):
    # Add clock hours BEFORE localization: DST does not move the declared wall clock.
    return (pd.DatetimeIndex(dates)+pd.Timedelta(hours=hour,minutes=minute)).tz_localize('America/New_York').tz_convert('UTC')

def align_assumed(daily,calendar,decisions):
    calendar=pd.DatetimeIndex(calendar);decisions=pd.DatetimeIndex(decisions)
    if calendar.has_duplicates or not calendar.is_monotonic_increasing:raise ValueError('Invalid calendar')
    if daily.index.has_duplicates or not daily.index.is_monotonic_increasing:raise ValueError('Invalid quote dates')
    extra=daily.index.difference(calendar);missing=calendar.difference(daily.index)
    d=daily.loc[daily.index.intersection(calendar)].copy()
    for col in ['SPY_PutCallRatio','SPY_ATM_PutCallRatio','SPY_IVSkew']:
        x=d[col];d['Options_'+col+'_Z20']=(x-x.rolling(20).mean())/(x.rolling(20).std()+1e-8)
    positions=calendar.get_indexer(d.index);has_next=positions+1<len(calendar)
    d=d.loc[has_next].copy();positions=positions[has_next]
    d['quote_session']=d.index
    d['aggregate_complete_at_assumed']=wall(d.index,23)
    if (pd.to_datetime(d.quote_time_max,utc=True)>d.aggregate_complete_at_assumed).any():raise ValueError('Quote after assumed completion')
    d['available_at_assumed']=wall(calendar[positions+1],0)
    d['rolling_dependency_start']=pd.Series(d.index,index=d.index).shift(19)
    left=pd.DataFrame({'session':decisions,'decision_time':wall(decisions,23,30)})
    right=d[['quote_session','quote_time_min','quote_time_max','aggregate_complete_at_assumed',
             'available_at_assumed','rolling_dependency_start',*OPTIONS]].sort_values('available_at_assumed')
    joined=pd.merge_asof(left,right,left_on='decision_time',right_on='available_at_assumed',direction='backward')
    stale=(joined.session-joined.quote_session)>pd.Timedelta(days=7)
    joined.loc[stale,OPTIONS]=np.nan
    known=joined.quote_session.notna()
    if not (joined.loc[known,'quote_session']<joined.loc[known,'session']).all():raise ValueError('Same-session quote')
    if not (joined.loc[known,'available_at_assumed']<=joined.loc[known,'decision_time']).all():raise ValueError('Future release')
    joined['availability_evidence']='ASSUMPTION_NOT_VENDOR_RECEIPT'
    return joined.set_index('session'),dict(missing=[str(x.date()) for x in missing],extra=[str(x.date()) for x in extra])

class StrictDeltaEnv(CausalPortfolioEnv):
    """Preserve both the allocation cap AND each asset's absolute delta bound."""
    def _smooth_target_weights(self,target_weights):
        previous=np.asarray(self.weights,dtype=np.float64)
        delta=np.clip(np.asarray(target_weights,dtype=np.float64)-previous,-self.max_weight_delta,self.max_weight_delta)
        decreased=previous+np.minimum(delta,0.)
        increases=np.maximum(delta,0.)
        capacity=max(0.,self.max_total_allocation-float(decreased.sum()))
        if increases.sum()>capacity:increases*=capacity/float(increases.sum())
        result=decreased+increases
        if (result< -1e-12).any() or result.sum()>self.max_total_allocation+1e-12 or (abs(result-previous)>self.max_weight_delta+1e-12).any():raise ValueError('Smoothing constraints violated')
        return result


def environment(panel,start,end,seed,run_id,model='DQN'):
    f=panel.iloc[max(0,panel.index.get_loc(pd.Timestamp(start))-30):panel.index.get_loc(pd.Timestamp(end))+1].copy()
    features=panel.attrs['core_features']+(OPTIONS if model.startswith('Options') else [])
    f.attrs=dict(feature_cols=features,asset_cols=['Close_SPY','Close_SH','Close_TLT'])
    return StrictDeltaEnv(f,score_start=start,score_end=end,seed=seed,fold=0,run_id=run_id,**ENV)

def prepare(root,software_receipt):
    root=Path(root)
    if root.exists():raise FileExistsError(root)
    sha=core.clean_sha();gate=json.loads(Path(software_receipt).read_text())
    if gate['exit_code'] or gate['git_sha']!=sha:raise ValueError('Same-SHA software gate required')
    protected=core.preserve();panel,sources=core_panel();base=list(panel.attrs['feature_cols'])
    rawpath=RAW/'yahoo/SPY/response.json'
    calendar=parse_raw('yahoo','SPY',rawpath.read_bytes()).loc['2015-01-01':'2022-12-29'].index
    source=Path('data/external/spy_eod_total.csv');source_hash=sha256(source)
    daily=build_options(source)
    aligned,calendar_audit=align_assumed(daily,calendar,panel.index)
    panel[OPTIONS]=aligned[OPTIONS]
    finite=np.isfinite(panel[base+OPTIONS]).all(axis=1)
    if not finite.any():raise ValueError('No common finite panel')
    first=np.flatnonzero(finite)[0]
    if not finite.iloc[first:].all():raise ValueError('Unresolved internal options gaps; stop before training')
    panel=panel.iloc[first:].copy();aligned=aligned.loc[panel.index]
    if panel.index.max()!=pd.Timestamp('2022-12-29'):raise ValueError('Unexpected coverage')
    root.mkdir(parents=True)
    panel.attrs=dict(core_features=base,feature_cols=base+OPTIONS,asset_cols=['Close_SPY','Close_SH','Close_TLT'])
    panel.to_parquet(root/'panel.parquet');daily.to_parquet(root/'quote_daily.parquet')
    aligned['execution_session']=pd.Series(panel.index,index=panel.index).shift(-1)
    aligned.to_csv(root/'TIMELINE.csv',index_label='session');dump(root/'CALENDAR_AUDIT.json',calendar_audit)
    splits=[panel.loc[:'2019-12-31'],panel.loc['2020-01-02':'2021-07-27'],panel.loc['2021-07-28':'2022-12-29']]
    if any(len(s)<31 for s in splits):raise ValueError('Insufficient common split')
    split={}
    for name,s in zip(['train','validation','test'],splits):split.update({name+'_start':str(s.index[0]),name+'_end':str(s.index[-1]),name+'_n':len(s)})
    dump(root/'SPLIT.json',split)
    scaler=FoldScaler().fit(splits[0][base+OPTIONS],splits[0].index[0],splits[0].index[-1],fold=0,run_id=CONFIG['name'])
    scaler.save(root/'SCALER.json')
    e=environment(panel,split['validation_start'],split['validation_end'],11,'schema')
    config={**CONFIG,'core_features':base,'features':base+OPTIONS,'asset_order':['SPY','SH','TLT'],
      'templates':[x.tolist() for x in e.portfolios],'state_shapes':{'base':[30,52],'options':[30,55]}}
    dump(root/'CONFIG.json',config)
    sources=[s for s in sources if s.get('symbol') in ['SPY','SH','TLT']]
    sources.append(dict(symbol='SPY_OPTIONS',path=str(source),sha256=source_hash,
      status='INCLUDED_ASSUMPTION_ONLY',vendor_delivery='UNKNOWN',feature_order=OPTIONS,
      availability=CONFIG['options_policy'],excluded='short interest, credit composites, options-derived equity OHLC'))
    dump(root/'SOURCES.json',sources)
    # Protect all old CORE48 run files as well as the 373 immutable historical paths.
    old=Path('artifacts/prospective_repair/core48_20260930')
    preserved={str(p):sha256(p) for p in old.rglob('*') if p.is_file()}
    dump(root/'CORE48_PRESERVATION.json',preserved)
    files=['CONFIG.json','SPLIT.json','SCALER.json','panel.parquet','quote_daily.parquet','TIMELINE.csv','CALENDAR_AUDIT.json','SOURCES.json','CORE48_PRESERVATION.json']
    manifest=dict(git_sha=sha,created_at=now(),files={n:sha256(root/n) for n in files},software_receipt=str(software_receipt),
      software_receipt_hash=sha256(software_receipt),historical_preservation=protected,lockbox_2025='CLOSED',scope=CONFIG['label'])
    dump(root/'MANIFEST.json',manifest)
    timeline=pd.read_csv(root/'TIMELINE.csv').set_index('session')
    if not pd.DatetimeIndex(timeline.index).equals(panel.index):raise ValueError('Timeline roundtrip mismatch')
    load(root)
    return split

def load(root):
    root=Path(root);m=json.loads((root/'MANIFEST.json').read_text())
    for n,h in m['files'].items():
        if sha256(root/n)!=h:raise ValueError('Frozen input changed: '+n)
    c=json.loads((root/'CONFIG.json').read_text());s=json.loads((root/'SPLIT.json').read_text())
    for k,v in CONFIG.items():
        if c[k]!=v:raise ValueError('Protocol configuration changed: '+k)
    
    if not (pd.Timestamp(s['train_end'])<pd.Timestamp(s['validation_start'])<=pd.Timestamp(s['validation_end'])<pd.Timestamp(s['test_start'])<=pd.Timestamp(s['test_end'])):raise ValueError('Split overlap')
    p=pd.read_parquet(root/'panel.parquet');scale=json.loads((root/'SCALER.json').read_text())
    if p.index.max()>=pd.Timestamp('2025-01-01') or not p.index.is_unique:raise ValueError('Invalid panel/lockbox')
    if pd.Timestamp(scale['fit_start'])!=pd.Timestamp(s['train_start']) or pd.Timestamp(scale['fit_end'])!=pd.Timestamp(s['train_end']) or scale['fit_row_count']!=s['train_n'] or scale['feature_names']!=c['features']:raise ValueError('Scaler split mismatch')
    p[c['features']]=(p[c['features']]-scale['mean'])/scale['scale'];p.attrs['core_features']=c['core_features']
    return p,c,s,m

@contextmanager
def fit_lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    f=path.open('a+b');f.seek(0)
    if os.name=='nt':
        import msvcrt
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:yield
    finally:f.close()

def atomic_save(path,value):
    temp=path.with_suffix('.tmp');torch.save(value,temp);os.replace(temp,path)

def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state())
def restore_rng(s):random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'])

def train(root,model,seed,pilot=False):
    root=Path(root);panel,cfg,split,m=load(root)
    if model not in ALGORITHMS or seed not in SEEDS:raise ValueError('Unknown fit')
    if core.clean_sha()!=m['git_sha']:raise ValueError('Source changed')
    key=root/('pilot' if pilot else 'fits')/f'{model}_seed{seed}'
    with fit_lock(key/'process.lock'):
        if (key/'COMPLETE.json').exists():return verify_fit(root,model,seed,pilot)
        torch.set_num_threads(1);seed_everything(seed);start=time.monotonic()
        tr=panel.loc[:split['train_end']];env=environment(tr,tr.index[30],tr.index[-1],seed,str(key),model)
        val=environment(panel,split['validation_start'],split['validation_end'],seed,str(key),model)
        algorithm=ALGORITHMS[model];agent=core.make_agent(env,algorithm)
        history=[];best_score=-np.inf;best_episode=0;prior_seconds=0.
        resume=key/'RESUME.pt'
        if resume.exists():
            state=torch.load(resume,weights_only=False,map_location='cpu')
            if state['manifest_hash']!=sha256(root/'MANIFEST.json'):raise ValueError('Resume identity mismatch')
            core.restore(agent,state['agent'])
            for n,v in state['attributes'].items():setattr(agent,n,v)
            restore_rng(state['rng']);history=state['history'];best_score=state['best_score'];best_episode=state['best_episode'];prior_seconds=state['seconds']
        dump(key/'IDENTITY.json',dict(model=model,algorithm=algorithm,seed=seed,git_sha=m['git_sha'],manifest_hash=sha256(root/'MANIFEST.json'),pilot=pilot))
        dump(key/'SPLIT.json',split);dump(key/'SCALER.json',json.loads((root/'SCALER.json').read_text()))
        for epoch in range(len(history),1 if pilot else cfg['episodes']):
            record=core.train_epoch(env,agent,algorithm)
            validation=None if pilot else ledger_metrics(core.evaluate(val,agent,algorithm))
            score=0. if pilot else validation['sharpe']
            if not np.isfinite(score):raise ValueError('Nonfinite validation')
            if score>best_score:
                best_score=score;best_episode=epoch+1
                checkpoint=dict(state=core.snapshot(agent),model=model,seed=seed,epoch=best_episode,manifest_hash=sha256(root/'MANIFEST.json'))
                atomic_save(key/f'BEST_epoch{epoch+1:02d}.pt',checkpoint)
            history.append(dict(epoch=epoch+1,validation=validation,**record))
            elapsed=prior_seconds+time.monotonic()-start
            # Only operational resume file is replaced; selected checkpoints/epoch receipts are immutable.
            attributes={n:getattr(agent,n) for n in ['memory','epsilon','learn_step'] if hasattr(agent,n)}
            atomic_save(resume,dict(agent=core.snapshot(agent),attributes=attributes,rng=rng_state(),history=history,
              best_score=best_score,best_episode=best_episode,seconds=elapsed,manifest_hash=sha256(root/'MANIFEST.json')))
            dump(key/f'EPOCH_{epoch+1:02d}.json',dict(epoch=epoch+1,elapsed_seconds=elapsed,steps=record['steps'],best_epoch=best_episode))
            print(f'{model} seed{seed} epoch{epoch+1} elapsed={elapsed:.1f}',flush=True)
        checkpoint=key/f'BEST_epoch{best_episode:02d}.pt'
        dump(key/'COMPLETE.json',dict(model=model,seed=seed,history=history,best_epoch=best_episode,
          checkpoint=str(checkpoint),checkpoint_hash=sha256(checkpoint),manifest_hash=sha256(root/'MANIFEST.json'),
          seconds=prior_seconds+time.monotonic()-start,finished_at=now(),pilot=pilot))
        return verify_fit(root,model,seed,pilot)

def verify_fit(root,model,seed,pilot=False):
    root=Path(root);key=root/('pilot' if pilot else 'fits')/f'{model}_seed{seed}'
    r=json.loads((key/'COMPLETE.json').read_text())
    if r['model']!=model or r['seed']!=seed or r['pilot']!=pilot or r['manifest_hash']!=sha256(root/'MANIFEST.json'):raise ValueError('Fit identity mismatch')
    if sha256(r['checkpoint'])!=r['checkpoint_hash']:raise ValueError('Checkpoint modified')
    if len(r['history'])!=(1 if pilot else CONFIG['episodes']):raise ValueError('Incomplete epochs')
    if not pilot:
        best=int(np.argmax([h['validation']['sharpe'] for h in r['history']]))+1
        if best!=r['best_epoch']:raise ValueError('Validation checkpoint selection mismatch')
    return r

def lock(root):
    root=Path(root);load(root)
    refs=[verify_fit(root,m,s) for s in SEEDS for m in ALGORITHMS]
    receipt=dict(fits=[{k:r[k] for k in ['model','seed','checkpoint','checkpoint_hash','best_epoch']} for r in refs],
      manifest_hash=sha256(root/'MANIFEST.json'),locked_at=now(),scope=CONFIG['label'])
    path=root/'EVALUATION_LOCK.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old['fits']!=receipt['fits'] or old['manifest_hash']!=receipt['manifest_hash']:raise ValueError('Lock changed')
        return old
    dump(path,receipt);return receipt

def overlay(env,base,options):
    if not base.date.equals(options.date) or not base.decision_cutoff.equals(options.decision_cutoff):raise ValueError('Calendar mismatch')
    for log in [base,options]:
        if not log.seed.eq(env.seed_value).all():raise ValueError('Mixed seed')
    returns=pd.DataFrame({'Baseline':base.net_return,'Options':options.net_return})
    turnover=pd.DataFrame({'Baseline':base.turnover,'Options':options.turnover});env.reset()
    for i in range(len(base)):
        beta=core.options_beta(returns,turnover,i)
        env.step((1-beta)*np.asarray(base.iloc[i].executed_weights)+beta*np.asarray(options.iloc[i].executed_weights))
        env.rows[-1].update(outer_beta=beta,score_history_end=None if i==0 else str(base.date.iloc[i-1]))
    return ledger_frame(env.rows)

def streams(root,seed):
    panel,cfg,s,m=load(root);logs={}
    for model,algorithm in ALGORITHMS.items():
        r=verify_fit(root,model,seed);checkpoint=torch.load(r['checkpoint'],map_location='cpu',weights_only=False)
        if checkpoint['manifest_hash']!=sha256(Path(root)/'MANIFEST.json') or checkpoint['seed']!=seed or checkpoint['model']!=model:raise ValueError('Checkpoint lineage')
        env=environment(panel,s['test_start'],s['test_end'],seed,r['checkpoint'],model)
        agent=core.make_agent(env,algorithm);core.restore(agent,checkpoint['state']);log=core.evaluate(env,agent,algorithm)
        log.attrs['expert_provenance']=dict(expert_fit_end=s['train_end'],selection_end=s['validation_end'],**{k:ENV[k] for k in ['transaction_cost','max_total_allocation','max_weight_delta']})
        logs[model]=log
    for name,a,b in [('Fixed50_50','AC','DQN'),('OptionsEnsemble','OptionsPPO','OptionsDQN')]:
        env=environment(panel,s['test_start'],s['test_end'],seed,name)
        logs[name]=evaluate_ensemble(env,logs[a],logs[b],adaptive=False)
    env=environment(panel,s['test_start'],s['test_end'],seed,'MetaOptions')
    logs['MetaOptions']=overlay(env,logs['Fixed50_50'],logs['OptionsEnsemble'])
    return logs

def evaluate_all(root):
    root=Path(root);receipt=lock(root);panel,cfg,split,m=load(root)
    if core.clean_sha()!=m['git_sha']:raise ValueError('Evaluation source mismatch')
    output=root/'evaluation';output.mkdir(exist_ok=True)
    opened=output/'OPEN_RECEIPT.json'
    if not opened.exists():dump(opened,dict(opened_at=now(),lock_hash=sha256(root/'EVALUATION_LOCK.json'),scope=cfg['label'],lockbox_2025='CLOSED'))
    if json.loads(opened.read_text())['lock_hash']!=sha256(root/'EVALUATION_LOCK.json'):raise ValueError('Opening lock mismatch')
    torch.set_num_threads(1);records=[];all_logs={}
    timing=pd.read_csv(root/'TIMELINE.csv').set_index('session')
    for seed in SEEDS:
        logs=streams(root,seed)
        for model,log in logs.items():
            log['experiment']=cfg['name'];log['availability_evidence']='ASSUMPTION_NOT_VENDOR_RECEIPT'
            log['decision_time']=wall(pd.to_datetime(log.decision_cutoff),23,30)
            dates=pd.to_datetime(log.decision_cutoff).dt.strftime('%Y-%m-%d')
            for field in ['quote_session','quote_time_max','available_at_assumed','aggregate_complete_at_assumed']:
                log[field]=timing.reindex(dates)[field].to_numpy()
            log['execution_time']='OBSERVED_SESSION_CLOSE_EVENT_WALL_CLOCK_UNKNOWN'
            path=output/f'{model}_seed{seed}_trades.csv'
            text=log.to_csv(index=False)
            from training.v1.local_data import write_once
            write_once(path,text)
            all_logs[(seed,model)]=log
            if model not in ['OptionsDQN','OptionsPPO']:records.append(dict(model=model,seed=seed,fold=0,common_sessions=len(log),**ledger_metrics(log)))
    result=pd.DataFrame(records)
    from training.v1.local_data import write_once
    write_once(output/'PER_SEED_RESULTS.csv',result.to_csv(index=False))
    summary=[]
    for model,g in result.groupby('model'):
        for metric in METRICS:summary.append(dict(model=model,metric=metric,mean=g[metric].mean(),sample_std=g[metric].std(ddof=1),seeds=5,common_sessions=len(log)))
    write_once(output/'SUMMARY_MEAN_STD.csv',pd.DataFrame(summary).to_csv(index=False))
    paired=[]
    for seed in SEEDS:
        g=result.loc[result.seed==seed].set_index('model')
        paired.append(dict(seed=seed,**{k:g.loc['MetaOptions',k]-g.loc['Fixed50_50',k] for k in METRICS}))
    write_once(output/'PAIRED_SEED_DIFFERENCES.csv',pd.DataFrame(paired).to_csv(index=False))
    provenance=dict(dataset_manifest_hash=sha256(root/'MANIFEST.json'),protocol_version='v1_causal',cost_mode='proportional_target_L1',test_start=split['test_start'],test_end=split['test_end'])
    ci=paired_bootstrap({(0,s):(all_logs[(s,'MetaOptions')],provenance) for s in SEEDS},
      {(0,s):(all_logs[(s,'Fixed50_50')],provenance) for s in SEEDS},**cfg['bootstrap'])
    ci['block_length']=20;ci['scope']='conditional fitted policies; shared previously inspected market path; no selection correction'
    write_once(output/'PAIRED_DAY_BOOTSTRAP.csv',ci.to_csv(index=False))
    if not (output/'COMPLETE.json').exists():dump(output/'COMPLETE.json',dict(finished_at=now(),rows=30,expert_fits=25,logs=40,files={p.name:sha256(p) for p in output.iterdir() if p.is_file()}))
    return result

def verify(root):
    root=Path(root);receipt=lock(root);panel,cfg,split,m=load(root);torch.set_num_threads(1)
    output=root/'evaluation';completed=json.loads((output/'COMPLETE.json').read_text())
    for name,h in completed['files'].items():
        if sha256(output/name)!=h:raise ValueError('Evaluation output modified')
    opened=json.loads((output/'OPEN_RECEIPT.json').read_text())
    if pd.Timestamp(opened['opened_at'])<pd.Timestamp(receipt['locked_at']):raise ValueError('Early evaluation')
    results=pd.read_csv(output/'PER_SEED_RESULTS.csv');manifest=[]
    for seed in SEEDS:
        for name,replay in streams(root,seed).items():
            p=output/f'{name}_seed{seed}_trades.csv';saved=pd.read_csv(p,float_precision='round_trip')
            previous=np.stack(replay.previous_weights);executed=np.stack(replay.executed_weights)
            assert abs(executed-previous).max()<=.05+1e-12
            assert (executed>=0).all() and (executed.sum(axis=1)<=.7+1e-12).all()
            assert pd.DatetimeIndex(saved.date).equals(panel.loc[split['test_start']:split['test_end']].index)
            for col in ['net_return','next_value','turnover','cost_dollars']:
                np.testing.assert_allclose(saved[col],replay[col],rtol=1e-12,atol=1e-10)
            if 'action_index' in replay:np.testing.assert_array_equal(saved.action_index,replay.action_index)
            if name not in ['OptionsDQN','OptionsPPO']:
                row=results.loc[(results.seed==seed)&(results.model==name)].iloc[0]
                for metric,value in ledger_metrics(saved).items():assert np.isclose(row[metric],value,rtol=1e-10,atol=1e-10)
            assert (pd.to_datetime(saved.quote_session)<pd.to_datetime(saved.decision_cutoff)).all()
            assert (pd.to_datetime(saved.available_at_assumed,utc=True)<=pd.to_datetime(saved.decision_time,utc=True)).all()
            manifest.append(dict(model=name,seed=seed,path=str(p),sha256=sha256(p),sessions=len(saved)))
    for row in pd.read_csv(output/'SUMMARY_MEAN_STD.csv').itertuples():
        values=results.loc[results.model==row.model,row.metric]
        assert len(values)==5 and np.isclose(row.sample_std,values.std(ddof=1)) and np.isclose(row.mean,values.mean())
    for p,h in json.loads((root/'CORE48_PRESERVATION.json').read_text()).items():
        if sha256(p)!=h:raise ValueError('CORE48 modified: '+p)
    pd.DataFrame(manifest).to_csv(root/'TRADE_LOG_MANIFEST.csv',index=False)
    lineage=[verify_fit(root,model,seed) for seed in SEEDS for model in ALGORITHMS]
    pd.DataFrame([{k:v for k,v in r.items() if k!='history'} for r in lineage]).to_csv(root/'FIT_LINEAGE.csv',index=False)
    path=root/'VERIFICATION.json'
    if not path.exists():dump(path,dict(status='PASS',checked_at=now(),git_sha=core.clean_sha(),checkpoint_replays=25,log_replays=40,
      result_rows=30,common_sessions=split['test_n'],historical_preservation=core.preserve(),core48_preserved=True,lockbox_2025='CLOSED'))
    return json.loads(path.read_text())
