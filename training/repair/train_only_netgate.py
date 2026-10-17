"""TrainOnlyNetGate15: numerical gradients of the actual self-financing objective."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import options_marginal_sleeve as m

NAME='TrainOnlyNetGate15'
DOC=Path('docs/research/options_train_only_netgate_20261017')
ROOT=Path('artifacts/options_train_only_netgate_20261017/run_native_types')
LOCK=DOC/'CONFIG_LOCK_NATIVE_TYPES.json'
FEATURES=[*m.e.d.o.OPTIONS,'prior_options_minus_base_score']
CONFIG=dict(name=NAME,features=FEATURES,seeds=[11,22,33,44,55],folds=m.CONFIG['folds'],
    fit=dict(fold=-2,start='2015-05-13',end='2018-12-31'),
    validation=dict(fold=-1,start='2019-01-02',end='2019-12-31'),
    steps=20,learning_rate=.01,adam_betas=[.9,.999],adam_eps=1e-8,l2=.0001,
    finite_difference_h=.0001,init_sd=.01,beta_cap=.15,risky_cap=.7,delta=.05,fee=.001,
    objective='negative252*mean(log(net equity ratio))+L2(all5)',selection='max validation terminal net wealth, earliest exact tie, steps0..20',
    bootstrap=m.CONFIG['bootstrap'],scope='DEVELOPMENT/EXPLORATORY; INDEPENDENT_TEST_BLOCKED')


def feature_row(raw,clock,cut,base,opt):
    cut=pd.Timestamp(cut);m.e.validate_clock(clock,cut)
    if pd.Timestamp(clock['decision_time']) != cut.tz_localize('America/New_York')+pd.Timedelta(hours=23,minutes=30):
        raise ValueError('Decision timestamp mismatch')
    if len(base.rows)!=len(opt.rows):raise ValueError('Unpaired score histories')
    for a,b in zip(base.rows,opt.rows):
        if a['date']!=b['date'] or a['seed']!=b['seed'] or a['fold']!=b['fold']:raise ValueError('Score pairing')
        if pd.Timestamp(a['date'])>cut:raise ValueError('Future score observation')
    score=m.e.scores(base,opt)
    values=np.r_[raw.loc[cut,m.e.d.o.OPTIONS].to_numpy(float),score['score_gap']]
    if not np.isfinite(values).all():raise ValueError('Nonfinite gate feature')
    return values,score


def scaler_fit(stream):
    if any(pd.Timestamp(r['meta']['execution_date'])>pd.Timestamp(CONFIG['fit']['end']) for r in stream):
        raise ValueError('Gate scaler outside fit')
    x=np.array([r['x'] for r in stream]);mean=x.mean(axis=0);scale=x.std(axis=0)
    scale=np.where(scale==0,1.,scale)
    return dict(features=FEATURES,mean=mean.tolist(),scale=scale.tolist(),fit_count=len(x),
        fit_decision_start=stream[0]['meta']['decision_cutoff'],fit_decision_end=stream[-1]['meta']['decision_cutoff'],
        fit_execution_end=stream[-1]['meta']['execution_date'])


def initial(seed):return np.r_[np.random.default_rng(seed).normal(0,.01,4),0.]


def native(value):
    """Lossless JSON types; never serialize numpy bool/int as truthy strings."""
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:native(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [native(v) for v in value]
    return value


def beta(theta,x,scaler):
    if scaler['features']!=FEATURES:raise ValueError('Feature order')
    z=(np.asarray(x)-scaler['mean'])/scaler['scale'];logit=float(np.asarray(theta)[:4]@z+theta[4])
    if not np.isfinite(logit):raise ValueError('Nonfinite logit')
    sig=1/(1+np.exp(-logit)) if logit>=0 else np.exp(logit)/(1+np.exp(logit))
    return float(.15*sig)


def decision(book,bw,ow,p0,x,theta,scaler):
    b=beta(theta,x,scaler);raw=(1-b)*np.asarray(bw)+b*np.asarray(ow)
    return book.smooth(raw,p0),dict(beta=b,raw_proposal=raw.tolist(),gate_inputs=list(x),
        gate_standardized=((np.asarray(x)-scaler['mean'])/scaler['scale']).tolist(),decision_account=book.account(p0)[0].tolist())


def make_stream(result,raw,timeline):
    a=result['Fixed50_50'];b=result['OptionsEnsemble'];base=m.e.Book();opt=m.e.Book();stream=[]
    for key in ['date','decision_cutoff','seed','fold']:
        if not a[key].equals(b[key]):raise ValueError('Stream alignment')
    for i in range(len(a)):
        r=a.iloc[i];s=b.iloc[i];cut=pd.Timestamp(r.decision_cutoff)
        x,score=feature_row(raw,timeline.loc[cut],cut,base,opt)
        meta={k:r[k] for k in ['date','execution_date','decision_cutoff','seed','fold','terminal_order_cancelled',
            'quote_session','available_at_assumed','decision_time','quote_time_min','quote_time_max']}
        meta.update(score_history_count=len(base.rows),score_history_end=None if not base.rows else base.rows[-1]['date'],**score)
        stream.append(dict(x=x.tolist(),base=r.target_weights,options=s.target_weights,p0=r.previous_prices,p1=r.execution_prices,meta=meta))
        base.rows.append(r.to_dict());opt.rows.append(s.to_dict())
    return native(stream)


def replay(stream,theta,scaler,record=True):
    """Recompute candidate decisions, smoothing and drifted-fee units every call."""
    book=m.e.Book()
    for r in stream:
        target,info=decision(book,r['base'],r['options'],r['p0'],r['x'],theta,scaler)
        meta={**r['meta'],**info} if record else {'terminal_order_cancelled':r['meta']['terminal_order_cancelled']}
        # p1 is an outcome, only accessed after the decision is fixed.
        book.execute(target,r['p0'],r['p1'],meta)
    if record:return m.e.d.o.ledger_frame(book.rows)
    return float(book.rows[-1]['next_value'])


def objective(stream,theta,scaler):
    wealth=replay(stream,theta,scaler,False)
    return float(-252/len(stream)*np.log(wealth/10000)+CONFIG['l2']*np.square(theta).sum())


def gradient(stream,theta,scaler):
    h=CONFIG['finite_difference_h'];g=np.zeros(5)
    for j in range(5):
        plus=theta.copy();minus=theta.copy();plus[j]+=h;minus[j]-=h
        g[j]=(objective(stream,plus,scaler)-objective(stream,minus,scaler))/(2*h)
    if not np.isfinite(g).all():raise ValueError('Nonfinite gradient')
    return g


def joint(panel,raw,timeline,fold,seed,factory,theta,scaler):
    """Synchronous independent reference: re-query experts before EACH next close.

    Existing e.rollout has no outer callback. This thin orchestration reuses its
    Book/environment/action/score/transition primitives; parity against e.rollout
    is required. No old trace or cached proposal is read here.
    """
    m.e.d.o.seed_everything(seed)
    envs={k:m.e.d.o.environment(panel,fold['start'],fold['end'],seed,'train_netgate_joint',k) for k in m.e.EXPERTS}
    agents={k:factory(k,env,seed) for k,env in envs.items()}
    books={k:m.e.Book() for k in [*m.e.EXPERTS,*m.BASES,NAME]};first=envs['DQN'];n=first.end_index-first.start_cutoff
    for i in range(n):
        cut=first.dates[first.start_cutoff+i];date=first.dates[first.start_cutoff+i+1]
        p0=panel.loc[cut,['Close_SPY','Close_SH','Close_TLT']].to_numpy(float);clock=timeline.loc[cut]
        x,score=feature_row(raw,clock,cut,books['Fixed50_50'],books['OptionsEnsemble'])
        targets={};proposals={};extra={}
        for k,env in envs.items():
            account,value=books[k].account(p0);env.current_step=env.start_cutoff+i;env.cash_weight=account[0];env.weights=account[1:].copy()
            state=env._get_obs();action=m.e.d.act(agents[k],k,state)
            proposals[k]=env.portfolios[action].astype(float);targets[k]=books[k].smooth(proposals[k],p0)
            extra[k]=dict(action_index=action,decision_account=state[-1,-4:].tolist(),decision_equity=value)
        proposals['Fixed50_50']=.5*targets['AC']+.5*targets['DQN']
        proposals['OptionsEnsemble']=.5*targets['OptionsPPO']+.5*targets['OptionsDQN']
        for k in ['Fixed50_50','OptionsEnsemble']:targets[k]=books[k].smooth(proposals[k],p0)
        bw,ow=targets['Fixed50_50'],targets['OptionsEnsemble']
        for k,b in [('Fixed50_50',0.),('OptionsEnsemble',1.),('Constant15',.15),('MetaCap0.15',score['beta_after_cap'])]:
            if k in ['Constant15','MetaCap0.15']:
                proposals[k]=(1-b)*bw+b*ow;targets[k]=books[k].smooth(proposals[k],p0)
            extra[k]=dict(beta=b,**score)
        targets[NAME],extra[NAME]=decision(books[NAME],bw,ow,p0,x,theta,scaler)
        proposals[NAME]=np.asarray(extra[NAME]['raw_proposal'])
        count=len(books['Fixed50_50'].rows);end=None if not count else books['Fixed50_50'].rows[-1]['date']
        # All expert and outer plans precede the first access to next execution prices.
        p1=panel.loc[date,['Close_SPY','Close_SH','Close_TLT']].to_numpy(float)
        for k,book in books.items():
            meta=dict(date=str(date),execution_date=str(date),decision_cutoff=str(cut),fold=fold['fold'],seed=seed,
                terminal_order_cancelled=i==n-1,raw_proposal=proposals[k].tolist(),score_history_count=count,score_history_end=end)
            for col in ['quote_session','available_at_assumed','decision_time','quote_time_min','quote_time_max']:meta[col]=str(clock[col])
            meta.update(extra[k]);book.execute(targets[k],p0,p1,meta)
    return {k:m.e.d.o.ledger_frame(b.rows) for k,b in books.items()}


def parity(cached,joint_logs,reference):
    for k in [*m.e.EXPERTS,*m.BASES]:
        a=joint_logs[k];b=reference[k]
        for col in ['next_value','cost_dollars','target_weights','units_after']:
            np.testing.assert_array_equal(np.asarray(a[col].tolist()),np.asarray(b[col].tolist()))
        if k in m.e.EXPERTS:np.testing.assert_array_equal(a.action_index,b.action_index)
    y=joint_logs[NAME];errors={}
    for col,tol in [('next_value',1e-8),('cost_dollars',1e-8),('beta',1e-12),('target_weights',1e-12)]:
        delta=np.max(np.abs(np.asarray(cached[col].tolist())-np.asarray(y[col].tolist())))
        if delta>tol:raise ValueError('BLOCKED cached vs full '+col)
        errors[col+'_max_abs_difference']=float(delta)
    m.verify_book(y);m.verify_book(cached)
    return errors


def select(frame):
    f=frame.copy();f.loc[f.model==NAME,'model']=m.NAME
    return m.select(f)


def load_inputs():
    panel,cfg,split,lock=m.train.load(m.OLD)
    raw=pd.read_parquet(m.OLD/'panel.parquet')
    timeline=pd.read_csv(m.OLD/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    registry=json.loads((m.OLD/'REGISTRY_LOCK.json').read_text())
    return panel,raw,timeline,registry


def fit_seed(root,seed,panel,raw,timeline,registry,identity):
    started=time.perf_counter();out=root/f'fit_seed{seed}';factory=m.factory_for(registry)
    if (out/'COMPLETE.json').exists():
        result=json.loads((out/'COMPLETE.json').read_text());assert result['identity']==identity
        m.verify_hashes(result['outputs']);return result
    refs={};streams={}
    for label,fold in [('fit',CONFIG['fit']),('validation',CONFIG['validation'])]:
        refs[label]=m.e.rollout(panel,timeline,fold,seed,factory)
        streams[label]=make_stream(refs[label],raw,timeline)
        p=out/f'{label}_stream.json'
        if p.exists():assert json.loads(p.read_text())==streams[label]
        else:m.write(p,streams[label])
    scaler=scaler_fit(streams['fit']);sp=out/'SCALER.json'
    if sp.exists():assert json.loads(sp.read_text())==scaler
    else:m.write(sp,scaler)
    theta=torch.nn.Parameter(torch.tensor(initial(seed),dtype=torch.float64))
    opt=torch.optim.Adam([theta],lr=CONFIG['learning_rate'],betas=tuple(CONFIG['adam_betas']),eps=CONFIG['adam_eps'])
    completed=sorted(out.glob('step*.pt'));history=[];first=0
    if completed:
        state=torch.load(completed[-1],weights_only=False,map_location='cpu');assert state['identity']==identity and state['seed']==seed
        with torch.no_grad():theta.copy_(torch.tensor(state['theta'],dtype=torch.float64))
        opt.load_state_dict(state['optimizer']);history=state['history'];first=state['step']+1
    for step in range(first,CONFIG['steps']+1):
        step_start=time.perf_counter();g=np.zeros(5)
        if step:
            g=gradient(streams['fit'],theta.detach().numpy().copy(),scaler)
            opt.zero_grad();theta.grad=torch.tensor(g,dtype=torch.float64);opt.step()
        t=theta.detach().numpy().copy();loss=objective(streams['fit'],t,scaler)
        val=replay(streams['validation'],t,scaler);vm=m.e.d.o.ledger_metrics(val)
        history.append(dict(step=step,fit_objective=loss,gradient=g.tolist(),theta=t.tolist(),validation=vm,seconds=time.perf_counter()-step_start))
        path=out/f'step{step:02d}.pt'
        with path.open('xb') as f:torch.save(dict(identity=identity,seed=seed,step=step,theta=t.tolist(),optimizer=opt.state_dict(),history=history),f)
        print('gate fit',seed,step,'seconds',round(time.perf_counter()-step_start,2),flush=True)
    best=max(history,key=lambda r:r['validation']['final_wealth']);cp=out/f'step{best["step"]:02d}.pt';t=np.array(best['theta'])
    checks=[]
    for label,fold in [('fit',CONFIG['fit']),('validation',CONFIG['validation'])]:
        cached=replay(streams[label],t,scaler)
        actual=joint(panel,raw,timeline,fold,seed,factory,t,scaler)
        checks.append(dict(seed=seed,period=label,**parity(cached,actual,refs[label])))
        m.export(out/f'SELECTED_{label}.csv',actual[NAME])
        actions=[]
        for model in m.e.EXPERTS:
            for row in actual[model].to_dict('records'):actions.append(dict(model=model,date=row['date'],action=row['action_index'],account=row['decision_account']))
        m.csv(out/f'PRIVATE_ACTIONS_{label}.csv',pd.DataFrame(actions))
    m.csv(out/'PARITY.csv',pd.DataFrame(checks));m.write(out/'HISTORY.json',history)
    outputs={str(p):m.sha256(p) for p in out.iterdir() if p.is_file()}
    result=dict(seed=seed,identity=identity,checkpoint=str(cp),checkpoint_sha256=m.sha256(cp),best_step=best['step'],
        scaler=str(sp),scaler_sha256=m.sha256(sp),seconds=time.perf_counter()-started,outputs=outputs)
    m.write(out/'COMPLETE.json',result);return result


def summarize(root,logs,records):
    frame=pd.DataFrame(records);metrics=[*m.METRICS,'gross_dollar_pnl','turnover_sum','beta_mean']
    m.csv(root/'PER_FOLD_SEED.csv',frame)
    per=frame.groupby(['model','seed'])[metrics].mean().reset_index();m.csv(root/'PER_SEED.csv',per)
    summaries=[]
    for fold,subset in [('equal_fold',per),*[(str(f),frame[frame.fold==f]) for f in [0,1]]]:
        for model,g in subset.groupby('model'):
            for k in metrics:summaries.append(dict(fold=fold,model=model,metric=k,mean=g[k].mean(),sample_sd=g[k].std(ddof=1)))
    m.csv(root/'SUMMARY.csv',pd.DataFrame(summaries));pairs=[];index=frame.set_index(['fold','seed','model'])
    for b in m.BASES:
        for f in [0,1]:
            for s in CONFIG['seeds']:pairs.append(dict(model=NAME,comparator=b,fold=f,seed=s,**{k:index.loc[(f,s,NAME),k]-index.loc[(f,s,b),k] for k in metrics}))
    pairs=pd.DataFrame(pairs);m.csv(root/'PAIRED_FOLD_SEED.csv',pairs)
    m.csv(root/'PAIRED_PER_SEED.csv',pairs.groupby(['model','comparator','seed'])[metrics].mean().reset_index())
    cis=[];comparisons=[(NAME,b) for b in m.BASES]
    for label,subset in [('equal_fold',logs),*[(str(f),{k:v for k,v in logs.items() if k[0]==f}) for f in [0,1]]]:
        ci=m.paired_many(subset,comparisons,**CONFIG['bootstrap'])
        # Reuse gross-dollar bootstrap by name adapter only; identical samples/settings.
        adapted={(f,s,m.NAME if model==NAME else model):v for (f,s,model),v in subset.items()}
        extra=m.extra_ci(adapted,[(m.NAME,b) for b in m.BASES],**CONFIG['bootstrap']);extra['model']=NAME
        ci=pd.concat([ci,extra],ignore_index=True);ci['fold']=label;cis.append(ci)
    m.csv(root/'CI.csv',pd.concat(cis,ignore_index=True));return select(frame)


def run(root,lockpath):
    start=time.perf_counter();torch.set_num_threads(1);lock=json.loads(lockpath.read_text());assert lock['config']==CONFIG
    for key in ['source','protected','inputs']:m.verify_hashes(lock[key])
    sha=m.e.d.o.core.clean_sha();identity=m.sha256(lockpath)
    opened=root/'TRAIN_OPEN.json'
    if opened.exists():assert json.loads(opened.read_text())['identity']==identity
    else:m.write(opened,dict(identity=identity,git_sha=sha,opened_at=m.e.d.o.now()))
    panel,raw,timeline,registry=load_inputs()
    fits=[fit_seed(root,s,panel,raw,timeline,registry,identity) for s in CONFIG['seeds']]
    reg=root/'GATE_REGISTRY_LOCK.json'
    if reg.exists():assert json.loads(reg.read_text())['fits']==fits
    else:m.write(reg,dict(fits=fits,identity=identity,locked_at=m.e.d.o.now(),expert_registry_sha256=m.sha256(m.OLD/'REGISTRY_LOCK.json')))
    # No evaluation is opened until ALL seed fits, selected-path parity and registry lock pass.
    m.write(root/'EVALUATION_OPEN.json',dict(opened_at=m.e.d.o.now(),git_sha=sha,registry_sha256=m.sha256(reg),candidate_count=1))
    logs={};records=[];checks=[];manifest=[];factory=m.factory_for(registry)
    for fold in CONFIG['folds']:
        for seed in CONFIG['seeds']:
            fit=next(r for r in fits if r['seed']==seed)
            assert m.sha256(fit['checkpoint'])==fit['checkpoint_sha256']
            state=torch.load(fit['checkpoint'],weights_only=False,map_location='cpu');assert state['seed']==seed and state['identity']==identity
            sc=json.loads(Path(fit['scaler']).read_text());theta=np.array(state['theta'])
            # Exactly one fresh synchronous candidate evaluation; old logs are verification only.
            result=joint(panel,raw,timeline,fold,seed,factory,theta,sc)
            for model in m.BASES:
                prior=m.load(m.OLD/'evaluation/development/logs'/f'fold{fold["fold"]}_{model}_seed{seed}.csv')
                for col in ['next_value','cost_dollars','beta','target_weights','units_after']:
                    np.testing.assert_array_equal(np.asarray(prior[col].tolist()),np.asarray(result[model][col].tolist()))
            for model in [*m.BASES,NAME]:
                x=result[model];gross=m.verify_book(x);path=root/'logs'/f'fold{fold["fold"]}_{model}_seed{seed}.csv'
                m.export(path,x);m.verify_book(m.load(path));logs[(fold['fold'],seed,model)]=x
                records.append(dict(fold=fold['fold'],seed=seed,model=model,sessions=len(x),gross_dollar_pnl=float(gross.sum()),
                    turnover_sum=float(x.turnover.sum()),beta_mean=float(x.loc[~x.terminal_order_cancelled,'beta'].mean()),**m.e.d.o.ledger_metrics(x)))
                manifest.append(dict(fold=fold['fold'],seed=seed,model=model,path=str(path),sha256=m.sha256(path)))
            checks.append(dict(fold=fold['fold'],seed=seed,incumbents='EXACT_PASS',ledger='PASS',sessions=len(result[NAME])))
            print('evaluation complete',fold['fold'],seed,flush=True)
    verdict=summarize(root,logs,records)
    m.write(root/'COST_GATE.json',verdict);m.csv(root/'LOG_MANIFEST.csv',pd.DataFrame(manifest));m.csv(root/'EVALUATION_RECEIPT.csv',pd.DataFrame(checks))
    for key in ['source','protected','inputs']:m.verify_hashes(lock[key])
    m.write(root/'COMPLETE.json',dict(status=verdict['status'],gate=verdict,seconds=time.perf_counter()-start,finished_at=m.e.d.o.now(),
        git_sha=sha,gate_fits=5,expert_retraining=False,historical=m.e.d.o.core.preserve(),protected=len(lock['protected']),
        vendor_delivery_revision='UNKNOWN',independent_test='BLOCKED',lockbox_2025='CLOSED'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT);p.add_argument('--lock',type=Path,default=LOCK)
    a=p.parse_args();run(a.output,a.lock)
