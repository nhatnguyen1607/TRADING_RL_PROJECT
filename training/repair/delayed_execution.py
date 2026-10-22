"""Fresh chronological next-close fills, including executable final-session orders."""
import argparse,json,time,hashlib,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import timing_sensitivity as t

DOC=Path('docs/research/options_delayed_execution_20261022')
CONFIG=dict(seeds=[11,22,33,44,55],folds=t.CONFIG['folds'],fee=.001,cap=.70,delta=.05,
    outer_cap=.15,score_window=20,signal='previous observed session EOD',decision='signal session23:30 NY',
    fill='next observed session CLOSE using that session price',terminal='fill all executable orders; final signal pending outside fold, no liquidation',
    models=['Fixed50_50','MetaCap0.15'],bootstrap=t.CONFIG['bootstrap'],
    scope='DEVELOPMENT/EXPLORATORY; ASSUMED_AVAILABILITY',candidate_count=1)


def plans(panel,timeline,cutoff,envs,agents,books):
    clock=timeline.loc[cutoff];t.e.validate_clock(clock,cutoff)
    p0=panel.loc[cutoff,['Close_SPY','Close_SH','Close_TLT']].to_numpy(float)
    targets={};extra={}
    for m,env in envs.items():
        account,value=books[m].account(p0);env.current_step=env.dates.get_loc(cutoff)
        env.cash_weight=account[0];env.weights=account[1:]
        state=env._get_obs()
        np.testing.assert_array_equal(state[:,:-4],t.frozen_values(panel,env.feature_cols,cutoff))
        action=t.e.d.act(agents[m],m,state)
        targets[m]=books[m].smooth(env.portfolios[action].astype(float),p0)
        extra[m]=dict(action_index=action,decision_account=account.tolist(),state_sha256=hashlib.sha256(state.tobytes()).hexdigest())
    targets['Fixed50_50']=books['Fixed50_50'].smooth(.5*targets['DQN']+.5*targets['AC'],p0)
    targets['OptionsEnsemble']=books['OptionsEnsemble'].smooth(.5*targets['OptionsDQN']+.5*targets['OptionsPPO'],p0)
    for book in books.values():
        if book.rows and pd.Timestamp(book.rows[-1]['date'])>cutoff:raise ValueError('Future score')
    score=t.e.scores(books['Fixed50_50'],books['OptionsEnsemble']);beta=score['beta_after_cap']
    targets['MetaCap0.15']=books['MetaCap0.15'].smooth((1-beta)*targets['Fixed50_50']+beta*targets['OptionsEnsemble'],p0)
    for m,b in [('Fixed50_50',0.),('OptionsEnsemble',1.),('MetaCap0.15',beta)]:extra[m]=dict(beta=b,**score)
    return p0,targets,extra


def rollout(panel,timeline,fold,seed,factory):
    t.e.d.o.seed_everything(seed)
    envs={m:t.e.d.o.environment(panel,fold['start'],fold['end'],seed,'delayed_execution',m) for m in t.EXPERTS}
    agents={m:factory(m,envs[m],seed) for m in t.EXPERTS}
    books={m:t.e.Book() for m in [*t.EXPERTS,'Fixed50_50','OptionsEnsemble','MetaCap0.15']}
    env=envs['DQN'];pending=[]
    for pos in range(env.start_cutoff,env.end_index+1):
        cutoff=env.dates[pos]
        # Complete every decision before reading any fill-session price.
        p0,targets,extra=plans(panel,timeline,cutoff,envs,agents,books)
        common=dict(signal_date=str(cutoff),decision_date=str(cutoff),decision_time=str(t.wall(cutoff,23,30)),
            feature_asof=str(cutoff),options_feature_asof=str(timeline.loc[cutoff,'quote_session']),
            decision_cutoff=str(cutoff),fold=fold['fold'],seed=seed)
        if pos==env.end_index:
            for m in books:
                pending.append(dict(model=m,**common,fill_date=None,fill_price_date=None,
                    target_weights=targets[m].tolist(),status='UNFILLED_NO_NEXT_SESSION_IN_FOLD',fee=0.,**extra[m]))
            break
        execution=env.dates[pos+1]
        if (execution-pd.Timestamp(timeline.loc[cutoff,'quote_session'])).days>7:raise ValueError('Stale at fill')
        p1=panel.loc[execution,['Close_SPY','Close_SH','Close_TLT']].to_numpy(float)
        for m,book in books.items():
            book.execute(targets[m],p0,p1,dict(**common,**extra[m],date=str(execution),execution_date=str(execution),
                fill_date=str(execution),fill_price_date=str(execution),terminal_order_cancelled=False,status='FILLED',
                quote_session=str(timeline.loc[cutoff,'quote_session']),available_at_assumed=str(timeline.loc[cutoff,'available_at_assumed'])))
    return {m:t.e.d.o.ledger_frame(b.rows) for m,b in books.items()},pending


def verify(log,panel):
    dates=pd.to_datetime(log.fill_date);cut=pd.to_datetime(log.signal_date)
    assert (dates>cut).all() and (log.fill_date==log.fill_price_date).all() and (log.signal_date==log.feature_asof).all()
    np.testing.assert_array_equal(np.stack(log.execution_prices),panel.loc[dates,['Close_SPY','Close_SH','Close_TLT']].to_numpy(float))
    q0=np.stack(log.units_before);q1=np.stack(log.units_after);p1=np.stack(log.execution_prices);p0=np.stack(log.previous_prices)
    trade=np.stack(log.trade_dollars)
    np.testing.assert_allclose(trade,(q1-q0)*p1,atol=1e-9)
    np.testing.assert_allclose(log.cost_dollars,.001*abs(trade).sum(axis=1),atol=1e-9)
    np.testing.assert_allclose(log.cash_after,log.cash_before-trade.sum(axis=1)-log.cost_dollars,atol=1e-9)
    np.testing.assert_allclose(log.next_value,log.cash_after+(q1*p1).sum(axis=1),atol=1e-9)
    np.testing.assert_allclose(log.next_value-log.previous_value,(q0*(p1-p0)).sum(axis=1)-log.cost_dollars,atol=1e-8)
    np.testing.assert_array_equal(q1[:-1],q0[1:]);np.testing.assert_array_equal(log.cash_after.iloc[:-1],log.cash_before.iloc[1:])
    assert not log.terminal_order_cancelled.any()
    assert np.stack(log.target_weights).sum(axis=1).max()<=.7+1e-12
    assert abs(np.stack(log.target_weights)-np.stack(log.previous_weights)).max()<=.05+1e-12


def prepare():
    panel,timeline,_,split,_=t.inputs()
    for cutoff in panel.index[:-1]:t.schedule(panel.index,cutoff,timeline.loc[cutoff],False)
    prior=t.read(t.DOC/'CONFIG_LOCK.json')
    protected={**prior['protected'],**t.read(t.DOC/'OUTPUT_HASHES.json')}
    for p,h in protected.items():assert t.digest(p)==h,p
    registry=t.read(t.OLD/'REGISTRY_LOCK.json');assert len(registry['fits'])==25
    for r in registry['fits']:assert t.digest(r['checkpoint'])==r['checkpoint_hash']
    source={**prior['source'],str(Path(__file__)):t.digest(__file__)}
    for p in [DOC/'PROTOCOL.md',Path('tests/repair/test_delayed_execution.py')]:source[str(p)]=t.digest(p)
    t.put(DOC/'CONFIG_LOCK.json',dict(config=CONFIG,source=source,inputs=prior['inputs'],protected=protected,
        checkpoint_lineage=registry,split=split,locked_at=t.e.d.o.now(),preflight='PASS',scaler='TRAIN_ONLY_VERIFIED',
        compatibility='same feature/account/template inputs; final executable order no longer cancelled'))


def run(out):
    started=time.perf_counter();torch.set_num_threads(1);lock=t.read(DOC/'CONFIG_LOCK.json');assert lock['config']==CONFIG
    for group in ['source','inputs','protected']:
        for p,h in lock[group].items():assert t.digest(p)==h,p
    sha=t.e.d.o.core.clean_sha();t.put(out/'OPEN.json',dict(git_sha=sha,lock_sha256=t.digest(DOC/'CONFIG_LOCK.json'),opened_at=t.e.d.o.now()))
    panel,timeline,*_=t.inputs();factory=t.factory_for(lock['checkpoint_lineage'])
    logs={};records=[];pending=[];manifest=[];checks=[]
    for fold in CONFIG['folds']:
        for seed in CONFIG['seeds']:
            group,waiting=rollout(panel,timeline,fold,seed,factory);pending.extend(waiting)
            for m,x in group.items():
                verify(x,panel);path=out/'logs'/f'fold{fold["fold"]}_{m}_seed{seed}.csv';t.export(path,x)
                saved=t.load_log(path);verify(saved,panel)
                manifest.append(dict(model=m,seed=seed,fold=fold['fold'],path=str(path),sha256=t.digest(path)))
                checks.append(dict(model=m,seed=seed,fold=fold['fold'],status='PASS_FILL_PRICES_ACCOUNTING_CLOCKS'))
                if m in CONFIG['models']:
                    logs[(fold['fold'],seed,m)]=x;records.append(dict(model=m,seed=seed,fold=fold['fold'],sessions=len(x),**t.e.d.o.ledger_metrics(x)))
            print('delayed execution completed',fold['fold'],seed,flush=True)
    frame=pd.DataFrame(records);t.table(out/'PER_FOLD_SEED.csv',frame)
    per=frame.groupby(['model','seed'])[list(t.METRICS)].mean().reset_index();t.table(out/'PER_SEED.csv',per)
    summary=[]
    for scope,x in [('equal_fold',per),*[(str(f),g) for f,g in frame.groupby('fold')]]:
        for m,g in x.groupby('model'):
            for k in t.METRICS:summary.append(dict(scope=scope,model=m,metric=k,mean=g[k].mean(),sample_sd=g[k].std(ddof=1)))
    t.table(out/'SUMMARY.csv',summary)
    pairs=[]
    for (f,s),g in frame.groupby(['fold','seed']):
        g=g.set_index('model');pairs.append(dict(fold=f,seed=s,**{k:g.loc['MetaCap0.15',k]-g.loc['Fixed50_50',k] for k in t.METRICS}))
    t.table(out/'PAIRED.csv',pairs)
    cis=[]
    for scope,selected in [('equal_fold',logs),*[(str(f['fold']),{k:v for k,v in logs.items() if k[0]==f['fold']}) for f in CONFIG['folds']]]:
        c=t.paired_many(selected,[('MetaCap0.15','Fixed50_50')],**CONFIG['bootstrap']);c['fold_scope']=scope;cis.append(c)
    t.table(out/'CI.csv',pd.concat(cis,ignore_index=True));t.table(out/'UNFILLED_ORDERS.csv',pending)
    t.table(out/'LOG_MANIFEST.csv',manifest);t.table(out/'VERIFICATION.csv',checks)
    hashes=[]
    for p,h in lock['protected'].items():
        after=t.digest(p);assert after==h,p;hashes.append(dict(path=p,before_sha256=h,after_sha256=after,status='MATCH'))
    t.table(out/'PROTECTED_HASHES.csv',hashes)
    t.put(out/'COMPLETE.json',dict(status='PASS',runtime_seconds=time.perf_counter()-started,seeds=5,folds=2,logs=len(manifest),
        pending_orders=len(pending),scope=CONFIG['scope'],historical=t.e.d.o.core.preserve(),protected=len(hashes),
        vendor_delivery_revision='UNKNOWN',lockbox_2025='CLOSED',expert_retraining=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('--output',type=Path,default=DOC/'run')
    a=p.parse_args();prepare() if a.command=='prepare' else run(a.output)
