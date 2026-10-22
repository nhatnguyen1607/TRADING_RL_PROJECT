"""One next-session decision-clock sensitivity; frozen information and close fills."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import options_sf_e2e as e
from training.repair.options_outer_notrade import factory_for
from training.repair.options_marginal_sleeve import verify_book
from training.repair.options_sf_e2e_verify import load as load_log
from training.repair.options_self_financing import export
from training.repair.shared_bootstrap import paired_many
from training.v1.statistics import METRICS

DOC=Path('docs/research/options_timing_sensitivity_20261022')
OLD=Path('artifacts/options_sf_train_20261010')
NAME='MetaCap0.15_NextSession0935'
EXPERTS=['DQN','AC','OptionsDQN','OptionsPPO']
CONFIG=dict(name=NAME,seeds=[11,22,33,44,55],folds=e.d.FOLDS,
    decision='next observed session 09:35 America/New_York',
    equity_availability='next observed session 09:30 ASSUMED',
    information='freeze same previous-close snapshot; do not advance options vintage',
    execution='same next-session close as incumbent; exact historical close clock UNKNOWN',
    max_quote_age_calendar_days=7,missing='known-age backward carry only; unknown or >7 days => BLOCKED; no day deletion',
    fee=.001,risky_cap=.70,delta=.05,outer_cap=.15,window=20,min_history=5,
    bootstrap=dict(block_lengths=[10,20,40],samples=2000,seed=11),
    scope='DEVELOPMENT/EXPLORATORY; ASSUMED_AVAILABILITY; INDEPENDENT_TEST_BLOCKED',
    candidate_count=1,train_new_only_if_input_contract_changes=True)


def digest(path):
    s=str(path).replace('\\','/').lower()
    if ('2025' in s and not s.endswith('receipt.json')) or ('lockbox' in s and not s.endswith('.py')):
        raise ValueError('Closed payload')
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def put(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,default=str)
def table(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    pd.DataFrame(rows).to_csv(p,index=False)
def wall(day,h,m=0):return (pd.Timestamp(day)+pd.Timedelta(hours=h,minutes=m)).tz_localize('America/New_York').tz_convert('UTC')


def schedule(calendar,cutoff,clock,delayed):
    cutoff=pd.Timestamp(cutoff);position=calendar.get_loc(cutoff)
    if position+1>=len(calendar):raise ValueError('No executable next session')
    execution=calendar[position+1]
    e.validate_clock(clock,cutoff)
    # Keep the original batch, never choose a fresher options batch on decision day.
    quote=pd.Timestamp(clock['quote_session'])
    decision=wall(execution,9,35) if delayed else wall(cutoff,23,30)
    available=wall(execution,9,30) if delayed else wall(cutoff,23)
    eligibility_day=pd.Timestamp(clock['available_at_assumed']).tz_convert('America/New_York').tz_localize(None).normalize()
    option_available=wall(eligibility_day,9,30) if delayed else pd.Timestamp(clock['available_at_assumed'])
    if pd.isna(quote) or (execution-quote).days>7:raise ValueError('Unknown/stale quote at actual decision session')
    if available>decision:raise ValueError('Feature not available')
    if option_available>decision or pd.Timestamp(clock['quote_time_max'])>option_available:raise ValueError('Options not available')
    if delayed and cutoff>=decision.tz_convert('America/New_York').tz_localize(None).normalize():raise ValueError('Same-session EOD input')
    return dict(decision_time=str(decision),equity_available_at_assumed=str(available),
        feature_cutoff=str(cutoff),execution_date=str(execution),quote_age_days=int((execution-quote).days),
        option_available_at_assumed=str(option_available),
        timing_status='ASSUMED_AVAILABILITY',decision_account_mark='last observed close, not current intraday NAV')


def frozen_values(panel,features,cutoff,window=30):
    i=panel.index.get_loc(pd.Timestamp(cutoff))
    if i+1<window:raise ValueError('Insufficient state history')
    return panel.iloc[i+1-window:i+1][features].to_numpy(dtype=np.float32)


def inputs():
    cfg=read(OLD/'CONFIG_LOCK.json')['config'];split=read(OLD/'SPLIT.json');sc=read(OLD/'SCALER.json')
    panel=pd.read_parquet(OLD/'panel.parquet')
    assert panel.index.max()<pd.Timestamp('2025-01-01')
    train=panel.loc[split['train_start']:split['train_end'],cfg['features']]
    assert len(train)==sc['fit_row_count']==split['train_n'] and sc['feature_names']==cfg['features']
    np.testing.assert_allclose(train.mean().to_numpy(),sc['mean'],atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(train.std(ddof=0).to_numpy(),sc['scale'],atol=1e-12,rtol=1e-12)
    panel[cfg['features']]=(panel[cfg['features']]-sc['mean'])/sc['scale'];panel.attrs['core_features']=cfg['core_features']
    timeline=pd.read_csv(OLD/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    return panel,timeline,cfg,split,sc


def prepare():
    started=time.perf_counter();panel,timeline,cfg,split,sc=inputs()
    old=pd.read_csv('docs/research/options_independent_eligibility_20261021/evidence_complete/PROTECTED_BEFORE_AFTER.csv')
    protected=dict(zip(old.path,old.after_sha256))
    protected.update(read('docs/research/options_independent_eligibility_20261021/HANDOFF_HASHES.json'))
    for p,h in protected.items():assert digest(p)==h,p
    registry=read(OLD/'REGISTRY_LOCK.json');assert len(registry['fits'])==25
    assert registry['identity']==digest(OLD/'CONFIG_LOCK.json')
    for r in registry['fits']:assert digest(r['checkpoint'])==r['checkpoint_hash']
    clocks=[]
    for cutoff in panel.index[:-1]:clocks.append(schedule(panel.index,cutoff,timeline.loc[cutoff],True))
    table(DOC/'TIMING_PREFLIGHT.csv',clocks)
    features=[]
    for feature in cfg['features']:
        features.append(dict(feature=feature,observation='quote-session EOD plus trailing20 eligible quotes' if feature.startswith('Options_') else 'current EOD OHLCV plus trailing/expanding past values',
            availability='UNKNOWN actual vendor; modeled previous quote batch eligibility' if feature.startswith('Options_') else 'UNKNOWN actual vendor; ASSUMED next session09:30',
            decision='next observed session09:35',state_end='previous observed equity session',
            code='training/repair/options_assumed.py:52' if feature.startswith('Options_') else 'training/v1/data.py:118;utils/data_loader.py:calculate_technical_indicators',
            checkpoint_compatibility='IDENTICAL_VALUES_ORDER_SCALER_L30; clock is not a model input'))
    table(DOC/'FEATURE_TIMING.csv',features)
    for name,source in [('SPLIT.json',split),('SCALER.json',sc),('CHECKPOINT_LINEAGE.json',registry)]:put(DOC/name,source)
    sourcefiles=[Path(__file__),DOC/'PROTOCOL.md',Path('tests/repair/test_timing_sensitivity.py')]
    sourcefiles += [p for root in ['training','agents','envs','utils'] for p in Path(root).rglob('*.py') if '__pycache__' not in p.parts]
    paths=[OLD/n for n in ['panel.parquet','TIMELINE.csv','SCALER.json','CONFIG_LOCK.json','SPLIT.json','REGISTRY_LOCK.json']]
    put(DOC/'CONFIG_LOCK.json',dict(config=CONFIG,locked_at=e.d.o.now(),parent_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source={str(p):digest(p) for p in sourcefiles},inputs={str(p):digest(p) for p in paths},protected=protected,
        compatibility='PASS_IDENTICAL_INPUT_CONTRACT_NO_RETRAIN',preflight_seconds=time.perf_counter()-started,
        days_deleted=0,max_actual_decision_quote_age=max(x['quote_age_days'] for x in clocks)))
    put(DOC/'PREFLIGHT.json',dict(status='PASS',features=len(features),timeline_decisions=len(clocks),checkpoint_identities=25,
        scaler='TRAIN_ONLY_VERIFIED',new_training_required=False,calendar_changed=False,unknown_age_actions='BLOCKED_BEFORE_POLICY'))


def rollout(panel,timeline,fold,seed,factory,delayed):
    e.d.o.seed_everything(seed)
    envs={m:e.d.o.environment(panel,fold['start'],fold['end'],seed,'timing',m) for m in EXPERTS}
    agents={m:factory(m,envs[m],seed) for m in EXPERTS}
    books={m:e.Book() for m in [*EXPERTS,'Fixed50_50','OptionsEnsemble','MetaCap0.15']}
    first=envs['DQN'];n=first.end_index-first.start_cutoff
    for i in range(n):
        cutoff=first.dates[first.start_cutoff+i];execution=first.dates[first.start_cutoff+i+1]
        clock=timeline.loc[cutoff];timing=schedule(panel.index,cutoff,clock,delayed)
        assert timing['execution_date']==str(execution)
        p0=panel.loc[cutoff,['Close_SPY','Close_SH','Close_TLT']].to_numpy(float)
        target={};raw={};meta={}
        for m,env in envs.items():
            account,value=books[m].account(p0);env.current_step=env.start_cutoff+i;env.cash_weight=account[0];env.weights=account[1:]
            state=env._get_obs();action=e.d.act(agents[m],m,state)
            np.testing.assert_array_equal(state[:,:-4],frozen_values(panel,env.feature_cols,cutoff))
            raw[m]=env.portfolios[action].astype(float);target[m]=books[m].smooth(raw[m],p0)
            meta[m]=dict(action_index=action,state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),decision_account=account.tolist())
        raw['Fixed50_50']=.5*target['AC']+.5*target['DQN'];raw['OptionsEnsemble']=.5*target['OptionsPPO']+.5*target['OptionsDQN']
        for m in ['Fixed50_50','OptionsEnsemble']:target[m]=books[m].smooth(raw[m],p0)
        score=e.scores(books['Fixed50_50'],books['OptionsEnsemble']);beta=score['beta_after_cap']
        for b in books.values():
            if b.rows and pd.Timestamp(b.rows[-1]['date'])>cutoff:raise ValueError('Future score')
        raw['MetaCap0.15']=(1-beta)*target['Fixed50_50']+beta*target['OptionsEnsemble']
        target['MetaCap0.15']=books['MetaCap0.15'].smooth(raw['MetaCap0.15'],p0)
        # No execution-session prices read until all states, actions, scores and targets are fixed.
        p1=panel.loc[execution,['Close_SPY','Close_SH','Close_TLT']].to_numpy(float)
        for m,b in books.items():
            fields=dict(date=str(execution),decision_cutoff=str(cutoff),fold=fold['fold'],seed=seed,
                terminal_order_cancelled=i==n-1,raw_proposal=raw[m].tolist(),**timing,**meta.get(m,{}))
            fields.update({k:str(clock[k]) for k in ['quote_session','quote_time_min','quote_time_max','available_at_assumed']})
            if m not in EXPERTS:fields.update(beta=beta if m=='MetaCap0.15' else 1. if m=='OptionsEnsemble' else 0.,**score)
            b.execute(target[m],p0,p1,fields)
    return {m:e.d.o.ledger_frame(b.rows) for m,b in books.items()}


def run(output):
    started=time.perf_counter();torch.set_num_threads(1);lock=read(DOC/'CONFIG_LOCK.json');assert lock['config']==CONFIG
    for group in ['source','inputs','protected']:
        for p,h in lock[group].items():assert digest(p)==h,p
    sha=e.d.o.core.clean_sha();put(output/'OPEN.json',dict(git_sha=sha,opened_at=e.d.o.now(),lock_sha256=digest(DOC/'CONFIG_LOCK.json')))
    panel,timeline,cfg,_,_=inputs();factory=factory_for(read(OLD/'REGISTRY_LOCK.json'))
    logs={};records=[];parity=[];manifest=[]
    for fold in CONFIG['folds']:
        for seed in CONFIG['seeds']:
            base=rollout(panel,timeline,fold,seed,factory,False);new=rollout(panel,timeline,fold,seed,factory,True)
            for m in new:
                verify_book(new[m]);verify_book(base[m])
                for col in ['next_value','cost_dollars','turnover','target_weights','units_after']+(['state_sha256','action_index'] if m in EXPERTS else ['beta']):
                    np.testing.assert_array_equal(np.asarray(new[m][col].tolist()),np.asarray(base[m][col].tolist()))
                # Old logs are read only AFTER fresh inference, for regression verification.
                historical=load_log(OLD/'evaluation/development/logs'/f'fold{fold["fold"]}_{m}_seed{seed}.csv')
                for col in ['next_value','cost_dollars','target_weights']:
                    np.testing.assert_array_equal(np.asarray(base[m][col].tolist()),np.asarray(historical[col].tolist()))
                for kind,log in [('original_requery',base[m]),('nextsession',new[m])]:
                    path=output/'logs'/f'{kind}_fold{fold["fold"]}_{m}_seed{seed}.csv';export(path,log)
                    manifest.append(dict(fold=fold['fold'],seed=seed,model=m,mode=kind,path=str(path),sha256=digest(path)))
                parity.append(dict(fold=fold['fold'],seed=seed,model=m,status='EXACT',wealth_delta=0.,cost_delta=0.,days_removed=0))
            group={'Fixed50_50':new['Fixed50_50'],'MetaCap0.15':base['MetaCap0.15'],NAME:new['MetaCap0.15']}
            for m,log in group.items():
                logs[(fold['fold'],seed,m)]=log
                records.append(dict(fold=fold['fold'],seed=seed,model=m,sessions=len(log),**e.d.o.ledger_metrics(log)))
            print('completed timing pair',fold['fold'],seed,flush=True)
    frame=pd.DataFrame(records);table(output/'PER_FOLD_SEED.csv',frame)
    per=frame.groupby(['model','seed'])[list(METRICS)].mean().reset_index();table(output/'PER_SEED.csv',per)
    summary=[]
    for scope,x in [('equal_fold',per),*[(str(f),g) for f,g in frame.groupby('fold')]]:
        for m,g in x.groupby('model'):
            for metric in METRICS:summary.append(dict(scope=scope,model=m,metric=metric,mean=g[metric].mean(),sample_sd=g[metric].std(ddof=1)))
    table(output/'SUMMARY.csv',summary)
    comparisons=[(NAME,'Fixed50_50'),(NAME,'MetaCap0.15')];paired=[]
    for a,b in comparisons:
        for fold in CONFIG['folds']:
            for seed in CONFIG['seeds']:
                x=e.d.o.ledger_metrics(logs[(fold['fold'],seed,a)]);y=e.d.o.ledger_metrics(logs[(fold['fold'],seed,b)])
                paired.append(dict(model=a,comparator=b,fold=fold['fold'],seed=seed,**{k:x[k]-y[k] for k in METRICS}))
    table(output/'PAIRED.csv',paired)
    ci=[]
    for scope,selected in [('equal_fold',logs),*[(str(f['fold']),{k:v for k,v in logs.items() if k[0]==f['fold']}) for f in CONFIG['folds']]]:
        x=paired_many(selected,comparisons,**CONFIG['bootstrap']);x['fold_scope']=scope;ci.append(x)
    table(output/'CI.csv',pd.concat(ci,ignore_index=True))
    adapted=frame.copy();adapted.loc[adapted.model==NAME,'model']=e.candidate.CONFIG['name']
    put(output/'COST_GATE.json',e.candidate.select(adapted))
    table(output/'PARITY.csv',parity);table(output/'LOG_MANIFEST.csv',manifest)
    protected=[]
    for p,h in lock['protected'].items():
        after=digest(p);assert h==after,p
        protected.append(dict(path=p,before_sha256=h,after_sha256=after,status='MATCH'))
    table(output/'PROTECTED_HASHES.csv',protected)
    put(output/'COMPLETE.json',dict(status='PASS_CLOCK_ONLY_EQUIVALENCE',scope=CONFIG['scope'],seeds=5,folds=2,
        policy_pairs=10,expert_retraining=0,days_removed=0,feature_values_shifted=False,
        difference_from_original='exact zero; this does not test an extra session of feature staleness',
        historical=e.d.o.core.preserve(),protected=len(protected),runtime_seconds=time.perf_counter()-started,
        vendor_delivery_revision='UNKNOWN',lockbox_2025='CLOSED',finished_at=e.d.o.now()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('--output',type=Path,default=DOC/'run')
    a=p.parse_args();prepare() if a.command=='prepare' else run(a.output)
