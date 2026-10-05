"""Frozen-expert cap study. Historical diagnostics and reused-validation selection only."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from training.repair import options_assumed as o
from scripts.run_meta_ensemble import _adaptive_options_weight
from training.v1.accounting import ledger_frame, ledger_metrics
from training.v1.local_data import sha256
from training.v1.statistics import METRICS, paired_bootstrap

SOURCE = Path('artifacts/options_assumed_20261003/strict_run')
RULE = dict(caps=[.15,.30,.50], seeds=o.SEEDS, objective='highest equal-seed mean net Sharpe',
    eligibility='candidate mean Sharpe > incumbent; mean wealth and Sharpe >= Fixed; mean absolute MDD and dollar cost <= incumbent',
    tolerance=1e-12, tie='lower cap within tolerance', fallback=.15,
    split='validation only; already used for expert checkpoint selection',
    holdout='NO_INDEPENDENT_HOLDOUT: 2023 used in fold4_selection.json',
    bootstrap=dict(block_length=20,samples=2000,seed=11))

def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='') as f:
        f.write(json.dumps(value,indent=2,default=str) if not isinstance(value,str) else value)

def csv(path, frame):write(path,frame.to_csv(index=False))

def select(records):
    means=records.groupby('cap')[['sharpe','final_wealth','max_drawdown','transaction_cost']].mean()
    base=means.loc[.15];fixed=means.loc[0.];eps=RULE['tolerance'];eligible=[]
    for cap in [.30,.50]:
        r=means.loc[cap]
        if (r.sharpe>base.sharpe+eps and r.sharpe>=fixed.sharpe-eps
            and r.final_wealth>=fixed.final_wealth-eps and -r.max_drawdown<=-base.max_drawdown+eps
            and r.transaction_cost<=base.transaction_cost+eps):eligible.append(cap)
    if not eligible:return .15
    best=max(means.loc[c,'sharpe'] for c in eligible)
    return min(c for c in eligible if means.loc[c,'sharpe']>=best-eps)

def coordinate(env, a, b, cap=None):
    if not a.date.equals(b.date) or not a.decision_cutoff.equals(b.decision_cutoff):raise ValueError('Calendar mismatch')
    if not a.seed.eq(env.seed_value).all() or not b.seed.eq(env.seed_value).all():raise ValueError('Seed mismatch')
    expected=env.dates[env.start_cutoff+1:env.end_index+1]
    if not pd.DatetimeIndex(a.date).equals(expected):raise ValueError('Environment calendar mismatch')
    for log in [a,b]:
        ledger_metrics(log)
        if not np.allclose(log.cost_fraction,env.transaction_cost*log.turnover,atol=1e-15):raise ValueError('Fee mismatch')
    returns=pd.DataFrame(dict(Baseline=a.net_return,Options=b.net_return))
    turnovers=pd.DataFrame(dict(Baseline=a.turnover,Options=b.turnover));env.reset()
    for i in range(len(a)):
        beta=.5 if cap is None else _adaptive_options_weight(returns,turnovers,i,20,1.,0.,cap)
        env.step((1-beta)*np.asarray(a.iloc[i].executed_weights)+beta*np.asarray(b.iloc[i].executed_weights))
        env.rows[-1].update(outer_beta=beta,score_history_end=None if i==0 else str(a.date.iloc[i-1]))
    return ledger_frame(env.rows)

def constraints(log):
    previous=np.stack(log.previous_weights);executed=np.stack(log.executed_weights)
    assert np.max(abs(executed-previous))<=.05+1e-12
    assert executed.min()>=0 and executed.sum(axis=1).max()<=.7+1e-12
    ledger_metrics(log)

def protect():
    paths=set(p for p in SOURCE.rglob('*') if p.is_file())
    paths.update(Path(p) for p in json.loads((SOURCE/'CORE48_PRESERVATION.json').read_text()))
    # Original 373 baseline files are checked separately against their original manifest.
    return {str(p):sha256(p) for p in sorted(paths)}

def check_protected(hashes):
    for p,h in hashes.items():
        if sha256(p)!=h:raise ValueError('Protected artifact changed: '+p)
    return dict(files=len(hashes),historical=o.core.preserve(),status='PASS')

def coverage(root):
    """Bounded 2015-2023 data QA; never compute strategy returns for 2023."""
    started=time.perf_counter();sources=[];calendar=None
    for symbol in ['SPY','SH','TLT']:
        path=o.RAW/'yahoo'/symbol/'response.json';receipt=path.with_name('receipt.json')
        meta=json.loads(receipt.read_text());assert sha256(path)==meta['sha256']
        raw=o.parse_raw('yahoo',symbol,path.read_bytes()).loc['2015-01-01':'2023-12-29']
        assert not raw.index.has_duplicates and raw.index.is_monotonic_increasing
        assert np.isfinite(raw[['Open','High','Low','Close','Adj Close']]).all().all()
        if calendar is None:calendar=raw.index
        assert raw.index.equals(calendar)
        sources.append(dict(symbol=symbol,path=str(path),sha256=sha256(path),receipt_sha256=sha256(receipt),sessions_2023=len(raw.loc['2023'])))
    path=Path('data/external/spy_eod_total.csv')
    daily=o.build_options(path,end='2023-12-29')
    aligned,audit=o.align_assumed(daily,calendar,calendar[calendar.year==2023])
    csv(root/'2023_AVAILABILITY_QA.csv',aligned.reset_index())
    selection=Path('artifacts/upgrade_v1/metagate/configs/fold4_selection.json')
    old=json.loads(selection.read_text())
    write(root/'HOLDOUT_AUDIT.json',dict(status='NO_INDEPENDENT_HOLDOUT',audit_time=o.now(),seconds=time.perf_counter()-started,
        independence_evidence=dict(path=str(selection),sha256=sha256(selection),fold=old['fold'],variants=list(old['variants'])),
        sources=sources,options=dict(path=str(path),sha256=sha256(path),quote_dates_2023=len(daily.loc['2023']),
        quote_rows_2023=int(daily.loc['2023'].quote_count.sum()),vendor_delivery='UNKNOWN',vendor_revision='UNKNOWN',
        missing_2023=[d for d in audit['missing'] if d.startswith('2023')],extra_2023=[d for d in audit['extra'] if d.startswith('2023')],
        assumed_usable_decisions=int(np.isfinite(aligned[o.OPTIONS]).all(axis=1).sum()),decisions=len(aligned),
        maximum_quote_age_days=int((aligned.index.to_series()-aligned.quote_session).dt.days.max())),strategy_evaluations_2023=0,lockbox_2025='CLOSED'))

def diagnostic(root):
    started=time.perf_counter();torch.set_num_threads(1)
    panel,cfg,split,manifest=o.load(SOURCE);hashes=protect();write(root/'PROTECTED_HASHES.json',hashes)
    records=[];details=[];attribution=[];lineage=[]
    for seed in o.SEEDS:
        logs=o.streams(SOURCE,seed)
        for name,log in logs.items():
            saved=SOURCE/'evaluation'/f'{name}_seed{seed}_trades.csv'
            old=pd.read_csv(saved,float_precision='round_trip')
            for col in ['next_value','net_return','turnover','cost_dollars']:
                np.testing.assert_allclose(old[col],log[col],atol=1e-10,rtol=1e-12)
            if 'action_index' in log:np.testing.assert_array_equal(old.action_index,log.action_index)
            constraints(log)
            records.append(dict(seed=seed,model=name,**ledger_metrics(log),gross_compound_return=float(np.prod(1+log.gross_return)-1)))
            lineage.append(dict(seed=seed,kind='historical_log',model=name,path=str(saved),sha256=sha256(saved)))
        for model in o.ALGORITHMS:
            fit=o.verify_fit(SOURCE,model,seed)
            lineage.append(dict(seed=seed,kind='checkpoint',model=model,path=fit['checkpoint'],sha256=fit['checkpoint_hash']))
        meta,base,opt=(logs[k] for k in ['MetaOptions','Fixed50_50','OptionsEnsemble'])
        returns=pd.DataFrame(dict(Baseline=base.net_return,Options=opt.net_return))
        turns=pd.DataFrame(dict(Baseline=base.turnover,Options=opt.turnover))
        raw=[]
        for i,row in meta.iterrows():
            beta=float(row.outer_beta);target=(1-beta)*np.asarray(base.iloc[i].executed_weights)+beta*np.asarray(opt.iloc[i].executed_weights)
            raw.append(target);prev=np.asarray(row.previous_weights);delta=target-prev
            clipped=prev+np.clip(delta,-.05,.05)
            details.append(dict(seed=seed,date=row.date,beta=beta,uncapped_beta=_adaptive_options_weight(returns,turns,i,20,1.,0.,1.),
                warmup=i<5,cap_hit=beta>=.15-1e-12,delta_block=bool(np.any(abs(delta)>.05+1e-12)) if i<len(meta)-1 else False,
                risky_capacity_block=bool(clipped.sum()>.7+1e-12) if i<len(meta)-1 else False,
                risky_at_cap=bool(np.sum(row.executed_weights)>=.7-1e-12),terminal_cancel=i==len(meta)-1))
        prices=panel[['Close_SPY','Close_SH','Close_TLT']]
        asset_returns=prices.loc[pd.DatetimeIndex(meta.date)].to_numpy()/prices.loc[pd.DatetimeIndex(meta.decision_cutoff)].to_numpy()-1
        prior_raw=np.vstack([np.zeros(3),np.asarray(raw)[:-1]])
        dilution=np.sum((prior_raw-np.stack(opt.previous_weights))*asset_returns,axis=1)
        smoothing=np.sum((np.stack(meta.previous_weights)-prior_raw)*asset_returns,axis=1)
        gap=meta.gross_return.to_numpy()-opt.gross_return.to_numpy()
        np.testing.assert_allclose(dilution+smoothing,gap,atol=1e-12)
        loggap=np.log1p(meta.gross_return)-np.log1p(opt.gross_return)
        scale=np.divide(loggap,gap,out=1/(1+opt.gross_return.to_numpy()),where=abs(gap)>1e-14)
        mix=float(np.sum(scale*dilution));smooth=float(np.sum(scale*smoothing))
        cost=float(np.sum(np.log1p(-meta.cost_fraction)-np.log1p(-opt.cost_fraction)))
        total=float(np.log(meta.next_value.iloc[-1]/opt.next_value.iloc[-1]))
        np.testing.assert_allclose(mix+smooth+cost,total,atol=1e-11)
        attribution.append(dict(seed=seed,mixing_log_growth=mix,smoothing_log_growth=smooth,cost_log_growth=cost,total_log_ratio=total))
        print('diagnostic replay seed',seed,flush=True)
    csv(root/'HISTORICAL_PER_SEED.csv',pd.DataFrame(records));csv(root/'BETA_CONSTRAINT_DAILY.csv',pd.DataFrame(details))
    csv(root/'LOG_GROWTH_ATTRIBUTION.csv',pd.DataFrame(attribution));csv(root/'CHECKPOINT_TRADE_MANIFEST.csv',pd.DataFrame(lineage))
    write(root/'DIAGNOSTIC_RECEIPT.json',dict(seconds=time.perf_counter()-started,finished_at=o.now(),preservation=check_protected(hashes),checkpoint_replays=25,log_replays=40))

def validation(root,prereg):
    started=time.perf_counter();torch.set_num_threads(1);sha=o.core.clean_sha()
    lock=json.loads(prereg.read_text())
    if lock['rule']!=RULE:raise ValueError('Preregistration mismatch')
    for p,h in lock['frozen'].items():
        if sha256(p)!=h:raise ValueError('Frozen input changed: '+p)
    write(root/'VALIDATION_OPEN_RECEIPT.json',dict(opened_at=o.now(),git_sha=sha,preregistration_sha256=sha256(prereg),scope='REUSED_VALIDATION_NOT_HOLDOUT'))
    panel,cfg,s,m=o.load(SOURCE);records=[];all_logs={};files=[]
    for seed in o.SEEDS:
        logs={}
        for model,algorithm in o.ALGORITHMS.items():
            fit=o.verify_fit(SOURCE,model,seed);cp=torch.load(fit['checkpoint'],map_location='cpu',weights_only=False)
            if cp['seed']!=seed or cp['model']!=model or cp['manifest_hash']!=sha256(SOURCE/'MANIFEST.json'):raise ValueError('Checkpoint mismatch')
            env=o.environment(panel,s['validation_start'],s['validation_end'],seed,'cap_validation',model)
            agent=o.core.make_agent(env,algorithm);o.core.restore(agent,cp['state']);logs[model]=o.core.evaluate(env,agent,algorithm)
            # Independent second deterministic pass from the same selected checkpoint.
            replay=o.core.evaluate(env,agent,algorithm)
            np.testing.assert_array_equal(logs[model].action_index,replay.action_index)
            np.testing.assert_allclose(logs[model].next_value,replay.next_value,rtol=0,atol=0)
        def env():return o.environment(panel,s['validation_start'],s['validation_end'],seed,'cap_validation')
        logs['Fixed50_50']=coordinate(env(),logs['AC'],logs['DQN'])
        logs['OptionsEnsemble']=coordinate(env(),logs['OptionsPPO'],logs['OptionsDQN'])
        for cap in RULE['caps']:logs[f'MetaCap{cap:.2f}']=coordinate(env(),logs['Fixed50_50'],logs['OptionsEnsemble'],cap)
        for name,log in logs.items():
            constraints(log);path=root/'validation'/f'{name}_seed{seed}_trades.csv';csv(path,log)
            loaded=pd.read_csv(path,float_precision='round_trip')
            for column in ['next_value','net_return','turnover','cost_dollars']:
                np.testing.assert_array_equal(loaded[column],log[column])
            files.append(dict(seed=seed,model=name,path=str(path),sha256=sha256(path),sessions=len(log)))
            all_logs[(seed,name)]=log
            cap=float(name[7:]) if name.startswith('MetaCap') else 0. if name=='Fixed50_50' else np.nan
            records.append(dict(seed=seed,model=name,cap=cap,**ledger_metrics(log)))
        print('validation seed',seed,flush=True)
    results=pd.DataFrame(records);csv(root/'VALIDATION_PER_SEED.csv',results)
    chosen=select(results.dropna(subset=['cap']))
    write(root/'SELECTION.json',dict(selected_cap=chosen,selected_at=o.now(),rule=RULE,scope='VALIDATION_ONLY_NO_INDEPENDENT_HOLDOUT'))
    summary=[dict(model=name,metric=metric,mean=g[metric].mean(),sample_std=g[metric].std(ddof=1)) for name,g in results.groupby('model') for metric in METRICS]
    csv(root/'SUMMARY_MEAN_STD.csv',pd.DataFrame(summary));csv(root/'VALIDATION_TRADE_MANIFEST.csv',pd.DataFrame(files))
    paired=[];cis=[]
    provenance=dict(dataset_manifest_hash=sha256(SOURCE/'MANIFEST.json'),protocol_version='v1_causal',cost_mode='proportional_target_L1',test_start=s['validation_start'],test_end=s['validation_end'])
    for cap in RULE['caps']:
        name=f'MetaCap{cap:.2f}'
        for comparator in ['Fixed50_50','MetaCap0.15']:
            if name==comparator:continue
            for seed in o.SEEDS:
                a=ledger_metrics(all_logs[(seed,name)]);b=ledger_metrics(all_logs[(seed,comparator)])
                paired.append(dict(seed=seed,model=name,comparator=comparator,**{metric:a[metric]-b[metric] for metric in METRICS}))
            ci=paired_bootstrap({(0,seed):(all_logs[(seed,name)],provenance) for seed in o.SEEDS},
                {(0,seed):(all_logs[(seed,comparator)],provenance) for seed in o.SEEDS},**RULE['bootstrap'])
            ci['model']=name;ci['comparator']=comparator;ci['scope']='reused validation; conditional fitted policies; no selection correction';cis.append(ci)
    csv(root/'PAIRED_SEED_DIFFERENCES.csv',pd.DataFrame(paired));csv(root/'PAIRED_DAY_BOOTSTRAP.csv',pd.concat(cis,ignore_index=True))
    hashes=json.loads((root/'PROTECTED_HASHES.json').read_text())
    write(root/'VALIDATION_RECEIPT.json',dict(seconds=time.perf_counter()-started,finished_at=o.now(),git_sha=sha,preservation=check_protected(hashes),expert_replays=50,train_calls=0,holdout_evaluations=0))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['diagnostic','coverage','validation']);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--preregistration',type=Path)
    args=parser.parse_args()
    if args.phase=='diagnostic':diagnostic(args.output)
    elif args.phase=='coverage':coverage(args.output)
    else:validation(args.output,args.preregistration)
