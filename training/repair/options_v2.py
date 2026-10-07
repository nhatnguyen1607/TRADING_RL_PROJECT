"""New cost-aware Fixed/Options gate; retrospective development only by default."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import options_assumed as o
from training.repair.options_cap_study import SOURCE, coordinate, constraints, write, csv
from training.v1.local_data import sha256
from training.v1.statistics import METRICS, paired_bootstrap

PARENT=Path('docs/research/options_cap_validation_20261005')
CONFIG=dict(name='META_OPTIONS_V2_COST_PREVIEW',seeds=o.SEEDS,horizons=[5,20],
    window=60,min_history=20,risk_aversion=5.,beta_grid=[i/20 for i in range(21)],
    folds=[dict(fold=0,start='2020-01-02',end='2020-06-30'),dict(fold=1,start='2020-07-01',end='2020-12-31')],
    train_end='2019-12-31',expert_selection_end='2021-07-27',
    scope='RETROSPECTIVE_DEVELOPMENT_REUSED_CHECKPOINT_SELECTION_NOT_OOF',
    eligibility='each fold mean wealth > Fixed and Sharpe >= Fixed and absolute MDD <= Fixed; equal-fold mean dollar cost <= Fixed',
    objective='maximum equal-fold equal-seed mean net Sharpe among eligible; tolerance 1e-12; tie smaller horizon',
    failure='NO_CANDIDATE; no expanded grid or further evaluation',bootstrap=dict(block_length=20,samples=2000,seed=11),
    accounting=o.ENV,availability=o.CONFIG['options_policy'],independent_test='BLOCKED_UNLESS_NEW_AUDITED_DATA_AND_SEPARATE_LOCK')

def choose(env,base_weights,option_weights,past_gross,horizon,previous_beta):
    """Only prior observed gross returns and decision-known target/held weights."""
    past=np.asarray(past_gross,dtype=float)[-CONFIG['window']:]
    if len(past)<CONFIG['min_history']:
        beta=0.;target=np.asarray(base_weights)
        fee=env.transaction_cost*np.abs(env._smooth_target_weights(target)-env.weights).sum()
        return beta,dict(predicted_cost_fraction=float(fee),utility=0.,warmup=True)
    if past.ndim!=2 or past.shape[1]!=2 or not np.isfinite(past).all():raise ValueError('Invalid history')
    records=[]
    for beta in CONFIG['beta_grid']:
        target=(1-beta)*np.asarray(base_weights)+beta*np.asarray(option_weights)
        fee=env.transaction_cost*np.abs(env._smooth_target_weights(target)-env.weights).sum()
        mixed=(1-beta)*past[:,0]+beta*past[:,1]
        utility=horizon*(mixed.mean()-.5*CONFIG['risk_aversion']*mixed.var(ddof=1))+np.log1p(-fee)
        records.append((float(utility),beta,float(fee)))
    best=max(x[0] for x in records)
    finalists=[x for x in records if x[0]>=best-1e-12]
    value,beta,fee=min(finalists,key=lambda x:(abs(x[1]-previous_beta),x[1]))
    return beta,dict(predicted_cost_fraction=fee,utility=value,warmup=False)

def gate(env,base,options,horizon):
    if horizon not in CONFIG['horizons']:raise ValueError('Unregistered horizon')
    expected=env.dates[env.start_cutoff+1:env.end_index+1]
    for log in [base,options]:
        if not log.seed.eq(env.seed_value).all() or not pd.DatetimeIndex(log.date).equals(expected):raise ValueError('Seed/calendar mismatch')
        o.ledger_metrics(log)
    if not base.decision_cutoff.equals(options.decision_cutoff):raise ValueError('Cutoff mismatch')
    history=np.c_[base.gross_return,options.gross_return];env.reset();previous_beta=0.
    for i in range(len(base)):
        bw=np.asarray(base.iloc[i].executed_weights);ow=np.asarray(options.iloc[i].executed_weights)
        terminal=i==len(base)-1
        beta,info=choose(env,bw,ow,history[:i],horizon,previous_beta)
        if terminal:beta=previous_beta;info['predicted_cost_fraction']=0.;info['utility']=0.
        same_beta_target=(1-previous_beta)*bw+previous_beta*ow
        same_beta_fee=env.transaction_cost*np.abs(env._smooth_target_weights(same_beta_target)-env.weights).sum()
        target=(1-beta)*bw+beta*ow;before=env.weights.copy()
        env.step(target);row=env.rows[-1]
        if not np.isclose(info['predicted_cost_fraction'],row['cost_fraction'],atol=1e-15,rtol=0):raise ValueError('Cost preview mismatch')
        direction=ow-bw;denom=float(direction@direction)
        projected=float((np.asarray(row['executed_weights'])-bw)@direction/denom) if denom>1e-20 else np.nan
        residual=float(np.linalg.norm(np.asarray(row['executed_weights'])-((1-projected)*bw+projected*ow))) if denom>1e-20 else 0.
        row.update(beta=beta,previous_beta=previous_beta,horizon=horizon,**info,
            incremental_gate_cost_fraction=row['cost_fraction']-(0. if terminal else same_beta_fee),
            incremental_gate_cost_dollars=row['previous_value']*(1+row['gross_return'])*(row['cost_fraction']-(0. if terminal else same_beta_fee)),
            beta_projection=projected,projection_residual=residual,delta_block=bool(np.any(abs(target-before)>.05+1e-12)) and not terminal,
            risky_capacity_block=bool((before+np.clip(target-before,-.05,.05)).sum()>.7+1e-12) and not terminal,
            score_history_end=None if i==0 else str(base.date.iloc[i-1]))
        previous_beta=beta
    result=o.ledger_frame(env.rows);constraints(result);return result

def select(results):
    means=results.groupby(['model','fold'])[list(METRICS)].mean();eligible=[];audit=[]
    for h in CONFIG['horizons']:
        model=f'V2_H{h}';checks=[]
        for fold in [0,1]:
            a=means.loc[(model,fold)];b=means.loc[('Fixed50_50',fold)]
            checks.append(a.final_wealth>b.final_wealth+1e-12 and a.sharpe>=b.sharpe-1e-12 and a.max_drawdown>=b.max_drawdown-1e-12)
        costs=means.loc[model].transaction_cost.mean()<=means.loc['Fixed50_50'].transaction_cost.mean()+1e-12
        ok=bool(all(checks) and costs);score=float(means.loc[model].sharpe.mean())
        audit.append(dict(model=model,fold0_guard=bool(checks[0]),fold1_guard=bool(checks[1]),cost_guard=bool(costs),eligible=ok,score=score))
        if ok:eligible.append((score,h))
    chosen=None if not eligible else min(h for score,h in eligible if score>=max(x[0] for x in eligible)-1e-12)
    return chosen,audit

def verify_hashes(mapping):
    for p,h in mapping.items():
        if sha256(p)!=h:raise ValueError('Changed frozen artifact: '+p)

def save_log(path,log,timeline):
    log=log.copy();clocks=timeline.loc[pd.DatetimeIndex(log.decision_cutoff)].reset_index(drop=True)
    for col in ['quote_session','available_at_assumed','decision_time','quote_time_min','quote_time_max']:log[col]=clocks[col].to_numpy()
    assert (pd.to_datetime(log.quote_session)<pd.to_datetime(log.decision_cutoff)).all()
    assert (pd.to_datetime(log.available_at_assumed,utc=True)<=pd.to_datetime(log.decision_time,utc=True)).all()
    assert ((pd.to_datetime(log.decision_cutoff)-pd.to_datetime(log.quote_session)).dt.days<=7).all()
    for col in ['previous_weights','target_weights','executed_weights']:log[col]=log[col].map(lambda x:json.dumps(np.asarray(x).tolist()))
    csv(path,log);saved=pd.read_csv(path,float_precision='round_trip')
    for col in ['previous_weights','target_weights','executed_weights']:saved[col]=saved[col].map(json.loads)
    constraints(saved)
    np.testing.assert_array_equal(saved.next_value,log.next_value)

def run(root,lock_path):
    started=time.perf_counter();sha=o.core.clean_sha();torch.set_num_threads(1)
    lock=json.loads(lock_path.read_text())
    if lock['config']!=CONFIG:raise ValueError('Config changed')
    verify_hashes(lock['frozen']);verify_hashes(lock['protected'])
    write(root/'OPEN_RECEIPT.json',dict(git_sha=sha,opened_at=o.now(),preregistration_sha256=sha256(lock_path),scope=CONFIG['scope']))
    panel,cfg,s,m=o.load(SOURCE);timeline=pd.read_csv(SOURCE/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    records=[];logs_all={};manifest=[];lineage=[]
    for fold in CONFIG['folds']:
        for seed in o.SEEDS:
            logs={}
            def env(model='DQN'):
                e=o.environment(panel,fold['start'],fold['end'],seed,'options_v2_development',model);e.fold=fold['fold'];return e
            for model,algorithm in o.ALGORITHMS.items():
                fit=o.verify_fit(SOURCE,model,seed);cp=torch.load(fit['checkpoint'],map_location='cpu',weights_only=False)
                if cp['seed']!=seed or cp['model']!=model or cp['manifest_hash']!=sha256(SOURCE/'MANIFEST.json'):raise ValueError('Checkpoint identity')
                e=env(model);agent=o.core.make_agent(e,algorithm);o.core.restore(agent,cp['state']);log=o.core.evaluate(e,agent,algorithm)
                replay=o.core.evaluate(e,agent,algorithm)
                np.testing.assert_array_equal(log.action_index,replay.action_index);np.testing.assert_array_equal(log.next_value,replay.next_value)
                logs[model]=log;lineage.append(dict(fold=fold['fold'],seed=seed,model=model,checkpoint=fit['checkpoint'],sha256=fit['checkpoint_hash']))
            logs['Fixed50_50']=coordinate(env(),logs['AC'],logs['DQN'])
            logs['OptionsEnsemble']=coordinate(env(),logs['OptionsPPO'],logs['OptionsDQN'])
            logs['MetaCap0.15']=coordinate(env(),logs['Fixed50_50'],logs['OptionsEnsemble'],.15)
            for h in CONFIG['horizons']:
                log=gate(env(),logs['Fixed50_50'],logs['OptionsEnsemble'],h)
                replay=gate(env(),logs['Fixed50_50'],logs['OptionsEnsemble'],h)
                np.testing.assert_array_equal(log.beta,replay.beta);np.testing.assert_array_equal(log.next_value,replay.next_value)
                logs[f'V2_H{h}']=log
            for model,log in logs.items():
                path=root/'logs'/f'fold{fold["fold"]}_{model}_seed{seed}.csv';save_log(path,log,timeline)
                logs_all[(fold['fold'],seed,model)]=log
                records.append(dict(fold=fold['fold'],seed=seed,model=model,**o.ledger_metrics(log),
                    beta_mean=float(log.beta.mean()) if 'beta' in log else np.nan,
                    gate_cost_dollars=float(log.incremental_gate_cost_dollars.sum()) if 'beta' in log else np.nan))
                manifest.append(dict(path=str(path),sha256=sha256(path),model=model,fold=fold['fold'],seed=seed,sessions=len(log)))
            print('completed fold',fold['fold'],'seed',seed,flush=True)
    results=pd.DataFrame(records);csv(root/'PER_FOLD_SEED.csv',results)
    chosen,audit=select(results);write(root/'SELECTION.json',dict(selected_horizon=chosen,status='NO_CANDIDATE' if chosen is None else 'DEVELOPMENT_CANDIDATE_ONLY',audit=audit,selected_at=o.now(),independent_test='INDEPENDENT_TEST_BLOCKED'))
    # Mean over folds per seed first. No fictitious terminal wealth from concatenating resets.
    per_seed=results.groupby(['model','seed'])[list(METRICS)].mean().reset_index();csv(root/'PER_SEED_EQUAL_FOLD.csv',per_seed)
    summary=[dict(model=n,metric=metric,mean=g[metric].mean(),sample_sd=g[metric].std(ddof=1),scope='SD of equal-fold seed means') for n,g in per_seed.groupby('model') for metric in METRICS]
    csv(root/'SUMMARY.csv',pd.DataFrame(summary));csv(root/'LOG_MANIFEST.csv',pd.DataFrame(manifest));csv(root/'CHECKPOINT_LINEAGE.csv',pd.DataFrame(lineage))
    differences=[];cis=[]
    for h in CONFIG['horizons']:
        model=f'V2_H{h}'
        for comparator in ['Fixed50_50','MetaCap0.15','OptionsEnsemble']:
            left={};right={}
            for fold in CONFIG['folds']:
                provenance=dict(dataset_manifest_hash=sha256(SOURCE/'MANIFEST.json'),protocol_version='v1_causal',cost_mode='proportional_target_L1',test_start=fold['start'],test_end=fold['end'])
                for seed in o.SEEDS:
                    a=logs_all[(fold['fold'],seed,model)];b=logs_all[(fold['fold'],seed,comparator)]
                    ma=o.ledger_metrics(a);mb=o.ledger_metrics(b)
                    differences.append(dict(model=model,comparator=comparator,fold=fold['fold'],seed=seed,**{k:ma[k]-mb[k] for k in METRICS}))
                    left[(fold['fold'],seed)]=(a,provenance);right[(fold['fold'],seed)]=(b,provenance)
            ci=paired_bootstrap(left,right,**CONFIG['bootstrap']);ci['model']=model;ci['comparator']=comparator;ci['scope']='conditional reused-development, no selection correction';cis.append(ci)
            print('bootstrap',model,comparator,flush=True)
    csv(root/'PAIRED_FOLD_SEED.csv',pd.DataFrame(differences));csv(root/'PAIRED_BOOTSTRAP.csv',pd.concat(cis,ignore_index=True))
    verify_hashes(lock['protected']);verify_hashes(lock['frozen'])
    write(root/'COMPLETE.json',dict(status='PASS_WITH_LIMITATIONS',git_sha=sha,finished_at=o.now(),seconds=time.perf_counter()-started,expert_replays=100,gate_replays=40,log_roundtrips=100,train_calls=0,independent_test_evaluations=0,historical=o.core.preserve(),protected_files=len(lock['protected']),lockbox_2025='CLOSED'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();run(a.output,a.lock)
