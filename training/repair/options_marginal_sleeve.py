"""One frozen marginal-sleeve rule; no training, grid or independent-test claim."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import options_sf_e2e as e
from training.repair import options_sf_train as train
from training.repair.options_outer_notrade import factory_for
from training.repair.options_sf_e2e_verify import load
from training.repair.options_cap_study import write, csv
from training.repair.options_self_financing import export
from training.repair.options_v2 import verify_hashes
from training.repair.shared_bootstrap import paired_many, draws
from training.v1.statistics import METRICS, block_indices
from training.v1.local_data import sha256

NAME = 'MarginalSleeveEvidence15'
BASES = ['Fixed50_50', 'MetaCap0.15', 'Constant15', 'OptionsEnsemble']
OLD = Path('artifacts/options_sf_train_20261010')
DOC = Path('docs/research/options_marginal_sleeve_20261016')
CONFIG = dict(name=NAME, seeds=[11,22,33,44,55], folds=e.d.FOLDS, window=20,
    minimum=5, cap=.15, zero_tolerance=1e-12, fee=.001, risky_cap=.7, delta=.05,
    bootstrap=dict(block_lengths=[10,20,40], samples=2000, seed=11),
    evidence='completed net Constant15 minus Fixed intervals through decision-known close',
    warmup=.15, gate='unchanged options_positive_evidence.select, candidate name adapter only',
    scope='EXPLORATORY/REUSED_DEVELOPMENT; INDEPENDENT_TEST_BLOCKED')


def evidence(fixed, constant, cutoff, seed):
    """Reject future rows, even if outside the last20 or during warmup.

    A date denotes a completed session CLOSE event, not midnight execution.
    Close(d) and its fee precede decision(d,23:30 NY); close(d+1) does not.
    """
    if len(fixed) != len(constant):
        raise ValueError('Unpaired history')
    cutoff = pd.Timestamp(cutoff)
    previous = None
    z = []
    for a,b in zip(fixed,constant):
        date = pd.Timestamp(a['date'])
        if date != pd.Timestamp(b['date']) or a['seed'] != seed or b['seed'] != seed:
            raise ValueError('Unpaired date/seed')
        if date > cutoff or (previous is not None and date <= previous):
            raise ValueError('Future or nonchronological completed interval')
        if a['fold'] != b['fold']:
            raise ValueError('Unpaired fold')
        value = float(b['net_return'])-float(a['net_return'])
        if not np.isfinite(value):
            raise ValueError('Nonfinite evidence')
        z.append(value); previous = date
    recent = np.asarray(z[-20:]); n = len(z)
    mean = float(recent.mean()) if n else 0.
    absolute = float(abs(recent).mean()) if n else 0.
    beta = .15 if n < 5 else 0. if absolute <= 1e-12 else .15*float(np.clip(mean/absolute,0,1))
    return dict(beta=beta, evidence_count=n, evidence_window=min(n,20),
        evidence_mean=mean, evidence_abs_mean=absolute,
        evidence_end=None if previous is None else str(previous))


def gate(base, constant, options):
    """Factorized causal rollout: independent branches never receive outer feedback.

    Only newly re-queried branch proposals and PRIOR completed rows enter plan.
    Fill prices are accessed after target/beta fixation. Old logs are not inputs.
    """
    for other in [constant, options]:
        for key in ['date','decision_cutoff','seed','fold','terminal_order_cancelled']:
            if not base[key].equals(other[key]):
                raise ValueError('Misaligned branches: '+key)
        for key in ['previous_prices','execution_prices']:
            np.testing.assert_array_equal(np.stack(base[key]),np.stack(other[key]))
    book = e.Book(); fixed_history=[]; constant_history=[]
    for i in range(len(base)):
        row = base.iloc[i]; cut = pd.Timestamp(row.decision_cutoff)
        e.validate_clock(row,cut)
        decision = pd.Timestamp(row.decision_time)
        expected = cut.tz_localize('America/New_York')+pd.Timedelta(hours=23,minutes=30)
        if decision != expected or pd.Timestamp(row.date) <= cut:
            raise ValueError('Decision/fill timeline mismatch')
        info = evidence(fixed_history,constant_history,cut,int(row.seed))
        p0 = np.asarray(row.previous_prices)
        account,value = book.account(p0)
        raw = (1-info['beta'])*np.asarray(row.target_weights)+info['beta']*np.asarray(options.iloc[i].target_weights)
        target = book.smooth(raw,p0)
        meta = {k:row[k] for k in ['date','decision_cutoff','execution_date','fold','seed',
            'quote_session','available_at_assumed','decision_time','quote_time_min','quote_time_max','terminal_order_cancelled']}
        meta.update(info,raw_proposal=raw.tolist(),decision_account=account.tolist(),decision_equity=value,
            evidence_availability_rule='completed close and fill fees before 23:30 NY decision; assumed execution convention')
        book.execute(target,p0,np.asarray(row.execution_prices),meta)
        # Current realized returns/costs become evidence ONLY for the next decision.
        fixed_history.append(row.to_dict());constant_history.append(constant.iloc[i].to_dict())
    return e.d.o.ledger_frame(book.rows)


def select(frame):
    adapted = frame[frame.model.isin([NAME,*BASES])].copy()
    adapted.loc[adapted.model==NAME,'model'] = e.candidate.CONFIG['name']
    return e.candidate.select(adapted)


def verify_book(log):
    q0=np.stack(log.units_before);q1=np.stack(log.units_after)
    p0=np.stack(log.previous_prices);p1=np.stack(log.execution_prices)
    trade=np.stack(log.trade_dollars);target=np.stack(log.target_weights)
    np.testing.assert_allclose(trade,(q1-q0)*p1,atol=1e-9,rtol=1e-12)
    np.testing.assert_allclose(log.cost_dollars,.001*abs(trade).sum(axis=1),atol=1e-9)
    np.testing.assert_allclose(log.cash_after,log.cash_before-trade.sum(axis=1)-log.cost_dollars,atol=1e-9)
    np.testing.assert_allclose(log.next_value,log.cash_after+(q1*p1).sum(axis=1),atol=1e-9)
    np.testing.assert_array_equal(q1[:-1],q0[1:])
    np.testing.assert_array_equal(log.cash_after.iloc[:-1],log.cash_before.iloc[1:])
    gross=(q0*(p1-p0)).sum(axis=1)
    np.testing.assert_allclose(gross-log.cost_dollars,log.next_value-log.previous_value,atol=1e-8)
    assert target.sum(axis=1).max()<=.7+1e-12
    assert abs(target-np.stack(log.previous_weights)).max()<=.05+1e-12
    terminal=log.terminal_order_cancelled.to_numpy(bool)
    assert terminal.sum()==1 and terminal[-1]
    assert (log.cost_dollars[terminal]==0).all()
    np.testing.assert_array_equal(q0[terminal],q1[terminal])
    assert (log.cash_after>=-1e-8).all()
    return gross


def verify_evidence(log,base,constant):
    """Independent vectorized rolling statistic, not a second call to evidence()."""
    z=constant.net_return.to_numpy()-base.net_return.to_numpy()
    mean=pd.Series(z).rolling(20,min_periods=1).mean().shift(1).to_numpy()
    absolute=pd.Series(abs(z)).rolling(20,min_periods=1).mean().shift(1).to_numpy()
    expected=np.zeros(len(z));expected[:5]=.15
    for i in range(5,len(z)):
        expected[i]=0 if absolute[i]<=1e-12 else .15*max(0,min(1,mean[i]/absolute[i]))
    np.testing.assert_allclose(log.beta,expected,atol=2e-15,rtol=0)
    assert log.evidence_count.tolist()==list(range(len(z)))
    assert log.beta.between(0,.15).all()
    for i in range(1,len(z)):
        assert pd.Timestamp(log.evidence_end.iloc[i])==pd.Timestamp(base.date.iloc[i-1])
        assert pd.Timestamp(log.evidence_end.iloc[i])<=pd.Timestamp(log.decision_cutoff.iloc[i])


def extra_ci(logs,comparisons,block_lengths=(10,20,40),samples=2000,seed=11):
    """Joint-draw gross dollar P&L CI, preserving wealth/fee covariance.

    P&L = reconstructed wealth - initial + reconstructed fees; this is NOT gross
    compounded wealth or a rerun of the policy under zero fees.
    """
    folds=sorted({f for f,s,m in logs});seeds=CONFIG['seeds'];models=[NAME,*BASES]
    j=METRICS.index('final_wealth');k=METRICS.index('transaction_cost');rows=[]
    actual={m:np.mean([float((np.stack(x.units_before)*(np.stack(x.execution_prices)-np.stack(x.previous_prices))).sum())
        for (f,s,model),x in logs.items() if model==m]) for m in models}
    for block in block_lengths:
        rng=np.random.default_rng(seed);indices={f:[] for f in folds}
        for _ in range(samples):
            for f in folds:indices[f].append(block_indices(len(logs[(f,seeds[0],models[0])]),block,rng))
        dist={}
        for m in models:
            fs=[]
            for f in folds:
                ss=[]
                for s in seeds:
                    d=draws(logs[(f,s,m)],np.asarray(indices[f]));ss.append(d[:,j]-10000+d[:,k])
                fs.append(np.mean(ss,axis=0))
            dist[m]=np.mean(fs,axis=0)
        for a,b in comparisons:
            delta=dist[a]-dist[b]
            rows.append(dict(model=a,comparator=b,metric='gross_dollar_pnl',delta=actual[a]-actual[b],
                ci_low=np.quantile(delta,.025),ci_high=np.quantile(delta,.975),block_length=block,samples=samples,seed=seed,
                scope='conditional realized returns/fees; reconstructed dollar P&L; no selection correction'))
    return pd.DataFrame(rows)


def run(output,lockpath):
    started=time.perf_counter();torch.set_num_threads(1)
    lock=json.loads(lockpath.read_text());assert lock['config']==CONFIG
    verify_hashes(lock['source']);verify_hashes(lock['protected']);verify_hashes(lock['inputs'])
    panel,cfg,_,_=train.load(OLD);assert cfg['eval_groups']['development']==CONFIG['folds']
    registry=json.loads((OLD/'REGISTRY_LOCK.json').read_text());factory=factory_for(registry)
    timeline=pd.read_csv(OLD/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    sha=e.d.o.core.clean_sha()
    write(output/'OPEN.json',dict(git_sha=sha,opened_at=e.d.o.now(),lock_sha256=sha256(lockpath),candidate_count=1))
    logs={};records=[];manifest=[];checks=[]
    for fold in CONFIG['folds']:
        for seed in CONFIG['seeds']:
            result=e.rollout(panel,timeline,fold,seed,factory)
            repeat=e.rollout(panel,timeline,fold,seed,factory)
            for model in result:pd.testing.assert_frame_equal(result[model],repeat[model],check_exact=True)
            result[NAME]=gate(result['Fixed50_50'],result['Constant15'],result['OptionsEnsemble'])
            again=gate(repeat['Fixed50_50'],repeat['Constant15'],repeat['OptionsEnsemble'])
            pd.testing.assert_frame_equal(result[NAME],again,check_exact=True)
            verify_evidence(result[NAME],result['Fixed50_50'],result['Constant15'])
            # Frozen logs serve only as post-inference parity evidence, never inputs.
            for model in BASES:
                old=load(OLD/'evaluation/development/logs'/f'fold{fold["fold"]}_{model}_seed{seed}.csv')
                for key in ['next_value','cost_dollars','beta','target_weights','units_after']:
                    np.testing.assert_array_equal(np.asarray(result[model][key].tolist()),np.asarray(old[key].tolist()))
            for model in [*BASES,NAME]:
                x=result[model];gross=verify_book(x)
                path=output/'logs'/f'fold{fold["fold"]}_{model}_seed{seed}.csv';export(path,x);verify_book(load(path))
                logs[(fold['fold'],seed,model)]=x
                records.append(dict(fold=fold['fold'],seed=seed,model=model,sessions=len(x),
                    gross_dollar_pnl=float(gross.sum()),turnover_sum=float(x.turnover.sum()),**e.d.o.ledger_metrics(x)))
                manifest.append(dict(fold=fold['fold'],seed=seed,model=model,path=str(path),sha256=sha256(path)))
            checks.append(dict(fold=fold['fold'],seed=seed,sessions=len(result[NAME]),inference_repeat='EXACT_PASS',
                incumbents_vs_frozen='EXACT_PASS',candidate_repeat='EXACT_PASS',independent_evidence='PASS',saved_ledger='PASS'))
            print('replayed',fold['fold'],seed,flush=True)
    frame=pd.DataFrame(records);metrics=[*METRICS,'gross_dollar_pnl','turnover_sum']
    csv(output/'PER_FOLD_SEED.csv',frame)
    per=frame.groupby(['model','seed'])[metrics].mean().reset_index();csv(output/'PER_SEED.csv',per)
    summaries=[]
    for fold,subset in [('equal_fold',per),*[(str(f),frame[frame.fold==f]) for f in [0,1]]]:
        for model,g in subset.groupby('model'):
            for metric in metrics:summaries.append(dict(fold=fold,model=model,metric=metric,mean=g[metric].mean(),sample_sd=g[metric].std(ddof=1)))
    csv(output/'SUMMARY.csv',pd.DataFrame(summaries))
    comparisons=[(NAME,b) for b in BASES];pairs=[]
    indexed=frame.set_index(['fold','seed','model'])
    for a,b in comparisons:
        for f in [0,1]:
            for s in CONFIG['seeds']:
                pairs.append(dict(model=a,comparator=b,fold=f,seed=s,**{k:indexed.loc[(f,s,a),k]-indexed.loc[(f,s,b),k] for k in metrics}))
    pairs=pd.DataFrame(pairs);csv(output/'PAIRED_FOLD_SEED.csv',pairs)
    csv(output/'PAIRED_PER_SEED.csv',pairs.groupby(['model','comparator','seed'])[metrics].mean().reset_index())
    cis=[]
    for scope,selected in [('equal_fold',logs),*[(str(f),{k:v for k,v in logs.items() if k[0]==f}) for f in [0,1]]]:
        ci=pd.concat([paired_many(selected,comparisons,**CONFIG['bootstrap']),extra_ci(selected,comparisons,**CONFIG['bootstrap'])],ignore_index=True)
        ci['fold']=scope;cis.append(ci)
    csv(output/'CI.csv',pd.concat(cis,ignore_index=True))
    decision=select(frame);write(output/'COST_GATE.json',decision)
    csv(output/'LOG_MANIFEST.csv',pd.DataFrame(manifest));csv(output/'REPLAY_RECEIPT.csv',pd.DataFrame(checks))
    verify_hashes(lock['protected']);verify_hashes(lock['source']);verify_hashes(lock['inputs'])
    write(output/'COMPLETE.json',dict(seconds=time.perf_counter()-started,git_sha=sha,finished_at=e.d.o.now(),gate=decision,
        historical=e.d.o.core.preserve(),protected=len(lock['protected']),checkpoint_count=len(registry['fits']),
        logs=len(logs),trained=False,vendor_delivery_revision='UNKNOWN',independent_test='BLOCKED',lockbox_2025='CLOSED'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--lock',type=Path,default=DOC/'CONFIG_LOCK.json');a=p.parse_args();run(a.output,a.lock)
