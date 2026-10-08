"""Vectorized canonical paired moving blocks; tested against v1.statistics."""
import warnings
import numpy as np
import pandas as pd
from training.v1.statistics import METRICS,block_indices
from training.v1.accounting import ledger_metrics

def draws(log,indices):
    r=log.net_return.to_numpy(float)[indices];g=log.gross_return.to_numpy(float)[indices]
    c=log.cost_fraction.to_numpy(float)[indices];turn=log.turnover.to_numpy(float)[indices]
    initial=float(log.previous_value.iloc[0]);equity=initial*np.cumprod(1+r,axis=1)
    prev=np.concatenate([np.full((len(indices),1),initial),equity[:,:-1]],axis=1)
    mean=r.mean(axis=1);sd=r.std(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        downside=np.nanstd(np.where(r<0,r,np.nan),axis=1)
    sharpe=np.divide(np.sqrt(252)*mean,sd,out=np.zeros_like(mean),where=sd>0)
    sortino=np.divide(np.sqrt(252)*mean,downside,out=np.zeros_like(mean),where=downside>0)
    peaks=np.maximum.accumulate(np.concatenate([np.full((len(indices),1),initial),equity],axis=1),axis=1)[:,1:]
    values=dict(total_return=equity[:,-1]/initial-1,final_wealth=equity[:,-1],
        annualized_return=(equity[:,-1]/initial)**(252/r.shape[1])-1,sharpe=sharpe,sortino=sortino,
        max_drawdown=np.minimum(0,(equity/peaks-1).min(axis=1)),turnover=turn.mean(axis=1),transaction_cost=(prev*(1+g)*c).sum(axis=1))
    return np.column_stack([values[k] for k in METRICS])

def paired_many(logs,comparisons,block_lengths=(10,20,40),samples=2000,seed=11):
    """logs[(fold,seed,model)], identical calendars/seed keys; shared all comparisons."""
    models=sorted({m for a,b in comparisons for m in (a,b)});folds=sorted({f for f,s,m in logs});seeds=sorted({s for f,s,m in logs})
    actual={}
    for model in models:
        per_fold=[]
        for fold in folds:
            per_seed=[]
            for s in seeds:
                log=logs[(fold,s,model)];ref=logs[(fold,seeds[0],models[0])]
                if not log.date.equals(ref.date):raise ValueError('Unmatched date pairing')
                metric=ledger_metrics(log);per_seed.append([metric[k] for k in METRICS])
            per_fold.append(np.mean(per_seed,axis=0))
        actual[model]=np.mean(per_fold,axis=0)
    rows=[]
    for block in block_lengths:
        rng=np.random.default_rng(seed);indices={f:[] for f in folds}
        # Same draw order as the reference paired_bootstrap implementation.
        for _ in range(samples):
            for fold in folds:indices[fold].append(block_indices(len(logs[(fold,seeds[0],models[0])]),block,rng))
        distributions={}
        for model in models:
            fold_values=[]
            for fold in folds:
                idx=np.asarray(indices[fold]);fold_values.append(np.mean([draws(logs[(fold,s,model)],idx) for s in seeds],axis=0))
            distributions[model]=np.mean(fold_values,axis=0)
        for a,b in comparisons:
            d=distributions[a]-distributions[b];point=actual[a]-actual[b]
            for j,metric in enumerate(METRICS):
                rows.append(dict(model=a,comparator=b,metric=metric,delta=point[j],ci_low=np.quantile(d[:,j],.025),ci_high=np.quantile(d[:,j],.975),block_length=block,samples=samples,seed=seed,scope='conditional fitted policies/reused history; no selection correction'))
    return pd.DataFrame(rows)
