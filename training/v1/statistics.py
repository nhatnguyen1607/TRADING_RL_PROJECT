"""Paired moving-block diagnostics and fold-cluster aggregate intervals.

No p-value or final significance claim is implied by these utilities. Select the
classical comparator using validation before calling them on locked test outputs.
"""
import numpy as np
import pandas as pd
from .accounting import ledger_metrics

METRICS=('total_return','final_wealth','annualized_return','sharpe','sortino',
         'max_drawdown','turnover','transaction_cost')


def block_indices(n,block_length,rng):
    # Moving contiguous blocks as in research_summary._moving_block_sample;
    # shared indices (rather than two independent samples) preserve pairing.
    if not 1<=block_length<=n:raise ValueError('Invalid block length')
    starts=rng.integers(0,n-block_length+1,size=int(np.ceil(n/block_length)))
    return np.concatenate([np.arange(s,s+block_length) for s in starts])[:n]


def resampled_metrics(log,indices):
    r=log.net_return.to_numpy(float)[indices]
    gross=log.gross_return.to_numpy(float)[indices]
    costs=log.cost_fraction.to_numpy(float)[indices]
    equity=float(log.previous_value.iloc[0])*np.cumprod(1+r)
    prev=np.r_[float(log.previous_value.iloc[0]),equity[:-1]]
    replica=pd.DataFrame(dict(previous_value=prev,next_value=equity,net_return=r,
        gross_return=gross,cost_fraction=costs,cost_dollars=prev*(1+gross)*costs,
        turnover=log.turnover.to_numpy(float)[indices]))
    return ledger_metrics(replica)


def paired_bootstrap(left,right,*,block_length=20,samples=1000,seed=42):
    """Mappings (fold,seed)->(ledger, provenance); exact matched keys and dates."""
    if not left or left.keys()!=right.keys() or samples<2:raise ValueError('Unmatched runs or invalid samples')
    keys=sorted(left)
    for key in keys:
        a,ma=left[key];b,mb=right[key]
        for field in ['dataset_manifest_hash','protocol_version','cost_mode','test_start','test_end']:
            if field not in ma or field not in mb or ma[field]!=mb[field]:raise ValueError('Unmatched provenance: '+field)
        if ma['protocol_version']!='v1_causal':raise ValueError('Legacy is not a V1 paired comparator')
        if not a.date.equals(b.date) or a.date.duplicated().any():raise ValueError('Unmatched test dates')
        if not pd.DatetimeIndex(a.date).is_monotonic_increasing:raise ValueError('Unordered dates')
        ledger_metrics(a);ledger_metrics(b)
    folds=sorted({k[0] for k in keys});rng=np.random.default_rng(seed)
    deltas=[]
    for _ in range(samples):
        # Same temporal block indices across every seed within a fold. Seeds are
        # algorithm replicates, not independent market histories.
        fold_means=[]
        for fold in folds:
            ks=[k for k in keys if k[0]==fold]
            dates=left[ks[0]][0].date
            if any(not left[k][0].date.equals(dates) for k in ks):raise ValueError('Fold seed calendars differ')
            indices=block_indices(len(dates),block_length,rng)
            seed_deltas=[]
            for k in ks:
                a=resampled_metrics(left[k][0],indices);b=resampled_metrics(right[k][0],indices)
                seed_deltas.append([a[m]-b[m] for m in METRICS])
            fold_means.append(np.mean(seed_deltas,axis=0))
        deltas.append(np.mean(fold_means,axis=0))
    observed=[]
    for fold in folds:
        ds=[]
        for k in keys:
            if k[0]==fold:
                a=ledger_metrics(left[k][0]);b=ledger_metrics(right[k][0])
                ds.append([a[m]-b[m] for m in METRICS])
        observed.append(np.mean(ds,axis=0))
    values=np.asarray(deltas)
    return pd.DataFrame(dict(metric=METRICS,delta=np.mean(observed,axis=0),
        ci_low=np.quantile(values,.025,axis=0),ci_high=np.quantile(values,.975,axis=0),
        method='PAIRED_MOVING_BLOCK_EQUAL_FOLD_WEIGHT',samples=samples,seed=seed))


def aggregate_metrics(records,*,samples=1000,seed=42):
    """One row per model/fold/seed; cluster folds so repeat seeds aren't extra periods."""
    if records.empty or records.duplicated(['model','fold','seed']).any() or samples<2:
        raise ValueError('Missing/duplicate run keys')
    if not np.isfinite(records[list(METRICS)].to_numpy(float)).all():raise ValueError('Nonfinite metrics')
    rng=np.random.default_rng(seed);out=[]
    for model,group in records.groupby('model'):
        # Equal fold weights. The SD/median describe observed run variability;
        # CI resamples entire fold means, not purported independent daily seeds.
        folds=group.groupby('fold')[list(METRICS)].mean()
        draws=folds.to_numpy()[rng.integers(0,len(folds),size=(samples,len(folds)))].mean(axis=1)
        for j,m in enumerate(METRICS):
            out.append(dict(model=model,metric=m,mean=float(folds[m].mean()),
                std=float(group[m].std(ddof=1)) if len(group)>1 else 0.,median=float(group[m].median()),
                ci_low=float(np.quantile(draws[:,j],.025)),ci_high=float(np.quantile(draws[:,j],.975)),
                folds=len(folds),runs=len(group),ci_informative=len(folds)>1,
                method='FOLD_CLUSTER_BOOTSTRAP_EQUAL_FOLD_WEIGHT'))
    return pd.DataFrame(out)
