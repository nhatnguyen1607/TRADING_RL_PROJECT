"""Future Gen4 reporting: frozen paired estimands; no research CLI."""
import numpy as np
import pandas as pd
from .accounting import ledger_metrics
from .statistics import paired_bootstrap, METRICS
from .lockbox import guard_dates
from .gen3_hold_dqn import SEEDS

BOOTSTRAP = dict(block_length=20,samples=1000,seed=42)
CLASSICAL = ('BuyHold','EqualWeight','RiskParity','MinVariance','VolTarget')


def paired_metrics(left,right):
    expected={(k,s) for k in range(5) for s in SEEDS}
    for table in (left,right):
        if table.duplicated(['fold','seed']).any() or set(zip(table.fold,table.seed))!=expected:raise ValueError('Exactly50 paired fold/seed metrics required')
        guard_dates(table.test_start);guard_dates(table.test_end)
        if not np.isfinite(table[list(METRICS)].to_numpy()).all():raise ValueError('Nonfinite metrics')
    a=left.set_index(['fold','seed']).sort_index();b=right.set_index(['fold','seed']).sort_index()
    if not a[['test_start','test_end']].equals(b[['test_start','test_end']]):raise ValueError('Unpaired test calendars')
    return a,b


def success_gate(left,right,*,integrity,performance_retrains):
    a,b=paired_metrics(left,right);delta=a[list(METRICS)]-b[list(METRICS)]
    sharpe=delta.sharpe.groupby(level='fold').median();dd=a.max_drawdown.abs()-b.max_drawdown.abs();fold_dd=dd.groupby(level='fold').median()
    criteria=dict(paired_sharpe=bool(delta.sharpe.median()>0),favorable_folds=bool((sharpe>0).sum()>=4),turnover=bool(delta.turnover.median()<=0),cost=bool(delta.transaction_cost.median()<=0),aggregate_drawdown=bool(dd.median()<=0),per_fold_drawdown=bool((fold_dd<=.015).all()),integrity=integrity is True,performance_retrains=performance_retrains==0)
    return dict(passed=all(criteria.values()),criteria=criteria,median_paired_deltas=delta.median().to_dict(),median_paired_absolute_drawdown_delta=float(dd.median()),fold_median_paired_sharpe=sharpe.to_dict(),fold_median_absolute_drawdown_delta=fold_dd.to_dict(),favorable_folds=int((sharpe>0).sum()))


def verdict(gate):
    if not gate['criteria']['integrity']:return 'GEN4_TECHNICAL_FAILURE'
    if gate['passed']:return 'GEN4_CANDIDATE_FOR_LOCKBOX'
    return 'GEN4_NEGATIVE_RESULT' if gate['median_paired_deltas']['sharpe']<=0 else 'NO_GEN4_CANDIDATE'


def alpha_diagnostics(log):
    guard_dates(log.date)
    if log.empty:raise ValueError('Empty alpha ledger')
    if log.date.duplicated().any() or not pd.DatetimeIndex(log.date).is_monotonic_increasing:raise ValueError('Unordered alpha ledger')
    active=log.loc[~log.terminal_order_cancelled].copy()
    if active.empty:return dict(canonical_rows=len(log),mechanism_rows=0,diagnostics=None)
    a=active.alpha_DQN.to_numpy(float)
    if not np.isfinite(a).all() or (a<.4).any() or (a>.6).any():raise ValueError('Invalid alpha')
    group=['fold','seed','inner_block']
    groups=active.groupby(group,sort=False) if all(c in active for c in group) else [(None,active)]
    changes=[];longest=0
    for _,part in groups:
        values=part.alpha_DQN.to_numpy(float);changes.extend(np.abs(np.diff(values)))
        previous=0;length=0
        for sign in np.sign(values-.5):
            length=0 if sign==0 else length+1 if sign==previous else 1
            longest=max(longest,length);previous=sign
    return dict(canonical_rows=len(log),mechanism_rows=len(active),mean_alpha=float(a.mean()),median_alpha=float(np.median(a)),std_alpha=float(a.std(ddof=0)),mean_abs_anchor_deviation=float(np.abs(a-.5).mean()),fraction_below_045=float((a<.45).mean()),fraction_045_to_055=float(((a>=.45)&(a<=.55)).mean()),fraction_above_055=float((a>.55).mean()),boundary_040_hit_rate=float((a==.4).mean()),boundary_060_hit_rate=float((a==.6).mean()),mean_abs_delta_alpha=float(np.mean(changes)) if changes else None,longest_same_side_streak=int(longest),DQN_tilt_frequency=float((a>.5).mean()),AC_tilt_frequency=float((a<.5).mean()),anchor_frequency=float((a==.5).mean()),warmup_rows=int(active.alpha_warmup.sum()) if 'alpha_warmup' in active else None)


def report_run(log):
    if 'date' not in log:raise ValueError('Dated canonical ledger required')
    guard_dates(log.date)
    return dict(metrics=ledger_metrics(log),alpha=alpha_diagnostics(log))


def statistics(left,right):
    for records in (left,right):
        for log,meta in records.values():guard_dates(log.date)
    return paired_bootstrap(left,right,**BOOTSTRAP)


def classical_comparisons(proposed,baselines):
    """Descriptive classical label, never an additional primary veto."""
    if set(baselines)!=set(CLASSICAL):raise ValueError('All five frozen classical baselines required')
    guard_dates(proposed.test_start);guard_dates(proposed.test_end)
    a=proposed.groupby('fold')[list(METRICS)].mean();rows=[]
    if list(a.index)!=list(range(5)):raise ValueError('Incomplete folds')
    for name,b in baselines.items():
        guard_dates(b.test_start);guard_dates(b.test_end)
        b=b.set_index('fold').sort_index()
        if b.index.duplicated().any() or not a.index.equals(b.index):raise ValueError('One classical result per fold required')
        ds=float((a.sharpe-b.sharpe).mean());dr=float((a.total_return-b.total_return).mean())
        dd=float((proposed.assign(absdd=proposed.max_drawdown.abs()).groupby('fold').absdd.mean()-b.max_drawdown.abs()).mean())
        rows.append(dict(model=name,paired_mean_sharpe_delta=ds,paired_mean_return_delta=dr,paired_mean_absolute_drawdown_delta=dd,passed=ds>=-.05 and dd<=.01))
    return dict(classical_competitive=bool(a.total_return.mean()>=0 and all(r['passed'] for r in rows)),comparisons=rows)


def write_table(path,table):
    from .local_data import write_once
    write_once(path,table.to_csv(index=False,lineterminator='\n'))


def read_table(path):return pd.read_csv(path,float_precision='round_trip')


def summarize_runs(records):
    """Per-run, per-fold and equal-fold diagnostic means, never pooled seeds."""
    rows=[];diagnostics=[]
    for (fold,seed),log in sorted(records.items()):
        report=report_run(log)
        rows.append(dict(fold=fold,seed=seed,test_start=str(pd.Timestamp(log.date.iloc[0]).date()),test_end=str(pd.Timestamp(log.date.iloc[-1]).date()),**report['metrics']))
        diagnostics.append(dict(fold=fold,seed=seed,**report['alpha']))
    metrics=pd.DataFrame(rows);diag=pd.DataFrame(diagnostics)
    if metrics.empty:raise ValueError('No runs')
    fold_metrics=metrics.groupby('fold')[list(METRICS)].agg(['mean','median','std'])
    numeric=diag.select_dtypes(include=[np.number]).columns.difference(['fold','seed'])
    fold_diag=diag.groupby('fold')[numeric].mean()
    return dict(per_run=metrics,per_fold=fold_metrics,equal_fold_metric_mean=metrics.groupby('fold')[list(METRICS)].mean().mean().to_dict(),per_run_alpha=diag,per_fold_alpha=fold_diag,equal_fold_alpha_mean=fold_diag.mean().to_dict())
