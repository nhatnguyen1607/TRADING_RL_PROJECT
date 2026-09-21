"""Saved-ledger Gen3 reporting. All100 fits are required; HOLD-only is diagnostic."""
import json
import numpy as np
import pandas as pd
from . import gen3_registry as reg
from .gen3_execution import require_training
from .metagate_pipeline import load_log,inputs
from .statistics import METRICS,paired_bootstrap,aggregate_metrics
from .accounting import ledger_metrics
from .gen2_reporting import diagnostic_rows
from .local_data import sha256,write_once
from .registry import canonical_json,RunRegistry
from .lockbox import guard_dates

PAIRS=[('DQN_V3','DQN_V2'),('G0_V3','G0_V2'),('DQN_V3','DQN_V1'),('G0_V3','G0_V1'),('DQN_V3_HOLD_ONLY','DQN_V1')]
REPORT=reg.ROOT/'report_v1_deterministic'


def paired(left,right):
    a=left.set_index(['fold','seed']).sort_index();b=right.set_index(['fold','seed']).sort_index()
    if len(a)!=50 or a.index.duplicated().any() or not a.index.equals(b.index) or set(a.index)!={(k,s) for k in range(5) for s in reg.SEEDS}:raise ValueError('Incomplete matched50')
    if not np.isfinite(a[list(METRICS)].to_numpy()).all() or not np.isfinite(b[list(METRICS)].to_numpy()).all():raise ValueError('Nonfinite gate')
    return a,b


def success_gate(left,right,*,ensemble=False,expert_pass=True,legacy=False):
    a,b=paired(left,right);delta=a.sharpe-b.sharpe;byfold=delta.groupby(level='fold').median()
    dd=a.max_drawdown.abs()-b.max_drawdown.abs()
    fold_dd=(a.max_drawdown.abs().groupby(level='fold').median()-b.max_drawdown.abs().groupby(level='fold').median()) if ensemble else dd.groupby(level='fold').median()
    criteria=dict(paired_sharpe=bool(delta.median()>=0 if legacy else delta.median()>0),
        aggregate_drawdown=bool(a.max_drawdown.abs().median()<=b.max_drawdown.abs().median()) if ensemble else bool(dd.median()<=0),
        per_fold_drawdown=bool((fold_dd<=.02).all()),integrity=True)
    if not legacy:
        criteria.update(favorable_folds=bool((byfold>0).sum()>=3),
            turnover=bool(a.turnover.median()<=b.turnover.median()) if ensemble else bool((a.turnover-b.turnover).median()<0),
            cost=bool(a.transaction_cost.median()<=b.transaction_cost.median()) if ensemble else bool((a.transaction_cost-b.transaction_cost).median()<0))
    if ensemble:criteria['expert_gate']=bool(expert_pass)
    return dict(criteria=criteria,passed=all(criteria.values()),median_paired_sharpe=float(delta.median()),favorable_folds=int((byfold>0).sum()),
        fold_median_paired_sharpe={str(k):float(v) for k,v in byfold.items()},
        fold_absolute_drawdown_deterioration={str(k):float(v) for k,v in fold_dd.items()},
        median_paired_absolute_drawdown_delta=float(dd.median()),worst_seed_absolute_drawdown_delta=float(dd.max()),
        median_paired_deltas={metric:float((a[metric]-b[metric]).median()) for metric in METRICS},
        median_levels_left={metric:float(a[metric].median()) for metric in METRICS},
        median_levels_right={metric:float(b[metric].median()) for metric in METRICS})


def verdict(expert,ensemble,legacy,competitive):
    joint=expert['passed'] and ensemble['passed'] and all(v['passed'] for v in legacy.values())
    negative=expert['median_paired_sharpe']<=0 and ensemble['median_paired_sharpe']<=0
    label=('RL_NOW_COMPETITIVE_WITH_CLASSICAL' if competitive else 'RL_IMPROVED_BUT_STILL_WEAK_VS_CLASSICAL') if joint else ('GEN3_NEGATIVE_RESULT' if negative else 'NO_MEANINGFUL_GEN3_IMPROVEMENT')
    return ('GEN3_CANDIDATE_FOR_LOCKBOX' if joint else ('GEN3_NEGATIVE_RESULT' if negative else 'NO_GEN3_CANDIDATE')),label


def mechanism(decisions,log,model,k,seed):
    """Episode-local mechanisms; following ledger row is descriptive, never causal."""
    if len(decisions)!=len(log) or not pd.DatetimeIndex(decisions.date).equals(pd.DatetimeIndex(log.date)):raise ValueError('Decision/ledger calendar mismatch')
    rows=decisions.copy();rows['model']=model;rows['fold']=k;rows['seed']=seed
    rows['next_period_net_return']=log.net_return.shift(-1).to_numpy()
    rows['arriving_net_return']=log.net_return.to_numpy()
    active=rows[~rows.terminal_order_cancelled].copy().reset_index(drop=True)
    actions=active.action.to_numpy(int);n=len(actions);hold=actions==8
    if not n:raise ValueError('No mechanism observations')
    prev=np.r_[-1,actions[:-1]];switch=(prev>=0)&(actions!=prev)
    rapid=np.zeros(n,dtype=bool);persistent=np.zeros(n,dtype=bool)
    rapid[2:]=switch[2:]&switch[1:-1]
    persistent[2:]=hold[2:]&hold[1:-1]
    active['previous_action']=prev;active['switch']=switch;active['persistent_hold']=persistent;active['rapid_switch']=rapid
    streaks=[];length=0
    for h in hold:
        if h:length+=1
        elif length:streaks.append(length);length=0
    if length:streaks.append(length)
    raw=np.stack([json.loads(x) for x in active.raw]);dist=np.r_[0.,np.abs(np.diff(raw,axis=0)).sum(axis=1)]
    high=(dist>.70)&(prev>=0)&(prev!=8)&(~hold)
    active['raw_target_switch_distance']=dist;active['high_distance_trade_switch']=high
    transitions=[]
    for a in range(9):
        denom=int((prev==a).sum())
        for b in range(9):
            count=int(((prev==a)&(actions==b)).sum())
            transitions.append(dict(model=model,fold=k,seed=seed,from_action=a,to_action=b,count=count,conditional_probability=count/denom if denom else None))
    def mean(v):return float(v.mean()) if len(v) else None
    summary=dict(model=model,fold=k,seed=seed,canonical_rows=len(rows),mechanism_rows=n,
        cancelled_rows=len(rows)-n,hold_frequency=float(hold.mean()),hold_streak_median=float(np.median(streaks)) if streaks else None,
        hold_streak_longest=max(streaks) if streaks else None,hold_streaks=json.dumps(streaks),
        advantage_mean=float(active.advantage.mean()),fraction_A_nonpositive=float((active.advantage<=0).mean()),fraction_A_positive=float((active.advantage>0).mean()),
        trade_after_hold=mean(pd.Series(~hold[prev==8])),hold_after_trade=mean(pd.Series(hold[(prev>=0)&(prev!=8)])),
        switch_frequency=mean(pd.Series(switch[prev>=0])),high_distance_trade_switch_frequency=mean(pd.Series(high[(prev>=0)&(prev!=8)&(~hold)])),
        trade_target_distance=mean(active.loc[~hold,'target_distance']),trade_executed_movement=mean(active.loc[~hold,'executed_movement']),
        turnover=float(log.turnover.mean()),transaction_cost=float(log.cost_dollars.sum()))
    for q in (0,.05,.25,.5,.75,.95,1):summary['A_q'+str(q)]=float(active.advantage.quantile(q))
    economic=[]
    for name,mask in [('HOLD',hold),('TRADE',~hold),('PERSISTENT_HOLD',persistent),('RAPID_SWITCH',rapid)]:
        p=active.loc[mask]
        economic.append(dict(model=model,fold=k,seed=seed,group=name,decision_count=len(p),next_period_count=int(p.next_period_net_return.notna().sum()),
            mean_arriving_net_return=mean(p.arriving_net_return),mean_next_period_net_return=mean(p.next_period_net_return.dropna())))
    return active,summary,transitions,economic


def report(destination=None):
    destination=REPORT if destination is None else destination
    m=reg.frozen();completion=reg.training_complete();require_training()
    panel,_,_=inputs();records=[];logs={};sources={};diags=[];summaries=[];transitions=[];economics=[];v2diags=[]
    for k in range(5):
        index=reg.read(reg.ROOT/f'fold{k}_test_index.json')
        expected={(model,s) for model in ('DQN_V1','DQN_V2','DQN_V3','DQN_V3_HOLD_ONLY','G0_V1','G0_V2','G0_V3',*reg.CLASSICAL) for s in (reg.SEEDS if model not in reg.CLASSICAL else [42])}
        if len(index)!=75 or {(r['model'],r['seed']) for r in index}!=expected:raise ValueError('Incomplete test index')
        for row in index:
            p=reg.verify_source(row);meta=RunRegistry.verify(p);log=load_log(p);guard_dates(log.date);f=m['folds'][k]
            if not pd.DatetimeIndex(log.date).equals(panel.loc[f['test_start']:f['test_end']].index):raise ValueError('Wrong calendar')
            if meta['dataset_manifest_hash']!=m['dataset_manifest_hash'] or meta['seed']!=row['seed']:raise ValueError('Wrong provenance')
            model,seed=row['model'],row['seed'];met=ledger_metrics(log)
            records.append(dict(model=model,fold=k,seed=seed,**met));sources[str(p)]=reg.source_receipt(p)
            provenance=dict(dataset_manifest_hash=meta['dataset_manifest_hash'],protocol_version=meta['protocol_version'],cost_mode=meta['cost_mode'],test_start=f['test_start'],test_end=f['test_end'])
            logs.setdefault(model,{})[(k,seed)]=(log,provenance)
            if model in ('DQN_V3','DQN_V3_HOLD_ONLY'):
                decision=pd.read_csv(p/'decisions.csv',float_precision='round_trip')
                d,s,t,e=mechanism(decision,log,model,k,seed);diags.append(d);summaries.append(s);transitions.extend(t);economics.extend(e)
            elif model=='DQN_V2':
                v2diags.extend(diagnostic_rows(log.loc[~log.terminal_order_cancelled].reset_index(drop=True),model,k,seed,reg.INHERITED_LAMBDAS[k]))
    records=pd.DataFrame(records).sort_values(['model','fold','seed']).reset_index(drop=True)
    if len(records)!=375:raise ValueError('Expected375 records')
    groups={name:part for name,part in records.groupby('model')}
    expert=success_gate(groups['DQN_V3'],groups['DQN_V2'])
    ensemble=success_gate(groups['G0_V3'],groups['G0_V2'],ensemble=True,expert_pass=expert['passed'])
    legacy={a+'_vs_'+b:success_gate(groups[a],groups[b],legacy=True) for a,b in PAIRS[2:4]}
    means=records.groupby(['model','fold'])[list(METRICS)].mean().reset_index();candidate=means[means.model=='G0_V3'].set_index('fold');classical=[]
    for name in reg.CLASSICAL:
        base=means[means.model==name].set_index('fold');ds=float((candidate.sharpe-base.sharpe).mean());dd=float((candidate.max_drawdown.abs()-base.max_drawdown.abs()).mean())
        classical.append(dict(model=name,paired_mean_sharpe_delta=ds,paired_mean_return_delta=float((candidate.total_return-base.total_return).mean()),paired_mean_absolute_drawdown_delta=dd,passed=ds>=-.05 and dd<=.01))
    competitive=bool(candidate.total_return.mean()>=0 and all(x['passed'] for x in classical))
    result,classification=verdict(expert,ensemble,legacy,competitive)
    diag=pd.concat(diags,ignore_index=True).sort_values(['model','fold','seed','date']);stats=pd.DataFrame(summaries);econ=pd.DataFrame(economics)
    numeric=[c for c in stats.select_dtypes(include='number').columns if c not in ('fold','seed')]
    foldstats=stats.groupby(['model','fold'])[numeric].mean().reset_index()
    econcols=['decision_count','next_period_count','mean_arriving_net_return','mean_next_period_net_return']
    econfold=econ.groupby(['model','fold','group'])[econcols].mean().reset_index()
    retry=[dict(path=str(p.parent),**reg.read(p)) for p in sorted(reg.ROOT.glob('*/*/replacement.json'))]
    tables={'per_run.csv':records,'per_fold.csv':means,'aggregate.csv':aggregate_metrics(records),'classical_comparisons.csv':pd.DataFrame(classical),
        'decision_mechanisms.csv':diag,'hold_per_seed.csv':stats,'hold_per_fold.csv':foldstats,
        'hold_equal_fold_mean.csv':foldstats.groupby('model')[numeric].mean().reset_index(),'action_transitions_per_seed.csv':pd.DataFrame(transitions),
        'economic_per_seed.csv':econ,'economic_per_fold.csv':econfold,'economic_equal_fold_mean.csv':econfold.groupby(['model','group'])[econcols].mean().reset_index(),
        'v2_action_gap_diagnostics.csv':pd.DataFrame(v2diags)}
    transition_table=pd.DataFrame(transitions)
    pooled=transition_table.groupby(['model','fold','from_action','to_action'])['count'].sum().reset_index()
    denom=pooled.groupby(['model','fold','from_action'])['count'].transform('sum')
    pooled['conditional_probability']=pooled['count']/denom.replace(0,np.nan)
    tables['action_transitions_pooled_within_fold.csv']=pooled
    tables['action_transitions_equal_seed_fold_mean.csv']=transition_table.groupby(['model','fold','from_action','to_action'])['conditional_probability'].mean().reset_index().groupby(['model','from_action','to_action'])['conditional_probability'].mean().reset_index()
    v2=pd.DataFrame(v2diags);comparisons=[]
    for (k,seed),part in v2.groupby(['fold','seed'],sort=True):
        transitions_n=int(part.transition_available.sum())
        comparisons.append(dict(model='DQN_V2',fold=k,seed=seed,switch_frequency=float(part.switch.sum()/transitions_n),
            high_distance_trade_switch_frequency=float(part.high_distance_switch.sum()/transitions_n),
            trade_target_distance=float(part.target_distance.mean()),trade_executed_movement=float(part.executed_movement.mean())))
    columns=['model','fold','seed','switch_frequency','high_distance_trade_switch_frequency','trade_target_distance','trade_executed_movement']
    comparison=pd.concat([stats[columns],pd.DataFrame(comparisons)],ignore_index=True)
    tables['v2_v3_mechanism_per_seed.csv']=comparison
    tables['v2_v3_mechanism_equal_fold_mean.csv']=comparison.groupby(['model','fold'])[columns[3:]].mean().groupby('model').mean().reset_index()
    pairs={}
    for a,b in PAIRS:
        value=paired_bootstrap(logs[a],logs[b],block_length=20,samples=1000,seed=42)
        tables[f'paired_{a}_vs_{b}.csv']=value;pairs[a+'_vs_'+b]=value.to_dict('records')
    summary=dict(VERDICT=result,classification=classification,DEVELOPMENT_COMPLETE='5/5',V3_PRIMARY_FITS='50/50',HOLD_ONLY_FITS='50/50',
        EXPERIMENT_INTEGRITY='PASS',expert_gate=expert,ensemble_gate=ensemble,legacy_guard=legacy,paired_statistics=pairs,
        classical_competitive=competitive,classical_comparisons=classical,HOLD_ONLY_CANDIDATE_ELIGIBLE=False,
        TECHNICAL_RERUNS=len(retry),RETRAINS_DUE_TO_PERFORMANCE=0,PERFORMANCE_SUMMARY_ACCESSED_DURING_FIT='NO',
        FINAL_CANDIDATE='V3_PRIMARY' if result=='GEN3_CANDIDATE_FOR_LOCKBOX' else 'NONE',
        evidence_label=m['interpretation'],manifest_hash=sha256(reg.MANIFEST),git_sha=m['git_sha'],seeds=list(reg.SEEDS),
        inherited_lambda={str(k):v for k,v in reg.INHERITED_LAMBDAS.items()},FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0,
        PUSH_STATUS='NOT_PUSHED',GO_NO_GO='READY_FOR_SEPARATE_2025_LOCKBOX_REVIEW' if result=='GEN3_CANDIDATE_FOR_LOCKBOX' else 'NO_GO',
        limitations=['2020-2024 post-development evidence is not independent confirmation.','50 seed/fold pairs are not50 independent market histories.',
            'Signed MaxDD bootstrap delta positive means less severe drawdown; absolute-DD gate delta positive means worse.',
            'Economic groups are endogenous; next-row returns include costs of that next action. No causal claim.',
            'HOLD mechanism excludes terminal cancellation; canonical performance includes it. Empty conditions are NA.',
            'Per-seed then per-fold equal-weight diagnostic means; no tuning from diagnostics.'])
    for name,table in tables.items():write_once(destination/name,table.to_csv(index=False,lineterminator='\n'))
    write_once(destination/'SUMMARY.json',canonical_json(summary));write_once(destination/'SOURCE_RECEIPTS.json',canonical_json(sources))
    write_once(destination/'FIT_REUSE_RETRY_MATRIX.json',canonical_json(dict(fits=completion['fits'],technical_reruns=retry,reused_sources=m['sources'])))
    hashes={p.name:sha256(p) for p in sorted(destination.iterdir()) if p.is_file() and p.name!='REPORT_HASHES.json'}
    write_once(destination/'REPORT_HASHES.json',canonical_json(hashes));return summary


def repeat_report():
    first=report(REPORT);second=report(reg.ROOT/'report_v1_repeat')
    a=reg.read(REPORT/'REPORT_HASHES.json');b=reg.read(reg.ROOT/'report_v1_repeat'/'REPORT_HASHES.json')
    if a!=b or first!=second:raise RuntimeError('Reporting reproducibility FAIL; interpretation blocked')
    write_once(reg.ROOT/'REPORT_REPRODUCIBILITY.json',canonical_json(dict(status='PASS',hashes=a,manifest_hash=sha256(reg.MANIFEST))))
    if first['VERDICT']=='GEN3_CANDIDATE_FOR_LOCKBOX':
        m=reg.frozen();lock=dict(manifest=m,manifest_hash=sha256(reg.MANIFEST),report_hashes=a,code_sha=m['git_sha'],
            method='V3_PRIMARY_ONLY',final_lambda=.0005,final_fit_status='NOT_RUN_SEPARATE_AUTHORIZATION_REQUIRED',
            G0='0.50 frozen AC +0.50 V3 executed stream; existing canonical smoothing',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)
        write_once(reg.ROOT/'GEN3_FINAL_METHOD_CANDIDATE_LOCK.json',canonical_json(lock))
    return first
