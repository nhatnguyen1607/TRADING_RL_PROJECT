"""Deterministic saved-ledger Gen2 reporting; no training or lockbox path."""
import numpy as np
import pandas as pd
from .gen2_execution import (ROOT, MANIFEST, CANDIDATES, CLASSICAL, SEEDS, read,
    frozen_manifest, verify_source, selection_path, source_receipt, existing, key_fit)
from .local_data import write_once, sha256
from .registry import canonical_json, RunRegistry
from .metagate_pipeline import load_log
from .statistics import METRICS, paired_bootstrap, aggregate_metrics
from .accounting import ledger_metrics
from .gen2_dqn import target_gap
from .lockbox import guard_dates
from envs.trading_env import MultiAssetTradingEnv

REPORT = ROOT/'report_v1_deterministic'


def success_gate(left,right,*,validation_feasible,ensemble=False,expert_pass=True):
    keys=['fold','seed'];a=left.set_index(keys).sort_index();b=right.set_index(keys).sort_index()
    if len(a)!=50 or not a.index.equals(b.index) or a.index.duplicated().any():
        raise ValueError('Incomplete paired gate')
    if set(a.index)!= {(k,s) for k in range(5) for s in SEEDS}:raise ValueError('Wrong gate keys')
    if not np.isfinite(a[list(METRICS)].to_numpy()).all() or not np.isfinite(b[list(METRICS)].to_numpy()).all():
        raise ValueError('Nonfinite gate input')
    delta=a.sharpe-b.sharpe;byfold=delta.groupby(level='fold').median()
    dd=a.max_drawdown.abs().groupby(level='fold').median()-b.max_drawdown.abs().groupby(level='fold').median()
    criteria=dict(turnover=bool(a.turnover.median()<=1.05*b.turnover.median()) if ensemble else bool(a.turnover.median()<b.turnover.median()),
        cost=bool(a.transaction_cost.median()<=1.05*b.transaction_cost.median()) if ensemble else bool(a.transaction_cost.median()<b.transaction_cost.median()),
        paired_sharpe=bool(delta.median()>0),favorable_folds=bool((byfold>0).sum()>=3),
        aggregate_drawdown=bool(a.max_drawdown.abs().median()<=b.max_drawdown.abs().median()+.01),
        per_fold_drawdown=bool((dd<=.02).all()),validation_feasible=bool(validation_feasible),
        integrity=True,expert_gate=bool(expert_pass))
    return dict(criteria=criteria,passed=all(criteria.values()),median_paired_sharpe=float(delta.median()),
        favorable_folds=int((byfold>0).sum()),fold_median_paired_sharpe={str(k):float(v) for k,v in byfold.items()},
        fold_median_absolute_drawdown_deterioration={str(k):float(v) for k,v in dd.items()},
        median_paired_deltas={metric:float((a[metric]-b[metric]).median()) for metric in METRICS},
        median_levels_left={metric:float(a[metric].median()) for metric in METRICS},
        median_levels_right={metric:float(b[metric].median()) for metric in METRICS})


def diagnostic_rows(log,model,k,seed,lam):
    # Canonical raw targets identify the frozen eight categorical templates.
    dummy=object.__new__(MultiAssetTradingEnv);dummy.max_total_allocation=.70;dummy.n_assets=3;dummy.portfolio_templates=None
    templates=np.asarray(dummy._build_portfolios(),float)
    weights=np.stack(log.target_weights);distance=np.abs(weights[:,None,:]-templates[None,:,:]).sum(axis=2)
    actions=distance.argmin(axis=1)
    if (distance.min(axis=1)>1e-7).any():raise ValueError('Noncategorical DQN target')
    rows=[]
    for i,r in enumerate(log.itertuples()):
        d,t,p=target_gap(r.previous_weights,r.target_weights,r.executed_weights,cancelled=bool(r.terminal_order_cancelled))
        previous=int(actions[i-1]) if i else -1
        raw_switch=float(np.abs(weights[i]-weights[i-1]).sum()) if i else 0.
        rows.append(dict(model=model,fold=k,seed=seed,date=r.date,action=int(actions[i]),previous_action=previous,
            target_distance=d,executed_movement=t,P=p,P_zero=p==0,lambda_change=lam,
            potential_training_reward_contribution=-100*lam*p,inference_reward_contribution=0.,
            transaction_cost=r.cost_dollars,switch=bool(i and actions[i]!=previous),
            repeat=bool(i and actions[i]==previous),transition_available=bool(i),
            high_distance_switch=bool(i and raw_switch>.70),raw_target_switch_distance=raw_switch,
            cash_action=bool(np.abs(templates[actions[i]]).sum()==0)))
    return rows


def report():
    m=frozen_manifest();records=[];logs={};diagnostics=[];sources={};choices=[]
    for k in range(5):
        for c in CANDIDATES:
            for seed in SEEDS:
                fit=existing(key_fit(k,c,seed))
                if fit is None:raise ValueError('Expert matrix incomplete')
                sources[str(fit)]=source_receipt(fit)
        choice=read(selection_path(k));choices.append(choice)
        if choice['manifest_hash']!=sha256(MANIFEST):raise ValueError('Selection identity mismatch')
        for receipt in choice['source_receipts'].values():verify_source(receipt)
        index=read(ROOT/f'fold{k}_test_index.json')
        if len(index)!=45:raise ValueError('Incomplete fold test index')
        for row in index:
            p=verify_source(row);log=load_log(p);guard_dates(log.date)
            f=m['folds'][k]
            if str(log.date.iloc[0])[:10]!=f['test_start'] or str(log.date.iloc[-1])[:10]!=f['test_end']:
                raise ValueError('Wrong report calendar')
            met=ledger_metrics(log);model=row['model'];seed=row['seed']
            records.append(dict(model=model,fold=k,seed=seed,**met));sources[str(p)]=source_receipt(p)
            meta=RunRegistry.verify(p)
            provenance=dict(dataset_manifest_hash=meta['dataset_manifest_hash'],protocol_version=meta['protocol_version'],
                cost_mode=meta['cost_mode'],test_start=f['test_start'],test_end=f['test_end'])
            logs.setdefault(model,{})[(k,seed)]=(log,provenance)
            if model in ('DQN_V1','DQN_V2'):
                diagnostics.extend(diagnostic_rows(log,model,k,seed,0. if model=='DQN_V1' else choice['selected_lambda']))
    records=pd.DataFrame(records).sort_values(['model','fold','seed']).reset_index(drop=True)
    if len(records)!=225:raise ValueError('Expected 225 logical test runs')
    feasible=all(c['overall_success_eligible'] for c in choices)
    groups={name:records[records.model==name] for name in records.model.unique()}
    expert=success_gate(groups['DQN_V2'],groups['DQN_V1'],validation_feasible=feasible)
    ensemble=success_gate(groups['G0_V2'],groups['G0_V1'],validation_feasible=feasible,ensemble=True,expert_pass=expert['passed'])
    means=records.groupby(['model','fold'])[list(METRICS)].mean().reset_index()
    candidate=means[means.model=='G0_V2'].set_index('fold');classical=[]
    for name in CLASSICAL:
        base=means[means.model==name].set_index('fold')
        ds=float((candidate.sharpe-base.sharpe).mean());dr=float((candidate.total_return-base.total_return).mean())
        dd=float((candidate.max_drawdown.abs()-base.max_drawdown.abs()).mean())
        classical.append(dict(model=name,paired_mean_sharpe_delta=ds,paired_mean_return_delta=dr,
            paired_mean_absolute_drawdown_delta=dd,passed=ds>=-.05 and dr>=-.01 and dd<=.01))
    competitive=bool(candidate.total_return.mean()>=0 and all(r['passed'] for r in classical))
    joint=expert['passed'] and ensemble['passed']
    negative=expert['median_paired_sharpe']<=0 and ensemble['median_paired_sharpe']<=0
    classification=('RL_EXPERT_IMPROVED_AND_COMPETITIVE' if competitive else 'RL_EXPERT_IMPROVED_BUT_STILL_WEAK_VS_CLASSICAL') if joint else ('NEGATIVE_RESULT' if negative else 'NO_MEANINGFUL_EXPERT_IMPROVEMENT')
    verdict='GEN2_CANDIDATE_FOR_LOCKBOX' if joint else ('GEN2_NEGATIVE_RESULT' if negative else 'NO_GEN2_CANDIDATE')
    summary=dict(VERDICT=verdict,classification=classification,evidence_label=m['label'],
        interpretation='Generation 2 was designed after inspecting Phase-5 2020-2024 results; these are development evidence, not independent confirmation.',
        expert_gate=expert,ensemble_gate=ensemble,classical_competitive=competitive,classical_comparisons=classical,
        selections=[dict(fold=k,selected_lambda=c['selected_lambda'],FOLD_SELECTION_STATUS=c['FOLD_SELECTION_STATUS'],SELECTION_PURPOSE=c['SELECTION_PURPOSE']) for k,c in enumerate(choices)],
        folds_complete=5,seeds=SEEDS,new_expert_fits_complete=100,DQN_V1_fits_reused=50,AC_fits_reused=50,
        retrains_due_to_performance=0,FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0,
        manifest_hash=sha256(MANIFEST),git_sha=m['git_sha'],PUSH_STATUS='NOT_PUSHED',
        GO_NO_GO='READY_FOR_ONE_TIME_2025_REVIEW' if joint else 'NO_GO')
    tables={'per_run.csv':records,'per_fold.csv':means,'aggregate.csv':aggregate_metrics(records),
        'classical_comparisons.csv':pd.DataFrame(classical)}
    for model,base in [('DQN_V2','DQN_V1'),('G0_V2','G0_V1')]:
        # Recompute from saved ledgers on repeated report: never change statistics or precision.
        tables[f'paired_{model}_vs_{base}.csv']=paired_bootstrap(logs[model],logs[base],block_length=20,samples=1000,seed=42)
    diag=pd.DataFrame(diagnostics).sort_values(['model','fold','seed','date']);tables['action_and_gap_rows.csv']=diag
    summaries=[];frequencies=[];transitions=[]
    for model,group in diag.groupby('model',sort=True):
        for fold,part in [('ALL',group),*[(str(k),v) for k,v in group.groupby('fold',sort=True)]]:
            n=int(part.transition_available.sum())
            summaries.append(dict(model=model,fold=fold,mean_P=float(part.P.mean()),median_P=float(part.P.median()),
                P_q05=float(part.P.quantile(.05)),P_q25=float(part.P.quantile(.25)),P_q75=float(part.P.quantile(.75)),
                P_q95=float(part.P.quantile(.95)),P_max=float(part.P.max()),fraction_P_zero=float(part.P_zero.mean()),
                mean_potential_reward_contribution=float(part.potential_training_reward_contribution.mean()),
                inference_reward_contribution=0,mean_target_distance=float(part.target_distance.mean()),
                realized_turnover_mean=float(part.executed_movement.mean()),transaction_cost_total=float(part.transaction_cost.sum()),
                action_switch_frequency=float(part.switch.sum()/n),same_action_frequency=float(part.repeat.sum()/n),
                high_distance_switch_frequency=float(part.high_distance_switch.sum()/n),cash_action_frequency=float(part.cash_action.mean())))
            for action in range(8):frequencies.append(dict(model=model,fold=fold,action=action,count=int((part.action==action).sum()),frequency=float((part.action==action).mean())))
            for a in range(8):
                for b in range(8):
                    count=int(((part.previous_action==a)&(part.action==b)).sum())
                    transitions.append(dict(model=model,fold=fold,from_action=a,to_action=b,count=count,frequency=count/n))
    tables['regularizer_diagnostics.csv']=pd.DataFrame(summaries)
    tables['action_frequencies.csv']=pd.DataFrame(frequencies);tables['action_transitions.csv']=pd.DataFrame(transitions)
    for name,table in tables.items():write_once(REPORT/name,table.to_csv(index=False,lineterminator='\n'))
    write_once(REPORT/'SUMMARY.json',canonical_json(summary))
    write_once(REPORT/'SOURCE_RECEIPTS.json',canonical_json(sources))
    if joint:
        lock=dict(manifest_hash=sha256(MANIFEST),code_sha=m['git_sha'],final_lambda=choices[4]['selected_lambda'],
            final_selection_rule='FOLD4_VALIDATION_SELECTED_LAMBDA_NOT_OUTER_TEST_SELECTION',
            final_fit_status='NOT_RUN_SEPARATE_AUTHORIZATION_REQUIRED',expert_config=m['expert_config'],
            features=m['features'],environment=m['environment'],AC_identity={k:v for k,v in m['expert_sources'].items() if '_AC_' in k},
            G0='0.50 * frozen AC + 0.50 * Gen2 DQN',dataset_hash=m['dataset_hash'],
            dataset_manifest_hash=m['dataset_manifest_hash'],frozen_files=m['frozen_files'],
            seeds=SEEDS,FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)
        write_once(ROOT/'GEN2_FINAL_METHOD_CANDIDATE_LOCK.json',canonical_json(lock))
    hashes={p.name:sha256(p) for p in sorted(REPORT.iterdir()) if p.is_file() and p.name!='REPORT_HASHES.json'}
    write_once(REPORT/'REPORT_HASHES.json',canonical_json(hashes))
    return summary
