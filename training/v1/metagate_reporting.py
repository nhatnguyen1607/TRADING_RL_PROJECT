"""Reproducible development-only tables, diagnostics and preregistered decision."""
from pathlib import Path
from dataclasses import asdict
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .metagate_pipeline import ROOT,SEEDS,PANEL_HASH,registration,completed,load_log,inputs
from .registry import RunRegistry,canonical_json
from .local_data import sha256,write_once
from .statistics import paired_bootstrap,aggregate_metrics
from .accounting import ledger_metrics
from .lockbox import guard_dates

CORE=['DQN','AC','G0','G1','G2','G3','G4','G5']
CLASSICAL=['BuyHold','EqualWeight','RiskParity','MinVariance','VolTarget']
COMPARISONS=[('G1','G0'),('G2','G0'),('G3','G2'),('G4','G3'),('G5','G4'),('G5','G0'),('G5','G1')]


def extra_metrics(log):
    result=ledger_metrics(log)
    result['total_turnover']=float(log.turnover.sum())
    result['downside_deviation']=float(np.sqrt(np.mean(np.minimum(log.net_return,0)**2))*np.sqrt(252))
    result['calmar']=result['annualized_return']/abs(result['max_drawdown']) if result['max_drawdown']<0 else None
    return result


def decision_table(metrics,selections):
    out=[];base=metrics[metrics.model=='G0'].set_index(['fold','seed'])
    adaptive=metrics[metrics.model=='G1'].set_index(['fold','seed'])
    for variant in ('G2','G3','G4','G5'):
        g=metrics[metrics.model==variant].set_index(['fold','seed'])
        d0=g.sharpe-base.sharpe;d1=g.sharpe-adaptive.sharpe
        checks=dict(positive_median_sharpe_vs_G0=bool(d0.median()>0),positive_median_sharpe_vs_G1=bool(d1.median()>0),
            positive_folds_vs_G0=bool((d0.groupby('fold').median()>0).sum()>=3),
            positive_folds_vs_G1=bool((d1.groupby('fold').median()>0).sum()>=3),
            turnover=bool(g.turnover.median()<=1.15*base.turnover.median()+1e-15),
            drawdown=bool(g.max_drawdown.abs().median()<=base.max_drawdown.abs().median()+.01),
            validation_feasible=all(s['variants'][variant]['selected']['feasible'] for s in selections),
            integrity=True)
        out.append(dict(model=variant,**checks,passes=all(checks.values()),
            median_sharpe=float(g.sharpe.median()),median_sortino=float(g.sortino.median()),
            median_turnover=float(g.turnover.median()),median_abs_drawdown=float(g.max_drawdown.abs().median()),
            median_delta_G0=float(d0.median()),median_delta_G1=float(d1.median())))
    return pd.DataFrame(out)


def choose_final(decision):
    candidates=decision[decision.passes]
    if candidates.empty:return None
    tied=candidates[candidates.median_sharpe>=candidates.median_sharpe.max()-.03]
    return tied.sort_values(['median_sortino','median_turnover','median_abs_drawdown','model'],ascending=[False,True,True,True]).iloc[0].model


def reprice(log,fee):
    guard_dates(log.date)
    r=(1+log.gross_return.to_numpy())*(1-fee*log.turnover.to_numpy())-1
    equity=10000*np.cumprod(1+r);previous=np.r_[10000,equity[:-1]]
    out=log.copy();out['previous_value']=previous;out['next_value']=equity;out['net_return']=r
    out['cost_fraction']=fee*log.turnover.to_numpy()
    out['cost_dollars']=previous*(1+log.gross_return.to_numpy())*out.cost_fraction
    return out


def read_statistics(path):
    """Preserve binary floats written by pandas across cold/warm report paths."""
    return pd.read_csv(path, float_precision='round_trip')


def report(root=ROOT, output_root=None):
    root=Path(root);reg=registration(root);_,folds,active=inputs()
    output=Path(output_root) if output_root is not None else root/'report_v2_deterministic'
    if output.resolve()==root.resolve():raise ValueError('Use a versioned report namespace')
    records=[];logs={};paths={};alpha=[];selections=[];interpretation=[]
    for fold in folds:
        k=fold['fold_id'];selections.append(json.loads((root/'configs'/f'fold{k}_selection.json').read_text()))
        for model in CORE+CLASSICAL:
            for seed in SEEDS if model in CORE else [42]:
                name=f'fold{k}_{model}_seed{seed}' if model in CORE else f'fold{k}_{model}_deterministic'
                path=completed(root/'test'/name)
                if path is None:raise ValueError('Incomplete matrix: '+name)
                meta=RunRegistry.verify(path);log=load_log(path);guard_dates(log.date)
                if meta['config']['dataset_hash']!=PANEL_HASH:raise ValueError('Wrong panel provenance')
                if pd.Timestamp(log.date.iloc[0])!=pd.Timestamp(fold['test_start']) or pd.Timestamp(log.date.iloc[-1])!=pd.Timestamp(fold['test_end']):
                    raise ValueError('Wrong test dates')
                records.append(dict(model=model,fold=k,seed=seed,**extra_metrics(log)))
                provenance=dict(dataset_manifest_hash=meta['dataset_manifest_hash'],protocol_version='v1_causal',
                    cost_mode=meta['cost_mode'],test_start=fold['test_start'],test_end=fold['test_end'])
                logs.setdefault(model,{})[(k,seed)]=(log,provenance);paths[(model,k,seed)]=str(path)
                if model.startswith('G'):
                    a=log.bounded_alpha.to_numpy();change=log.delta_alpha.to_numpy()
                    alpha.append(dict(model=model,fold=k,seed=seed,mean_alpha=float(a.mean()),std_alpha=float(a.std()),
                        mean_abs_delta=float(np.abs(change).mean()),boundary_hit_rate=float(((a<=.25000001)|(a>=.74999999)).mean()),
                        AC_preference=float((a>.5).mean()),DQN_preference=float((a<.5).mean()),
                        near_half_fraction=float((np.abs(a-.5)<.01).mean())))
                    if (path/'interpretation.json').exists():
                        explanation=json.loads((path/'interpretation.json').read_text())
                        kind='M0_coefficient' if 'coefficients' in explanation else 'M1_abs_logit_sensitivity'
                        values=explanation.get('coefficients',explanation.get('mean_abs_logit_sensitivity'))
                        for feature,value in zip(explanation['features'],values):
                            interpretation.append(dict(model=model,fold=k,seed=seed,kind=kind,feature=feature,value=value))
                        if 'intercept' in explanation:
                            interpretation.append(dict(model=model,fold=k,seed=seed,kind=kind,feature='INTERCEPT',value=explanation['intercept']))
        # Check the actual checkpoint/stream references, not just equal price dates.
        for seed in SEEDS:
            refs=RunRegistry.verify(paths[('G0',k,seed)])['config']['expert_refs']
            for variant in ('G1','G2','G3','G4','G5'):
                if RunRegistry.verify(paths[(variant,k,seed)])['config']['expert_refs']!=refs:
                    raise ValueError('Unpaired expert stream identities')
    metrics=pd.DataFrame(records);alpha=pd.DataFrame(alpha)
    def csv(name,frame):write_once(output/name,frame.to_csv(index=False,lineterminator='\n'))
    csv('metrics/all_runs.csv',metrics)
    summary=aggregate_metrics(metrics);csv('metrics/aggregate.csv',summary)
    csv('tables/table01_experts_classical.csv',summary[summary.model.isin(['DQN','AC']+CLASSICAL)])
    csv('tables/table02_G0_G5.csv',summary[summary.model.str.startswith('G')])
    per_fold=metrics.groupby(['model','fold']).median(numeric_only=True).reset_index()
    csv('tables/table03_per_fold.csv',per_fold)
    csv('tables/table04_seed_dispersion.csv',metrics.groupby(['model','fold']).std(numeric_only=True).reset_index())
    csv('tables/table08_cost_turnover.csv',metrics[['model','fold','seed','turnover','total_turnover','transaction_cost']])
    csv('tables/table09_alpha.csv',alpha)
    csv('diagnostics/context_coefficients_and_sensitivity.csv',pd.DataFrame(interpretation))
    paired=[]
    for a,b in COMPARISONS:
        dest=output/'statistics'/f'{a}_vs_{b}.csv'
        source=root/'statistics'/f'{a}_vs_{b}.csv'
        if dest.exists():table=read_statistics(dest)
        elif source.exists():
            table=read_statistics(source);csv(str(dest.relative_to(output)),table)
        else:
            table=paired_bootstrap(logs[a],logs[b],**reg['bootstrap']);csv(str(dest.relative_to(output)),table)
        table=table.assign(comparison=a+'_vs_'+b);paired.append(table)
        print(f'Paired statistics {a} vs {b}: complete',flush=True)
    paired=pd.concat(paired,ignore_index=True)
    csv('tables/table05_G5_vs_G0.csv',paired[paired.comparison=='G5_vs_G0'])
    csv('tables/table06_G5_vs_G1.csv',paired[paired.comparison=='G5_vs_G1'])
    csv('tables/table07_incremental.csv',paired[paired.comparison.isin(['G2_vs_G0','G3_vs_G2','G4_vs_G3','G5_vs_G4'])])
    decision=decision_table(metrics,selections);csv('tables/table10_decision_gate.csv',decision)
    final=choose_final(decision)
    friction=[]
    for model in ('G0','G1','G2','G3','G4','G5'):
        for (fold,seed),(log,_) in logs[model].items():
            for fee in reg['cost_sensitivity']:
                friction.append(dict(model=model,fold=fold,seed=seed,fee=fee,**extra_metrics(reprice(log,fee))))
    csv('diagnostics/friction_fixed_targets.csv',pd.DataFrame(friction))
    evidence=[]
    for base in ('G0','G1'):
        p=paired[(paired.comparison=='G5_vs_'+base)&(paired.metric=='sharpe')].iloc[0]
        a=metrics[metrics.model=='G5'].set_index(['fold','seed']);b=metrics[metrics.model==base].set_index(['fold','seed'])
        difference=a.sharpe-b.sharpe;positive=int((difference.groupby('fold').median()>0).sum())
        safe=bool(decision.loc[decision.model=='G5',['turnover','drawdown']].all(axis=1).iloc[0])
        level='STRONG' if p.delta>0 and p.ci_low>0 and positive>=3 and safe else 'SUPPORTIVE' if p.delta>0 and difference.median()>0 and positive>=3 and safe else 'NEGATIVE' if p.delta<0 and difference.median()<0 and p.ci_high<0 else 'INSUFFICIENT'
        evidence.append(dict(comparison='G5_vs_'+base,delta=float(p.delta),ci=[float(p.ci_low),float(p.ci_high)],
            favorable_folds=positive,turnover_delta=float((a.turnover-b.turnover).median()),
            absolute_drawdown_delta=float((a.max_drawdown.abs()-b.max_drawdown.abs()).median()),evidence=level))
    write_once(output/'statistics/EVIDENCE_LEVELS.json',canonical_json(evidence))
    figures(output,metrics,alpha,paired,logs)
    if final:
        last=selections[-1]['variants'][final]
        lock=dict(selected_G_variant=final,gate_architecture=last['config']['architecture'],gate_features=reg['features'],
            final_fit_settings=last['config'],fold_settings=[s['variants'][final]['config'] for s in selections],
            expert_settings=reg['expert'],alpha_bounds=reg['alpha_bounds'],environment=reg['environment'],
            relation_configuration='FROZEN_PANEL_60_MIN20_CHANGE20_DOWNSIDE5',folds=folds,seeds=SEEDS,
            dataset_hash=PANEL_HASH,preregistration_hash=sha256(root/'METAGATE_PREREGISTRATION.json'),
            code_sha=RunRegistry.verify(paths[(final,4,42)])['git_sha'],selection_rule=reg['final_setting_rule'],
            decision=decision[decision.model==final].to_dict('records'),
            source_selection_hashes={str(root/'configs'/f'fold{k}_selection.json'):sha256(root/'configs'/f'fold{k}_selection.json') for k in range(5)},
            lockbox_strategy_metric_access_count=0,lockbox_evaluated=False)
        write_once(output/'FINAL_METHOD_CANDIDATE_LOCK.json',canonical_json(lock))
    all_completions=[p for area in ('expert_streams','validation','test') for p in (root/area).rglob('completion.json')]
    failures=[];checkpoints={};trainings=0;gates=0
    for receipt in all_completions:
        meta=RunRegistry.verify(receipt.parent)
        if meta['status']=='FAILED':failures.append(str(receipt.parent));continue
        if (receipt.parent/'checkpoint.pt').exists():
            checkpoints[str(receipt.parent/'checkpoint.pt')]=sha256(receipt.parent/'checkpoint.pt')
            if meta['model'] in ('DQN','AC'):trainings+=1
            else:gates+=1
    verdict='READY_FOR_FINAL_LOCKBOX' if final else 'NEGATIVE_RESULT' if all(e['evidence']=='NEGATIVE' for e in evidence) else 'NO_CANDIDATE_FOR_LOCKBOX'
    receipt=dict(verdict=verdict,source_statistics_hashes={str(p):sha256(p) for p in (root/'statistics').glob('*_vs_*.csv')},code_heads=sorted({RunRegistry.verify(Path(p))['git_sha'] for p in paths.values()}),
        authoritative_panel_hash=PANEL_HASH,preregistration_hash=sha256(root/'METAGATE_PREREGISTRATION.json'),
        folds=folds,seeds=SEEDS,expert_trainings=trainings,gate_trainings=gates,completed_test_runs=len(records),
        failed_runs=failures,replacements=[str(p) for p in root.rglob('replacement.json')],checkpoint_hashes=checkpoints,
        primary_cost=.001,lockbox_strategy_metric_access_count=0,lockbox_performance_inspected=False,
        selected_final_candidate=final,final_candidate_hash=sha256(output/'FINAL_METHOD_CANDIDATE_LOCK.json') if final else None,
        evidence=evidence,table_hashes={str(p):sha256(p) for p in (output/'tables').glob('*.csv')},G6_EVIDENCE_STATUS='BLOCKED_BY_OPTIONS_PROVENANCE')
    write_once(output/'PHASE5_DEVELOPMENT_RECEIPT.json',canonical_json(receipt))
    print(canonical_json(dict(verdict=verdict,selected=final,test_runs=len(records),lockbox_access=0)))


def figures(root,metrics,alpha,paired,logs):
    directory=root/'figures';directory.mkdir(parents=True,exist_ok=True)
    def save(name):
        path=directory/(name+'.png')
        if path.exists():plt.close();return
        plt.tight_layout();plt.savefig(path,dpi=140);plt.close()
    med=metrics.groupby('model').median(numeric_only=True)
    plt.figure(figsize=(9,5))
    for model,g in metrics.groupby('model'):
        means=g.groupby('fold').sharpe.median();plt.plot(means.index+2020,means.values,label=model)
    plt.legend(fontsize=7,ncol=3);plt.ylabel('Median development Sharpe');save('development_fold_performance')
    plt.figure(figsize=(8,5));plt.scatter(-med.max_drawdown,med.sharpe)
    for model,row in med.iterrows():plt.annotate(model,(-row.max_drawdown,row.sharpe))
    plt.xlabel('Absolute maximum drawdown');plt.ylabel('Median Sharpe');save('sharpe_vs_drawdown')
    med.turnover.plot.bar(figsize=(9,5),ylabel='Median daily L1 turnover');save('turnover_comparison')
    metrics.boxplot(column='sharpe',by='model',figsize=(10,5));plt.suptitle('Development fold/seed dispersion');save('seed_dispersion')
    for k in range(5):
        plt.figure(figsize=(10,4))
        for model in ('G2','G3','G4','G5'):
            log=logs[model][(k,42)][0];plt.plot(pd.to_datetime(log.date),log.bounded_alpha,label=model)
        plt.legend();plt.ylabel('Alpha (prespecified seed42 example)');save(f'alpha_fold{k}')
        for kind in ('equity','drawdown'):
            plt.figure(figsize=(10,4))
            for model in ('G0','G1','G5'):
                l=logs[model][(k,42)][0];v=l.next_value.to_numpy()
                if kind=='drawdown':v=v/np.maximum.accumulate(np.r_[10000,v])[1:]-1
                plt.plot(pd.to_datetime(l.date),v,label=model)
            plt.legend();plt.ylabel(kind+' (prespecified seed42)');save(f'{kind}_fold{k}')
    for field,name in [('bounded_alpha','alpha_distribution'),('delta_alpha','alpha_switching_distribution')]:
        plt.figure(figsize=(9,5))
        for model in ('G2','G3','G4','G5'):
            values=np.concatenate([l[field].to_numpy() for l,_ in logs[model].values()])
            plt.hist(values,bins=40,alpha=.4,label=model,density=True)
        plt.legend();save(name)
    plt.figure(figsize=(9,5));p=paired[paired.metric=='sharpe']
    positions=np.arange(len(p));plt.scatter(positions,p.delta)
    plt.vlines(positions,p.ci_low,p.ci_high);plt.xticks(positions,p.comparison)
    plt.axhline(0,color='black');plt.xticks(rotation=25);plt.ylabel('Paired mean Sharpe delta / 95% CI');save('paired_delta')
    # Descriptive association only; no selection from test diagnostics.
    points=[]
    from .metagate_pipeline import market_context
    panel,_,_=inputs();market=market_context(panel)
    for log,_ in logs['G5'].values():
        points.append(pd.DataFrame(dict(alpha=log.bounded_alpha.to_numpy(),
            corr=market.loc[pd.DatetimeIndex(log.decision_cutoff),'corr_SPY_TLT'].to_numpy())))
    p=pd.concat(points);plt.figure(figsize=(8,5));plt.scatter(p['corr'],p.alpha,s=2,alpha=.15)
    plt.xlabel('Causal SPY-TLT correlation');plt.ylabel('G5 alpha (descriptive association)');save('relation_context_diagnostics')
