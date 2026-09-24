"""Deterministic Gen4 development report; invoked only after50 COMPLETE fits."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import gen4_execution as ex
from . import gen4_reporting as report
from .accounting import ledger_metrics
from .local_data import sha256,write_once
from .registry import RunRegistry,canonical_json
from .lockbox import guard_dates


def log_at(path):
    RunRegistry.verify(path);log=pd.read_csv(Path(path)/'trades.csv',float_precision='round_trip');guard_dates(log.date)
    return log


def provenance(meta,f):return dict(dataset_manifest_hash=meta['dataset_manifest_hash'],protocol_version=meta['protocol_version'],cost_mode=meta['cost_mode'],test_start=f['test_start'],test_end=f['test_end'])


def build(destination):
    destination=Path(destination);m=ex.frozen();fits=ex.require_fits(m);models={};metrics=[];params=[];fit_refs=[];test_refs=[]
    for k,f in enumerate(m['folds']):
        for seed in m['seeds']:
            p=ex.test_path(k,seed,m);log=log_at(p);meta=RunRegistry.verify(p)
            if str(pd.Timestamp(log.date.iloc[0]).date())!=f['test_start'] or str(pd.Timestamp(log.date.iloc[-1]).date())!=f['test_end']:raise ValueError('Gen4 calendar mismatch')
            models.setdefault('GEN4',{})[(k,seed)]=(log,provenance(meta,f));test_refs.append(dict(fold=k,seed=seed,path=str(p),completion_hash=sha256(p/'completion.json')))
            fp=ex.fit_path(k,seed,m);fit_refs.append(dict(fold=k,seed=seed,path=str(fp),checkpoint_hash=sha256(fp/'gate.pt')));par=ex.read(fp/'parameters.json')
            for feature,value in zip(par['feature_order']+['bias'],par['coefficients']+[par['bias']]):params.append(dict(fold=k,seed=seed,feature=feature,value=value,sign=int(np.sign(value)),absolute_magnitude=abs(value)))
            for name in ['G0_V3']+m['secondary_comparators']:
                src=ex.source_path(m['sources'][f'{k}_{name}_{seed}']);models.setdefault(name,{})[(k,seed)]=(log_at(src),provenance(RunRegistry.verify(src),f))
        for name in report.CLASSICAL:
            src=ex.source_path(m['sources'][f'{k}_{name}_42']);models.setdefault(name,{})[(k,42)]=(log_at(src),provenance(RunRegistry.verify(src),f))
    for name,records in models.items():
        for (k,seed),(log,meta) in sorted(records.items()):metrics.append(dict(model=name,fold=k,seed=seed,test_start=meta['test_start'],test_end=meta['test_end'],**ledger_metrics(log)))
    table=pd.DataFrame(metrics);proposed=table[table.model=='GEN4'].copy();base=table[table.model=='G0_V3'].copy()
    ex.o.check_final(ex.read(ex.o.MANIFEST)['final_experts'])
    technical=len(list(ex.ROOT.glob('fit_*/*/replacement.json')))+len(list(ex.ROOT.glob('test_*/*/replacement.json')))
    gate=report.success_gate(proposed,base,integrity=True,performance_retrains=0);verdict=report.verdict(gate)
    alpha=report.summarize_runs({key:log for key,(log,_) in models['GEN4'].items()})
    comparisons={};statistics={}
    for name in ['G0_V3']+m['secondary_comparators']:
        print('STATISTICS comparator='+name+'; fixed1000 paired bootstrap samples',flush=True)
        statistics[name]=report.statistics(models['GEN4'],models[name]);a,b=report.paired_metrics(proposed,table[table.model==name])
        comparisons[name]=dict(median_paired_deltas=(a[list(report.METRICS)]-b[list(report.METRICS)]).median().to_dict(),median_paired_absolute_drawdown_delta=float((a.max_drawdown.abs()-b.max_drawdown.abs()).median()))
    classical=report.classical_comparisons(proposed,{name:table[table.model==name].copy() for name in report.CLASSICAL})
    coefficients=pd.DataFrame(params)
    coeff_fold=coefficients.groupby(['fold','feature']).agg(mean=('value','mean'),std=('value','std'),positive_pair_fraction=('sign',lambda v:float((v>0).mean())),negative_pair_fraction=('sign',lambda v:float((v<0).mean()))).reset_index()
    coeff_summary={}
    for feature,part in coefficients.groupby('feature'):
        foldmeans=part.groupby('fold').value.mean()
        coeff_summary[feature]=dict(mean=float(part.value.mean()),std=float(part.value.std()),mean_absolute=float(part.absolute_magnitude.mean()),positive_pair_fraction=float((part.sign>0).mean()),negative_pair_fraction=float((part.sign<0).mean()),zero_pair_fraction=float((part.sign==0).mean()),positive_folds=int((foldmeans>0).sum()),negative_folds=int((foldmeans<0).sum()))
    diag=alpha['per_run_alpha'];diag['missing_context_fallback_frequency']=diag.warmup_rows/diag.mechanism_rows
    fallback=float(diag.groupby('fold').missing_context_fallback_frequency.mean().mean())
    primary_ci=statistics['G0_V3'].to_dict('records')
    summary=dict(VERDICT=verdict,EXPERIMENT_INTEGRITY='PASS',GATE_FITS='50/50',PRIMARY_COMPARISON='GEN4_vs_G0_V3',success_gate=gate,PRIMARY_PAIRED_CI95=primary_ci,
        alpha_summary=alpha['equal_fold_alpha_mean'],missing_context_fallback_frequency=fallback,coefficient_stability=coeff_summary,classical=classical,secondary_comparisons={k:v for k,v in comparisons.items() if k!='G0_V3'},G1_note=m['G1_note'],
        TECHNICAL_RERUNS=technical,RETRAINS_DUE_TO_PERFORMANCE=0,PERFORMANCE_SUMMARY_ACCESSED_DURING_FIT='NO',training_manifest_sha=sha256(ex.MANIFEST),OOF_manifest_sha=m['OOF_manifest_sha'],code_sha=m['git_sha'],FINAL_CANDIDATE='GEN4_RESIDUAL_METAGATE' if gate['passed'] else 'NONE',CANDIDATE_LOCK_PATH=str(ex.ROOT/'FINAL_METHOD_CANDIDATE_LOCK.json') if gate['passed'] else 'NONE',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0,PUSH_STATUS='NOT_PUSHED',EVIDENCE_LABEL=m['EVIDENCE_LABEL'],NEXT_GO_NO_GO='READY_FOR_SEPARATE_LOCKBOX_REVIEW' if gate['passed'] else 'NO_GO',limitations=['2020-2024 post-development evidence is not independent confirmation.','Fifty fold/seed pairs are not fifty independent market histories.','Inherited lambda provenance is retrospective; strict weight/scaler OOF does not imply historically available hyperparameter selection.','Paired bootstrap mean effects and median candidate gates are different estimands.','Coefficient signs are descriptive associations, not causal evidence.'])
    report.write_table(destination/'metrics.csv',table);report.write_table(destination/'alpha_per_run.csv',diag)
    report.write_table(destination/'alpha_per_fold.csv',alpha['per_fold_alpha'].reset_index());report.write_table(destination/'coefficients.csv',coefficients);report.write_table(destination/'coefficients_per_fold.csv',coeff_fold)
    for name,stats in statistics.items():report.write_table(destination/f'paired_statistics_{name}.csv',stats)
    write_once(destination/'SUMMARY.json',canonical_json(summary));write_once(destination/'SOURCE_IDENTITIES.json',canonical_json(dict(gates=fit_refs,evaluations=test_refs,comparators=m['sources'])))
    markdown='# Generation4 development report\n\nEvidence: POST_DEVELOPMENT_EXPLORATORY_EVIDENCE. No independent confirmation;2025 remains closed.\n\n```json\n'+canonical_json(summary)+'```\n'
    write_once(destination/'REPORT.md',markdown)
    hashes={p.name:sha256(p) for p in sorted(destination.iterdir()) if p.is_file() and p.name!='REPORT_HASHES.json'}
    write_once(destination/'REPORT_HASHES.json',canonical_json(hashes));return summary


def repeat_report():
    first=build(ex.ROOT/'report_v1');second=build(ex.ROOT/'report_v1_repeat')
    a=ex.read(ex.ROOT/'report_v1/REPORT_HASHES.json');b=ex.read(ex.ROOT/'report_v1_repeat/REPORT_HASHES.json')
    if a!=b or first!=second:raise ValueError('GEN4_TECHNICAL_FAILURE: report reproducibility mismatch')
    write_once(ex.ROOT/'REPORT_REPRODUCIBILITY.json',canonical_json(dict(status='PASS',hashes=a,training_manifest_sha=sha256(ex.MANIFEST))))
    if first['VERDICT']=='GEN4_CANDIDATE_FOR_LOCKBOX':
        m=ex.frozen();write_once(ex.ROOT/'FINAL_METHOD_CANDIDATE_LOCK.json',canonical_json(dict(method=m,training_manifest_sha=sha256(ex.MANIFEST),code_sha=m['git_sha'],gate_artifacts=ex.require_fits(m),report_hashes=a,report=first,FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0,final_lockbox_fit='NOT_AUTHORIZED_NOT_RUN')))
    return first
