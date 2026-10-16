"""Frozen-log diagnostics only. No checkpoint load, policy query or candidate run."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from docs.research.options_notrade_closure_20261015.ANALYZE import marked,compare,spans
from training.repair.options_sf_e2e_verify import load
from training.repair.options_cap_study import write,csv
from training.repair.options_v2 import verify_hashes
from training.v1.local_data import sha256
from training.v1.accounting import ledger_metrics

DOC=Path('docs/research/options_signal_audit_20261016')
OLD=Path('docs/research/options_outer_notrade_20261011')
CLOSURE=Path('docs/research/options_notrade_closure_20261015')
MODELS=['Fixed50_50','Constant15','MetaCap0.15','OptionsEnsemble','CostBreakEvenHold15']

def labels(log):
    """Descriptive bins fixed before grouping: zero-sign past SPY return only.
    Not predictors selected by search; no quantile or volatility threshold fitted.
    """
    r=np.stack(log.execution_prices)[:,0]/np.stack(log.previous_prices)[:,0]-1
    # No pre-fold history is silently fabricated. Warmup is reported separately.
    past=pd.Series(r).shift(1).rolling(20,min_periods=20).sum().to_numpy()
    return np.where(np.isnan(past),'WARMUP',np.where(past>0,'PRIOR20_SPY_UP',np.where(past<0,'PRIOR20_SPY_DOWN','PRIOR20_SPY_FLAT')))

def run(out):
    start=time.perf_counter();protected=json.loads((CLOSURE/'INPUT_MANIFEST.json').read_text())
    protected.update(json.loads((CLOSURE/'OUTPUT_MANIFEST.json').read_text()))
    protected[str(CLOSURE/'OUTPUT_MANIFEST.json')]=sha256(CLOSURE/'OUTPUT_MANIFEST.json');verify_hashes(protected)
    man=pd.read_csv(OLD/'LOG_MANIFEST.csv');assert set(man.group)=={'development'}
    records=[];days=[];episodes=[];signals=[];sources=[]
    for (fold,seed),g in man.groupby(['fold','seed']):
        logs={}
        for row in g.itertuples():
            assert sha256(row.path)==row.sha256;logs[row.model]=load(row.path);marked(logs[row.model]);sources.append(row._asdict())
        assert set(logs)==set(MODELS);base=logs['Fixed50_50'];regime=labels(base)
        hold=logs['CostBreakEvenHold15'];mask=abs(np.stack(hold.trade_dollars)).sum(axis=1)<=1e-8
        for i,j in spans(mask):
            np.testing.assert_array_equal(np.stack(hold.units_after.iloc[i:j+1]),np.repeat([hold.units_before.iloc[i]],j-i+1,axis=0))
            episodes.append(dict(fold=fold,seed=seed,start=hold.date.iloc[i],end=hold.date.iloc[j],sessions=j-i+1,
                reasons=json.dumps(hold.reason.iloc[i:j+1].value_counts().to_dict()),terminal_sessions=int(hold.terminal_order_cancelled.iloc[i:j+1].sum()),
                units=json.dumps(hold.units_after.iloc[i]),cash=float(hold.cash_after.iloc[i]),
                candidate_net_return=float(hold.next_value.iloc[j]/hold.previous_value.iloc[i]-1),
                meta_net_return=float(logs['MetaCap0.15'].next_value.iloc[j]/logs['MetaCap0.15'].previous_value.iloc[i]-1),right_censored=j==len(hold)-1))
        for model in MODELS:
            x=logs[model];z=marked(x);records.append(dict(fold=fold,seed=seed,model=model,**ledger_metrics(x),gross_compounded_wealth=z['gross_wealth']))
        # All ten unordered contrasts; sign follows listed model order, with Meta-Constant explicitly included.
        for ai,model in enumerate(MODELS):
            for comparator in MODELS[:ai]:
                x,y=logs[model],logs[comparator];d,_,_=compare(x,y)
                d.insert(0,'comparator',comparator);d.insert(0,'model',model);d.insert(0,'seed',seed);d.insert(0,'fold',fold);d['regime']=regime
                d['no_trade_hold']=mask;days.append(d)
        meta=logs['MetaCap0.15'];constant=logs['Constant15'];opt=logs['OptionsEnsemble']
        paired=meta.net_return.to_numpy()-constant.net_return.to_numpy()
        # beta[t] is chosen before the return interval AFTER its execution at close t.
        # Current-row return would be the wrong alignment for action predictive diagnostics.
        for i in range(len(meta)-1):
            beta=float(meta.beta.iloc[i]);direction=np.array(opt.target_weights.iloc[i])-np.array(base.target_weights.iloc[i])
            next_asset_return=np.array(base.execution_prices.iloc[i+1])/np.array(base.previous_prices.iloc[i+1])-1
            signals.append(dict(fold=fold,seed=seed,decision_date=meta.decision_cutoff.iloc[i],execution_date=meta.date.iloc[i],
                outcome_date=meta.date.iloc[i+1],beta=beta,beta_deviation_from_constant=beta-.15,
                beta_at_cap=beta>=.15-1e-12,score_gap=float(meta.score_gap.iloc[i]),
                next_branch_gross_advantage=float(opt.gross_return.iloc[i+1]-base.gross_return.iloc[i+1]),
                next_branch_net_advantage=float(opt.net_return.iloc[i+1]-base.net_return.iloc[i+1]),
                marginal_direction_next_return=float(direction@next_asset_return),
                beta_deviation_direction_return=float((beta-.15)*(direction@next_asset_return)),
                meta_minus_constant_next_net_return=float(paired[i+1]),
                target_l1_meta_constant=float(abs(np.array(meta.target_weights.iloc[i])-np.array(constant.target_weights.iloc[i])).sum()),
                regime=regime[i]))
    frame=pd.DataFrame(records);daily=pd.concat(days,ignore_index=True);signal=pd.DataFrame(signals)
    csv(out/'PER_FOLD_SEED.csv',frame);csv(out/'DAILY_PAIRWISE.csv',daily);csv(out/'HOLD_EPISODES.csv',pd.DataFrame(episodes));csv(out/'SIGNAL_DAILY.csv',signal)
    sums=['gross_dollar_pnl_gap','fee_saving','daily_wealth_gap_increment','spy_pnl_gap','sh_pnl_gap','tlt_pnl_gap','gross_log_gap','fee_log_gap']
    for filename,keys in [('PAIRWISE_PER_FOLD_SEED',['model','comparator','fold','seed']),('MONTH_CONTRIBUTIONS',['model','comparator','fold','seed','month']),('REGIME_CONTRIBUTIONS',['model','comparator','fold','seed','regime']),('HOLD_CONTRIBUTIONS',['model','comparator','fold','seed','no_trade_hold'])]:
        v=daily.groupby(keys).agg(**{c:(c,'sum') for c in sums},sessions=('date','size')).reset_index();csv(out/(filename+'.csv'),v)
    aggregate=[]
    for (fold,seed),s in signal.groupby(['fold','seed']):
        def corr(x,y):return float(x.corr(y)) if x.std()>0 and y.std()>0 else None
        aggregate.append(dict(fold=fold,seed=seed,aligned_pairs=len(s),cap_fraction=s.beta_at_cap.mean(),beta_mean=s.beta.mean(),
            target_l1_meta_constant=s.target_l1_meta_constant.mean(),
            corr_beta_next_branch_net=corr(s.beta,s.next_branch_net_advantage),
            corr_score_next_branch_net=corr(s.score_gap,s.next_branch_net_advantage),
            beta_deviation_direction_return_sum=s.beta_deviation_direction_return.sum(),
            next_net_difference_sum=s.meta_minus_constant_next_net_return.sum(),
            scope='descriptive already-seen paths; NOT options-feature incremental information test',
            input_manifest=str(OLD/'LOG_MANIFEST.csv')))
    csv(out/'SIGNAL_DIAGNOSTIC.csv',pd.DataFrame(aggregate))
    # Verify prior published diagnostics without changing them.
    old=pd.read_csv(CLOSURE/'ALLOCATION_PER_FOLD_SEED.csv')
    nm=daily[(daily.model=='CostBreakEvenHold15')&(daily.comparator=='MetaCap0.15')].groupby(['fold','seed'])[sums].sum()
    for r in old.itertuples():
        x=nm.loc[(r.fold,r.seed)]
        for left,right in [('gross_dollar_pnl_gap','gross_pnl_gap'),('fee_saving','fee_saving'),('daily_wealth_gap_increment','wealth_gap')]:np.testing.assert_allclose(x[left],getattr(r,right),atol=1e-8)
    episode=next(r for r in episodes if r['fold']==0 and r['seed']==33 and r['sessions']==118)
    assert episode['terminal_sessions']==1 and json.loads(episode['reasons'])=={'HOLD':117,'TERMINAL':1}
    write(out/'CLOSURE_CROSSCHECK.json',dict(numeric_discrepancies=0,long_hold=episode,
        wording_corrections=['118 no-order sessions comprise117 HOLD plus1 TERMINAL; right-censored, not118 discretionary decisions',
            'prior report says independent folds in one sentence; these are separately reset development windows, NOT statistically independent histories'],
        code_references=['training/repair/options_outer_notrade.py:40-54','training/repair/self_financing.py:5-44']))
    csv(out/'LOG_INPUTS.csv',pd.DataFrame(sources));verify_hashes(protected)
    write(out/'PROTECTED.json',protected);write(out/'DIAGNOSTIC_RECEIPT.json',dict(seconds=time.perf_counter()-start,logs=len(man),candidate_days=1265,aligned_signal_pairs=len(signal),
        protected_paths=len(protected),old_results='MATCH',evaluated_new_policy=False,trained=False))
    print(pd.DataFrame(aggregate).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DOC);a=p.parse_args();run(a.output)
