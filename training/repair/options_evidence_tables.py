"""Derived diagnostic tables only; never performs candidate selection."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import options_evidence as d
from training.repair.options_cap_study import SOURCE,csv,write
from training.v1.statistics import METRICS

def tables(root,out):
    panel,*_=d.o.load(SOURCE);daily=pd.read_csv(root/'SCORE_DIAGNOSTIC.csv');rows=[]
    for fold in d.FOLDS:
        for seed in d.o.SEEDS:
            logs={m:d.load_log(root/'logs'/f'fold{fold["fold"]}_{m}_seed{seed}.csv') for m in d.BASES}
            a,b,m=logs['Fixed50_50'],logs['OptionsEnsemble'],logs['MetaCap0.15'];e=d.o.environment(panel,fold['start'],fold['end'],seed,'tables');previous_beta=.15
            for i,r in m.iterrows():
                bw=np.asarray(a.iloc[i].executed_weights);ow=np.asarray(b.iloc[i].executed_weights);w=np.asarray(r.previous_weights);e.weights=w
                old_target=(1-previous_beta)*bw+previous_beta*ow
                conditional_old_fee=.001*abs(e._smooth_target_weights(old_target)-w).sum()
                terminal=bool(r.terminal_order_cancelled);switch_fee=0. if terminal else r.cost_fraction-conditional_old_fee
                target=np.asarray(r.target_weights);executed=np.asarray(r.executed_weights);direction=ow-bw;denom=direction@direction
                projection=float((executed-bw)@direction/denom) if denom>1e-20 else np.nan
                residual=float(np.linalg.norm(executed-((1-projection)*bw+projection*ow))) if denom>1e-20 else 0.
                rows.append(dict(fold=fold['fold'],seed=seed,date=r.date,net_return_base=a.iloc[i].net_return,net_return_options=b.iloc[i].net_return,
                    net_return_meta=r.net_return,options_minus_base_net=b.iloc[i].net_return-a.iloc[i].net_return,
                    cost_base=a.iloc[i].cost_dollars,cost_options=b.iloc[i].cost_dollars,cost_meta=r.cost_dollars,
                    turnover_base=a.iloc[i].turnover,turnover_options=b.iloc[i].turnover,turnover_meta=r.turnover,
                    beta_projection=projection,projection_residual=residual,
                    target_weights=json.dumps(target.tolist()),executed_weights=json.dumps(executed.tolist()),
                    risky_capacity_block=bool((w+np.clip(target-w,-.05,.05)).sum()>.7+1e-12) and not terminal,
                    conditional_switch_cost=switch_fee*r.previous_value*(1+r.gross_return)))
                previous_beta=r.outer_beta
    extra=pd.DataFrame(rows);extra['date']=pd.to_datetime(extra.date);daily['date']=pd.to_datetime(daily.date);daily=daily.merge(extra,on=['fold','seed','date'],validate='one_to_one')
    csv(out/'BETA_COST_DAILY.csv',daily)
    stats=[]
    for (fold,seed),g in daily.groupby(['fold','seed']):
        stats.append(dict(fold=fold,seed=seed,sessions=len(g),beta_mean=g.beta_after_cap.mean(),beta_min=g.beta_after_cap.min(),beta_max=g.beta_after_cap.max(),cap_hits=int(g.cap_hit.sum()),cap_fraction=g.cap_hit.mean(),capped_nonpositive_score=int(((g.score_gap<=0)&g.cap_hit).sum()),positive_score=int(g.score_options_better.sum()),positive_window_net=int(g.window_options_net_better.sum()),delta_blocks=int(g.delta_block.sum()),risky_capacity_blocks=int(g.risky_capacity_block.sum()),smoothing_l1=g.smoothing_l1.sum(),conditional_switch_cost=g.conditional_switch_cost.sum()))
    csv(out/'BETA_COST_BY_FOLD_SEED.csv',pd.DataFrame(stats))
    result=pd.read_csv(root/'PER_FOLD_SEED.csv');paired=pd.read_csv(root/'PAIRED.csv')
    csv(out/'PAIRED_PER_SEED.csv',paired.groupby(['model','comparator','seed'])[list(METRICS)].mean().reset_index())
    csv(out/'SORTINO_RMS.csv',result.groupby(['model','seed']).sortino_target_rms.mean().reset_index())
    attr=pd.read_csv(root/'ATTRIBUTION_DAILY.csv');group=attr.groupby(['model','comparator','fold','seed'])[['signal_log_gap','smoothing_log_gap','cost_log_gap']].sum().reset_index();cash=[]
    for r in group.itertuples():
        a=result[(result.model==r.model)&(result.fold==r.fold)&(result.seed==r.seed)].iloc[0];b=result[(result.model==r.comparator)&(result.fold==r.fold)&(result.seed==r.seed)].iloc[0]
        lg=np.log(a.final_wealth/b.final_wealth);gap=a.final_wealth-b.final_wealth;factor=gap/lg if abs(lg)>1e-14 else b.final_wealth
        cash.append(dict(wealth_gap=gap,signal_dollar_allocation=factor*r.signal_log_gap,smoothing_dollar_allocation=factor*r.smoothing_log_gap,cost_dollar_allocation=factor*r.cost_log_gap))
    csv(out/'ATTRIBUTION_BY_FOLD_SEED.csv',pd.concat([group,pd.DataFrame(cash)],axis=1))
    # Concrete changed action, not just a synthetic policy demonstration.
    trace=pd.read_csv(root/'ACCOUNT_TRACE.csv');x=trace[(trace.fold==0)&(trace.seed==11)&(trace.ensemble=='MetaCap0.15')&(trace.model=='DQN')].reset_index(drop=True)
    a=d.load_log(root/'logs/fold0_DQN_seed11.csv');idx=np.flatnonzero(x.action.to_numpy()!=a.action_index.to_numpy());i=int(idx[0])
    write(out/'ACCOUNT_EXAMPLE.json',dict(feedback=x.iloc[i].to_dict(),offline=a.iloc[i][['date','decision_cutoff','previous_weights','action_index','target_weights','executed_weights']].to_dict(),meaning='First DQN action difference for this fold/seed/mode; same frozen weights and market state'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();tables(a.diagnostic,a.output)
