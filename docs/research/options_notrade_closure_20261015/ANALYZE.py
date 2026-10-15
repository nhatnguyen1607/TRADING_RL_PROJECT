"""Read-only arithmetic on frozen development logs. No policy/agent evaluation."""
import argparse,json,time,platform
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair.options_sf_e2e_verify import load
from training.repair.options_cap_study import write,csv
from training.repair.options_v2 import verify_hashes
from training.v1.local_data import sha256
from training.v1.accounting import ledger_metrics

DOC=Path('docs/research/options_notrade_closure_20261015')
OLD=Path('docs/research/options_outer_notrade_20261011')
NAME='CostBreakEvenHold15'

def marked(x):
    """Verify cash/units and returns without re-querying or generating orders."""
    if x.date.duplicated().any() or not pd.DatetimeIndex(x.date).is_monotonic_increasing:raise ValueError('Invalid dates')
    q=np.stack(x.units_before);u=np.stack(x.units_after);p0=np.stack(x.previous_prices);p1=np.stack(x.execution_prices)
    c=x.cash_before.to_numpy();c1=x.cash_after.to_numpy();trade=(u-q)*p1
    previous=c+(q*p0).sum(axis=1);pre=c+(q*p1).sum(axis=1);value=c1+(u*p1).sum(axis=1)
    fee=.001*abs(trade).sum(axis=1);gross=pre/previous-1;net=value/previous-1
    for a,b in [(trade,np.stack(x.trade_dollars)),(c1,c-trade.sum(axis=1)-fee),(previous,x.previous_value),(pre,x.pretrade_equity),(value,x.next_value),(fee,x.cost_dollars)]:
        np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-12)
    for a,b in [(gross,x.gross_return),(net,x.net_return),(fee/pre,x.cost_fraction),(abs(trade).sum(axis=1)/pre,x.turnover)]:np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-10)
    np.testing.assert_array_equal(u[:-1],q[1:]);np.testing.assert_array_equal(c1[:-1],c[1:]);np.testing.assert_array_equal(p1[:-1],p0[1:])
    assert abs(previous[0]-10000)<1e-8
    np.testing.assert_allclose(value,10000*np.cumprod(1+net),atol=1e-7)
    # Unique self-financing sizing solution is verified for every actual order.
    active=abs(trade).sum(axis=1)>1e-8
    np.testing.assert_allclose((u*p1)[active],np.stack(x.target_weights)[active]*value[active,None],atol=1e-8)
    return dict(q=q,p0=p0,p1=p1,value=value,previous=previous,fee=fee,gross=gross,net=net,
                pnl_assets=q*(p1-p0),traded=abs(trade).sum(axis=1),active=active,
                gross_wealth=10000*np.prod(1+gross),dd=value/np.maximum.accumulate(np.r_[10000,value])[1:]-1)

def spans(mask):
    out=[];start=None
    for i,b in enumerate([*mask,False]):
        if b and start is None:start=i
        if not b and start is not None:out.append((start,i-1));start=None
    return out

def compare(a,b):
    if not a.date.equals(b.date):raise ValueError('Unmatched calendars')
    x,y=marked(a),marked(b)
    assetgap=x['pnl_assets']-y['pnl_assets'];saving=y['fee']-x['fee'];gap=assetgap.sum(axis=1)+saving
    np.testing.assert_allclose(gap,(x['value']-x['previous'])-(y['value']-y['previous']),atol=1e-8)
    np.testing.assert_allclose(np.cumsum(gap),x['value']-y['value'],atol=1e-7)
    grosslog=np.log1p(x['gross'])-np.log1p(y['gross'])
    feelog=np.log1p(-a.cost_fraction.to_numpy())-np.log1p(-b.cost_fraction.to_numpy())
    np.testing.assert_allclose(np.cumsum(grosslog+feelog),np.log(x['value']/y['value']),atol=1e-12)
    allocation=np.stack(a.executed_weights)-np.stack(b.executed_weights)
    before=np.stack(a.previous_weights)-np.stack(b.previous_weights)
    age=[];v=0
    for active in x['active']:v=0 if active else v+1;age.append(v)
    daily=pd.DataFrame(dict(date=a.date,month=pd.to_datetime(a.date).dt.strftime('%Y-%m'),
        wealth_gap=x['value']-y['value'],daily_wealth_gap_increment=gap,
        spy_pnl_gap=assetgap[:,0],sh_pnl_gap=assetgap[:,1],tlt_pnl_gap=assetgap[:,2],gross_dollar_pnl_gap=assetgap.sum(axis=1),fee_saving=saving,
        gross_log_gap=grosslog,fee_log_gap=feelog,net_log_gap=grosslog+feelog,
        candidate_gross_return=x['gross'],meta_gross_return=y['gross'],candidate_net_return=x['net'],meta_net_return=y['net'],
        candidate_cost=x['fee'],meta_cost=y['fee'],candidate_trade_dollars=x['traded'],meta_trade_dollars=y['traded'],
        candidate_active=x['active'],meta_active=y['active'],candidate_dd=x['dd'],meta_dd=y['dd'],
        executed_risky_l1_gap=abs(allocation).sum(axis=1),executed_cash_inclusive_l1_gap=abs(allocation).sum(axis=1)+abs(allocation.sum(axis=1)),
        decision_risky_l1_gap=abs(before).sum(axis=1),candidate_hold_age=age))
    return daily,x,y

def run(out):
    start=time.perf_counter();lock=json.loads((OLD/'CONFIG_LOCK.json').read_text())
    prior_manifest=OLD/'OUTPUT_MANIFEST.json'
    protected={**lock['protected'],**lock['source'],**json.loads(prior_manifest.read_text()),str(prior_manifest):sha256(prior_manifest)}
    verify_hashes(protected)
    man=pd.read_csv(OLD/'LOG_MANIFEST.csv');assert set(man.group)=={'development'} and set(man.fold)=={0,1}
    records=[];daily=[];summary=[];holds=[];drawdowns=[]
    for (fold,seed),g in man.groupby(['fold','seed']):
        logs={}
        for r in g.itertuples():
            assert sha256(r.path)==r.sha256
            x=load(r.path);marked(x);logs[r.model]=x
            records.append(dict(fold=fold,seed=seed,model=r.model,**ledger_metrics(x)))
        a=logs[NAME];b=logs['MetaCap0.15'];d,x,y=compare(a,b);d.insert(0,'seed',seed);d.insert(0,'fold',fold);daily.append(d)
        runs=spans(~x['active']);maxrun=max([j-i+1 for i,j in runs],default=0)
        for i,j in runs:holds.append(dict(fold=fold,seed=seed,start=a.date.iloc[i],end=a.date.iloc[j],sessions=j-i+1,right_censored=j==len(a)-1))
        summary.append(dict(fold=fold,seed=seed,sessions=len(a),candidate_adjustments=int(x['active'].sum()),meta_adjustments=int(y['active'].sum()),
            candidate_weight_change_days=int((abs(np.diff(np.stack(a.executed_weights),axis=0)).max(axis=1)>1e-12).sum()),
            candidate_mean_turnover=a.turnover.mean(),meta_mean_turnover=b.turnover.mean(),candidate_total_turnover=a.turnover.sum(),meta_total_turnover=b.turnover.sum(),
            candidate_cost=x['fee'].sum(),meta_cost=y['fee'].sum(),candidate_traded_dollars=x['traded'].sum(),meta_traded_dollars=y['traded'].sum(),
            candidate_gross_wealth=x['gross_wealth'],meta_gross_wealth=y['gross_wealth'],candidate_net_wealth=x['value'][-1],meta_net_wealth=y['value'][-1],
            candidate_compounded_fee_drag=x['gross_wealth']-x['value'][-1],meta_compounded_fee_drag=y['gross_wealth']-y['value'][-1],
            gross_pnl_gap=d.gross_dollar_pnl_gap.sum(),fee_saving=d.fee_saving.sum(),wealth_gap=d.daily_wealth_gap_increment.sum(),
            mean_risky_l1_gap=d.executed_risky_l1_gap.mean(),max_risky_l1_gap=d.executed_risky_l1_gap.max(),
            mean_cash_inclusive_l1_gap=d.executed_cash_inclusive_l1_gap.mean(),max_hold_sessions=maxrun,
            mean_hold_run_sessions=np.mean([j-i+1 for i,j in runs]) if runs else 0))
        for model,z in [(NAME,x),('MetaCap0.15',y)]:
            log=logs[model];equity=np.r_[10000,z['value']];dates=[str(log.decision_cutoff.iloc[0]),*log.date]
            trough=int(np.argmin(z['dd']))+1;peak=int(np.argmax(equity[:trough+1]));recover=np.flatnonzero(equity[trough+1:]>=equity[peak])
            drawdowns.append(dict(fold=fold,seed=seed,model=model,peak_date=dates[peak],trough_date=dates[trough],
                recovery_date=dates[trough+1+recover[0]] if len(recover) else 'UNRECOVERED_WITHIN_FOLD',
                mdd=float(equity[trough]/equity[peak]-1),peak_equity=equity[peak],trough_equity=equity[trough],
                other_policy_dd_same_trough=float((y if model==NAME else x)['dd'][trough-1])))
    frame=pd.DataFrame(records);frozen=pd.read_csv(OLD/'PER_FOLD_SEED.csv')
    for r in frame.itertuples():
        old=frozen[(frozen.fold==r.fold)&(frozen.seed==r.seed)&(frozen.model==r.model)].iloc[0]
        for k in ledger_metrics(logs[NAME]):np.testing.assert_allclose(getattr(r,k),old[k],atol=1e-9,rtol=1e-10)
    csv(out/'RECALCULATED_METRICS.csv',frame);csv(out/'ALLOCATION_PER_FOLD_SEED.csv',pd.DataFrame(summary))
    all_days=pd.concat(daily,ignore_index=True);csv(out/'DAILY_ACCOUNTING.csv',all_days);csv(out/'HOLD_EPISODES.csv',pd.DataFrame(holds));csv(out/'DRAWDOWN_EPISODES.csv',pd.DataFrame(drawdowns))
    monthly=all_days.groupby(['fold','seed','month']).agg(sessions=('date','size'),net_dollar_gap=('daily_wealth_gap_increment','sum'),gross_dollar_gap=('gross_dollar_pnl_gap','sum'),fee_saving=('fee_saving','sum'),
        spy_pnl_gap=('spy_pnl_gap','sum'),sh_pnl_gap=('sh_pnl_gap','sum'),tlt_pnl_gap=('tlt_pnl_gap','sum'),candidate_min_dd=('candidate_dd','min'),meta_min_dd=('meta_dd','min')).reset_index()
    assert monthly.sessions.sum()==len(all_days);csv(out/'ALL_MONTHS_PER_SEED.csv',monthly)
    csv(out/'ALL_MONTHS_MEAN.csv',monthly.groupby(['fold','month']).mean(numeric_only=True).drop(columns='seed').reset_index())
    paired=[]
    for (fold,seed),g in frame.groupby(['fold','seed']):
        g=g.set_index('model');a=g.loc[NAME];b=g.loc['Fixed50_50']
        paired.append(dict(fold=fold,seed=seed,wealth_delta=a.final_wealth-b.final_wealth,sharpe_delta=a.sharpe-b.sharpe,
            signed_mdd_delta=a.max_drawdown-b.max_drawdown,wealth_pass=a.final_wealth>b.final_wealth+1e-12,sharpe_pass=a.sharpe>=b.sharpe-1e-12,mdd_pass=a.max_drawdown>=b.max_drawdown-1e-12))
    paired=pd.DataFrame(paired);csv(out/'GUARD_DIAGNOSTIC_PER_SEED.csv',paired)
    means=frame.groupby(['fold','model']).mean(numeric_only=True);guards=[]
    for fold in [0,1]:
        a=means.loc[(fold,NAME)];b=means.loc[(fold,'Fixed50_50')]
        guards.append(dict(fold=fold,wealth=bool(a.final_wealth>b.final_wealth+1e-12),sharpe=bool(a.sharpe>=b.sharpe-1e-12),drawdown=bool(a.max_drawdown>=b.max_drawdown-1e-12)))
    costs=frame.groupby('model').transaction_cost.mean();decision=dict(status='NO_CANDIDATE',fold_checks=guards,
        cost_checks={m:bool(costs[NAME]<=costs[m]+1e-12) for m in ['Fixed50_50','MetaCap0.15']},independent_test='BLOCKED')
    assert decision==json.loads((OLD/'COST_GATE.json').read_text());write(out/'GUARD_RECHECK.json',decision)
    verify_hashes(protected)
    write(out/'CHECK_RECEIPT.json',dict(status='PASS',logs=len(man),candidate_days=len(all_days),protected_paths=len(protected),
        seconds=time.perf_counter()-start,checks=['cash/units/price continuity','actual fee and sizing','gross/net compounding','exact dollar/log-gap decomposition','all-month coverage','saved metrics','unchanged guard'],
        no_policy_evaluation=True,no_training=True,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__))
    write(out/'INPUT_MANIFEST.json',protected)
    print(paired.to_string(index=False));print(pd.DataFrame(summary).mean(numeric_only=True).to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DOC);a=p.parse_args();run(a.output)
