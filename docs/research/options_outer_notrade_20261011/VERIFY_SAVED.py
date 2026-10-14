"""Post-run independent reconstruction of saved orders and economic decisions."""
import json,time,sys,platform
import numpy as np
import pandas as pd
from training.repair import options_outer_notrade as n
from training.repair.options_cap_study import write,csv

def verify(root):
    start=time.perf_counter();manifest=pd.read_csv(root/'LOG_MANIFEST.csv');checks=[];daily=[]
    for (group,fold,seed),g in manifest.groupby(['group','fold','seed']):
        logs={r.model:n.load(r.path) for r in g.itertuples()}
        for r in g.itertuples():assert n.sha256(r.path)==r.sha256
        b=logs['Fixed50_50'];o=logs['OptionsEnsemble'];x=logs[n.NAME]
        n.verify_log(x);lastbeta=0.;base=n.e.Book();opt=n.e.Book()
        for i,r in x.iterrows():
            p0=np.array(r.previous_prices);p1=np.array(r.execution_prices);units=np.array(r.units_before);cash=r.cash_before
            known=units*p0/(cash+(units*p0).sum());drift=units*p1/(cash+(units*p1).sum())
            score=n.e.scores(base,opt);beta=score['beta_after_cap'];raw=(1-beta)*np.array(b.iloc[i].target_weights)+beta*np.array(o.iloc[i].target_weights)
            # Independent decrease-first smoothing, avoiding the candidate's helper.
            move=np.clip(raw-known,-.05,.05);decrease=np.minimum(move,0);increase=np.maximum(move,0)
            down=known+decrease;capacity=max(0.,.7-down.sum())
            if increase.sum()>capacity:increase*=capacity/increase.sum()
            target=down+increase
            np.testing.assert_allclose(target,r.target_weights,atol=1e-12,rtol=0)
            history=b.iloc[max(0,i-20):i]
            mu=np.mean(np.stack(history.execution_prices)/np.stack(history.previous_prices)-1,axis=0) if i else np.zeros(3)
            benefit=float((target-known)@mu)
            # Solve fee with a fixed-point iteration independent of ledger bisection.
            value=float(cash+(units*p0).sum());post=value
            for _ in range(20):post=value-.001*abs(target*post-units*p0).sum()
            forecast=(value-post)/value
            assert abs(forecast-r.predicted_fee)<1e-12 and abs(benefit-r.predicted_gross_benefit)<1e-12
            request=bool(i>=5 and benefit<=r.predicted_fee)
            assert request==r.hold_requested
            feasible=bool(drift.sum()<=.7+1e-12 and max(abs(drift-known))<=.05+1e-12)
            cancel=bool(r.terminal_order_cancelled or request and feasible)
            assert cancel==r.order_cancelled and feasible==r.hold_feasible
            applied=lastbeta if cancel else beta;assert applied==r.beta
            assert r.score_history_count==i
            if i:assert pd.Timestamp(r.score_history_end)<=pd.Timestamp(r.decision_cutoff)
            n.e.validate_clock(r,pd.Timestamp(r.decision_cutoff))
            assert r.date==b.iloc[i].date==o.iloc[i].date
            daily.append(dict(group=group,fold=fold,seed=seed,date=r.date,beta=r.beta,proposal_beta=r.proposal_beta,
                beta_change=r.beta-lastbeta,proposal_beta_change=r.proposal_beta-(x.iloc[i-1].proposal_beta if i else 0.),
                reason=r.reason,hold_requested=request,hold_feasible=feasible,risk_override=r.risk_override,
                predicted_benefit=benefit,predicted_fee=r.predicted_fee,turnover=r.turnover,cost=r.cost_dollars,
                traded_dollars=float(abs(np.array(r.trade_dollars)).sum()),equity=r.next_value,
                target_weights=json.dumps(r.target_weights),pretrade_weights=json.dumps(r.pretrade_weights),
                executed_weights=json.dumps(r.executed_weights),trade_dollars=json.dumps(r.trade_dollars),
                incumbent_cost=logs['MetaCap0.15'].iloc[i].cost_dollars,incumbent_equity=logs['MetaCap0.15'].iloc[i].next_value))
            lastbeta=applied;base.rows.append(b.iloc[i].to_dict());opt.rows.append(o.iloc[i].to_dict())
        checks.append(dict(group=group,fold=fold,seed=seed,sessions=len(x),cash_units_equity='PASS',forecast_and_fee='PASS',
            prior_score='PASS',smoothing='PASS',hold_risk_beta='PASS',availability='PASS'))
    csv(root/'SAVED_CHECKS.csv',pd.DataFrame(checks));csv(root/'DAILY_CANDIDATE.csv',pd.DataFrame(daily))
    reg=json.loads((n.OLD/'REGISTRY_LOCK.json').read_text())
    for r in reg['fits']:assert n.sha256(r['checkpoint'])==r['checkpoint_hash']
    lock=json.loads((n.DOC/'CONFIG_LOCK.json').read_text());n.verify_hashes(lock['protected']);n.verify_hashes(lock['source'])
    write(root/'SAVED_VERIFICATION.json',dict(seconds=time.perf_counter()-start,status='PASS',checked_at=n.e.d.o.now(),
        sessions=sum(c['sessions'] for c in checks),checkpoint_hashes=25,protected=len(lock['protected']),historical=n.e.d.o.core.preserve(),
        python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,torch=n.torch.__version__))

if __name__=='__main__':verify(n.ROOT/'run')
