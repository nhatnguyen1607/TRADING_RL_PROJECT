"""Accounting diagnostics only; no candidate performance is computed here."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import options_sf_e2e as e
from training.repair.options_sf_e2e_verify import load
from training.repair.options_cap_study import write,csv
from training.repair.options_v2 import verify_hashes
from training.v1.local_data import sha256

OLD=Path('artifacts/options_sf_train_20261010')
ROOT=Path('artifacts/options_outer_notrade_20261011')
DOC=Path('docs/research/options_outer_notrade_20261011')

def diagnose():
    start=time.perf_counter(); oldlock=json.loads((OLD/'CONFIG_LOCK.json').read_text())
    manifest=Path('docs/research/options_sf_train_20261010/OUTPUT_MANIFEST.json')
    protected={**oldlock['protected'],**oldlock['source'],**oldlock['inputs'],**json.loads(manifest.read_text()),str(manifest):sha256(manifest)}
    verify_hashes(protected)
    if (ROOT/'PROTECTED.json').exists():assert json.loads((ROOT/'PROTECTED.json').read_text())==protected
    else:write(ROOT/'PROTECTED.json',protected)
    summary=[];daily=[]
    for group,folds in [('development',[0,1]),('exploratory_2021_2022',[2])]:
        for fold in folds:
            for seed in e.d.o.SEEDS:
                logs={m:load(OLD/'evaluation'/group/'logs'/f'fold{fold}_{m}_seed{seed}.csv') for m in ['Fixed50_50','OptionsEnsemble','MetaCap0.15']}
                b,o,x=[logs[m] for m in ['Fixed50_50','OptionsEnsemble','MetaCap0.15']]
                last_beta=0.;prior_raw=np.zeros(3);prior_target=np.zeros(3);rows=[]
                for i,r in x.iterrows():
                    p0=np.array(r.previous_prices);p1=np.array(r.execution_prices);ret=p1/p0-1
                    oprev=np.array(o.iloc[i].previous_weights);mprev=np.array(r.previous_weights)
                    mixing=float((oprev-prior_raw)@ret);smoothing=float((prior_raw-prior_target)@ret);account=float((prior_target-mprev)@ret)
                    assert abs(mixing+smoothing+account-(o.iloc[i].gross_return-r.gross_return))<1e-12
                    book=e.Book();book.cash=r.cash_before;book.units=np.array(r.units_before)
                    bw=np.array(b.iloc[i].target_weights);ow=np.array(o.iloc[i].target_weights)
                    old_target=book.smooth((1-last_beta)*bw+last_beta*ow,p0)
                    alt=e.transition(book.cash,book.units,p0,p1,old_target,cancel=bool(r.terminal_order_cancelled))[2]
                    hold=np.array(r.pretrade_weights);known=book.account(p0)[0][1:]
                    feasible=hold.sum()<=.7+1e-12 and max(abs(hold-known))<=.05+1e-12
                    row=dict(group=group,fold=fold,seed=seed,date=r.date,beta=r.beta,beta_change=r.beta-last_beta,
                        beta_order_l1_difference=float(abs(np.array(r.trade_dollars)-alt['trade_dollars']).sum()),
                        beta_signed_notional_difference=float(abs(np.array(r.trade_dollars)).sum()-abs(np.array(alt['trade_dollars'])).sum()),
                        beta_signed_fee_difference=r.cost_dollars-alt['cost_dollars'],hold_feasible=feasible,
                        actual_cost=r.cost_dollars,actual_turnover=r.turnover,options_gross_return=o.iloc[i].gross_return,
                        fixed_gross_return=b.iloc[i].gross_return,meta_gross_return=r.gross_return,
                        mixing_return_gap=mixing,smoothing_return_gap=smoothing,account_return_gap=account,
                        cap_hit=r.beta>=.15-1e-12,smoothing_active=max(abs(np.array(r.raw_proposal)-np.array(r.target_weights)))>1e-12,
                        terminal=bool(r.terminal_order_cancelled))
                    rows.append(row);daily.append(row);last_beta=r.beta;prior_raw=np.array(r.raw_proposal);prior_target=np.array(r.target_weights)
                z=pd.DataFrame(rows);gross={m:10000*np.prod(1+g.gross_return) for m,g in logs.items()}
                summary.append(dict(group=group,fold=fold,seed=seed,sessions=len(x),options_minus_fixed_gross_wealth=gross['OptionsEnsemble']-gross['Fixed50_50'],
                    options_minus_meta_gross_wealth=gross['OptionsEnsemble']-gross['MetaCap0.15'],meta_gross_wealth=gross['MetaCap0.15'],
                    meta_net_wealth=x.next_value.iloc[-1],meta_compounded_fee_drag=gross['MetaCap0.15']-x.next_value.iloc[-1],
                    meta_cost=x.cost_dollars.sum(),beta_changes=int((abs(z.beta_change)>1e-12).sum()),
                    beta_order_l1_difference=z.beta_order_l1_difference.sum(),beta_signed_notional_difference=z.beta_signed_notional_difference.sum(),
                    beta_signed_fee_difference=z.beta_signed_fee_difference.sum(),hold_feasible_days=int(z.hold_feasible.sum()),
                    avoidable_same_day_fee_if_hold=z.loc[z.hold_feasible&~z.terminal,'actual_cost'].sum(),cap_hits=int(z.cap_hit.sum()),
                    smoothing_days=int(z.smoothing_active.sum()),mixing_return_gap_sum=z.mixing_return_gap.sum(),
                    smoothing_return_gap_sum=z.smoothing_return_gap.sum(),account_return_gap_sum=z.account_return_gap.sum()))
    csv(ROOT/'DIAGNOSTIC_DAILY.csv',pd.DataFrame(daily));csv(ROOT/'DIAGNOSTIC_PER_FOLD_SEED.csv',pd.DataFrame(summary))
    write(ROOT/'DIAGNOSTIC_RECEIPT.json',dict(seconds=time.perf_counter()-start,finished_at=e.d.o.now(),protected=len(protected),historical=e.d.o.core.preserve(),candidate_evaluated=False))
    print(pd.DataFrame(summary).groupby('group').mean(numeric_only=True).to_string())

if __name__=='__main__':diagnose()
