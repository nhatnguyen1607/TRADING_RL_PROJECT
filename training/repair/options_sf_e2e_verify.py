"""Independent cash/unit, proposal and causal gate checks on exported e2e logs."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import options_sf_e2e as e2e
from training.repair.options_cap_study import SOURCE,write,csv
from training.repair.options_v2 import verify_hashes
from training.v1.local_data import sha256
from training.v1.statistics import METRICS

def load(path):
    x=pd.read_csv(path,float_precision='round_trip')
    for col in x:
        if isinstance(x[col].iloc[0],str) and x[col].iloc[0].startswith('['):x[col]=x[col].map(json.loads)
    return x

def verify(root,lock_path):
    start=time.perf_counter();lock=json.loads(lock_path.read_text());verify_hashes(lock['source']);verify_hashes(lock['protected'])
    opening=json.loads((root/'OPEN.json').read_text());assert opening['lock_sha256']==sha256(lock_path)
    assert pd.Timestamp(opening['opened_at'])>pd.Timestamp(lock['locked_at'])
    manifest=pd.read_csv(root/'LOG_MANIFEST.csv');results=pd.read_csv(root/'PER_FOLD_SEED.csv');checks=[];logs={}
    templates=json.loads((SOURCE/'CONFIG.json').read_text())['templates']
    for f in manifest.itertuples():
        assert sha256(f.path)==f.sha256;x=load(f.path);logs[(f.fold,f.seed,f.model)]=x
        v=lambda col:np.stack(x[col]);q0=v('units_before');q1=v('units_after');p0=v('previous_prices');p=v('execution_prices');trade=v('trade_dollars')
        c0=x.cash_before.to_numpy();c1=x.cash_after.to_numpy();pre=c0+(q0*p).sum(axis=1);previous=c0+(q0*p0).sum(axis=1)
        np.testing.assert_array_equal(q0[0],[0,0,0]);assert c0[0]==10000
        np.testing.assert_array_equal(q0[1:],q1[:-1]);np.testing.assert_array_equal(c0[1:],c1[:-1])
        np.testing.assert_allclose(trade,(q1-q0)*p,atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(c1,c0-trade.sum(axis=1)-x.cost_dollars,atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(x.cost_dollars,.001*abs(trade).sum(axis=1),atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(x.next_value,c1+(q1*p).sum(axis=1),atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(x.next_value+x.cost_dollars,pre,atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(x.turnover,abs(trade).sum(axis=1)/pre,atol=1e-12,rtol=1e-12)
        account=np.c_[c0/previous,q0*p0/previous[:,None]]
        if f.model in e2e.EXPERTS:account=account.astype(np.float32).astype(float)
        np.testing.assert_allclose(v('decision_account'),account,atol=1e-14,rtol=1e-12)
        np.testing.assert_array_equal(q1[-1],q0[-1]);assert x.cost_dollars.iloc[-1]==0
        np.testing.assert_allclose((q1*p/x.next_value.to_numpy()[:,None])[:-1],v('target_weights')[:-1],atol=1e-12,rtol=1e-12)
        assert x.seed.eq(f.seed).all() and x.fold.eq(f.fold).all()
        for i,row in x.iterrows():
            e2e.validate_clock(row,pd.Timestamp(row.decision_cutoff))
            b=e2e.Book();b.cash=row.cash_before;b.units=np.asarray(row.units_before)
            np.testing.assert_allclose(b.smooth(row.raw_proposal,row.previous_prices),row.target_weights,atol=1e-13,rtol=1e-12)
            if f.model in e2e.EXPERTS:np.testing.assert_array_equal(row.raw_proposal,templates[int(row.action_index)])
        metrics=e2e.d.o.ledger_metrics(x);r=results[(results.fold==f.fold)&(results.seed==f.seed)&(results.model==f.model)].iloc[0]
        for k in METRICS:np.testing.assert_allclose(r[k],metrics[k],atol=1e-9,rtol=1e-12)
        checks.append(dict(fold=f.fold,seed=f.seed,model=f.model,sessions=len(x),status='PASS'))
    for fold in e2e.d.FOLDS:
        for seed in e2e.d.o.SEEDS:
            group={m:logs[(fold['fold'],seed,m)] for m in [*e2e.EXPERTS,*e2e.MODELS]}
            base=group['Fixed50_50'];opt=group['OptionsEnsemble']
            for i in range(len(base)):
                qb=e2e.Book();qo=e2e.Book();qb.rows=base.iloc[:i].to_dict('records');qo.rows=opt.iloc[:i].to_dict('records');score=e2e.scores(qb,qo)
                for name,first,second in [('Fixed50_50','AC','DQN'),('OptionsEnsemble','OptionsPPO','OptionsDQN')]:
                    np.testing.assert_allclose(group[name].iloc[i].raw_proposal,.5*np.asarray(group[first].iloc[i].target_weights)+.5*np.asarray(group[second].iloc[i].target_weights),atol=1e-13,rtol=1e-12)
                bw=np.asarray(base.iloc[i].target_weights);ow=np.asarray(opt.iloc[i].target_weights)
                for name in e2e.MODELS:
                    row=group[name].iloc[i];assert row.score_history_count==i
                    if i:assert pd.Timestamp(row.score_history_end)<=pd.Timestamp(row.decision_cutoff)
                    for k in ['q_base','q_opt','score_gap','beta_before_cap','beta_after_cap']:
                        np.testing.assert_allclose(row[k],score[k],atol=1e-12,rtol=1e-12)
                    if name=='PositiveEvidence15':
                        b=e2e.Book();b.cash=row.cash_before;b.units=np.asarray(row.units_before)
                        beta,info=e2e.positive(b,bw,ow,qb,qo,row.previous_prices,score)
                        if i==len(base)-1:beta=group[name].iloc[i-1].beta;info['predicted_cost_fraction']=0
                        for k in ['proposal_beta','past_gross_advantage','benefit_fraction','incremental_cost_hurdle','predicted_cost_fraction']:
                            np.testing.assert_allclose(row[k],info[k],atol=1e-13,rtol=1e-12)
                    else:beta={'Fixed50_50':0.,'OptionsEnsemble':1.,'Constant15':.15,'MetaCap0.15':score['beta_after_cap']}[name]
                    np.testing.assert_allclose(row.beta,beta,atol=1e-13,rtol=1e-12)
                    if name not in ['Fixed50_50','OptionsEnsemble']:np.testing.assert_allclose(row.raw_proposal,(1-beta)*bw+beta*ow,atol=1e-13,rtol=1e-12)
    assert json.loads((root/'COST_GATE.json').read_text())==e2e.candidate.select(results)
    summary=pd.read_csv(root/'SUMMARY.csv');perseed=results.groupby(['model','seed'])[list(METRICS)].mean()
    for r in summary.itertuples():
        x=perseed.loc[r.model,r.metric];np.testing.assert_allclose([r.mean,r.sample_sd],[x.mean(),x.std(ddof=1)],atol=1e-9,rtol=1e-12)
    csv(root/'SAVED_LOG_CHECKS.csv',pd.DataFrame(checks))
    write(root/'VERIFICATION.json',dict(status='PASS',seconds=time.perf_counter()-start,finished_at=e2e.d.o.now(),logs=len(checks),historical=e2e.d.o.core.preserve(),protected_files=len(lock['protected']),source_hashes_unchanged=True,lockbox_2025='CLOSED'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();verify(a.output,a.lock)
