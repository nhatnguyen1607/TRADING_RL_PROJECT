"""Independent saved cash/unit identity checks for self-financing replay."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair.options_self_financing import CONFIG
from training.repair import options_positive_evidence as candidate
from training.repair.options_cap_study import write,csv
from training.repair.options_v2 import verify_hashes
from training.repair import options_assumed as o
from training.v1.local_data import sha256
from training.v1.statistics import METRICS

def verify(root,lock_path):
    start=time.perf_counter();lock=json.loads(lock_path.read_text());verify_hashes(lock['source']);verify_hashes(lock['protected'])
    opening=json.loads((root/'OPEN.json').read_text());assert opening['lock_sha256']==sha256(lock_path)
    assert pd.Timestamp(opening['opened_at'])>pd.Timestamp(lock['locked_at'])
    result=pd.read_csv(root/'PER_FOLD_SEED.csv');checks=[]
    for file in pd.read_csv(root/'LOG_MANIFEST.csv').itertuples():
        assert sha256(file.path)==file.sha256 and sha256(file.source_log)==file.source_hash
        log=pd.read_csv(file.path,float_precision='round_trip');old=pd.read_csv(file.source_log,float_precision='round_trip')
        vector=lambda c:np.stack(log[c].map(json.loads))
        q0=vector('units_before');q1=vector('units_after');p0=vector('previous_prices');p=vector('execution_prices');trades=vector('trade_dollars')
        c0=log.cash_before.to_numpy();c1=log.cash_after.to_numpy();pre=c0+(q0*p).sum(axis=1);post=c1+(q1*p).sum(axis=1)
        np.testing.assert_array_equal(q0[0],np.zeros(3));assert c0[0]==10000
        np.testing.assert_array_equal(q0[1:],q1[:-1]);np.testing.assert_array_equal(c0[1:],c1[:-1])
        np.testing.assert_allclose(log.previous_value,c0+(q0*p0).sum(axis=1),atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(trades,(q1-q0)*p,atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(log.cost_dollars,.001*abs(trades).sum(axis=1),atol=1e-10,rtol=1e-12)
        np.testing.assert_allclose(c1,c0-trades.sum(axis=1)-log.cost_dollars,atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(pre,post+log.cost_dollars,atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(log.next_value,post,atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(log.turnover,abs(trades).sum(axis=1)/pre,atol=1e-12,rtol=1e-12)
        target=vector('frozen_target_weights');np.testing.assert_array_equal(target,np.stack(old.executed_weights.map(json.loads)))
        np.testing.assert_allclose((q1*p/post[:,None])[:-1],target[:-1],atol=1e-12,rtol=1e-12)
        np.testing.assert_array_equal(q1[-1],q0[-1]);assert c1[-1]==c0[-1] and log.cost_dollars.iloc[-1]==0
        assert log.seed.eq(file.seed).all() and log.fold.eq(file.fold).all() and log.date.equals(old.date)
        for col in ['beta','outer_beta']:
            if col in old:np.testing.assert_array_equal(log.beta,old[col])
        # Frozen post-fee allocations imply unchanged gross returns, differing fees.
        np.testing.assert_allclose(log.gross_return,old.gross_return,atol=1e-14,rtol=1e-10)
        for ledger,data in [('SELF_FINANCING',log),('LEGACY',old)]:
            metrics=o.ledger_metrics(data);r=result[(result.ledger==ledger)&(result.model==file.model)&(result.seed==file.seed)&(result.fold==file.fold)].iloc[0]
            for k in METRICS:np.testing.assert_allclose(r[k],metrics[k],atol=1e-9,rtol=1e-12)
        checks.append(dict(model=file.model,seed=file.seed,fold=file.fold,sessions=len(log),status='PASS'))
    selection=json.loads((root/'COST_GATE.json').read_text())
    for name,label in [('self_financing','SELF_FINANCING'),('legacy','LEGACY')]:assert selection[name]==candidate.select(result[result.ledger==label])
    summary=pd.read_csv(root/'SUMMARY.csv');perseed=result.groupby(['ledger','model','seed'])[list(METRICS)].mean()
    for r in summary.itertuples():
        x=perseed.loc[(r.ledger,r.model),r.metric];np.testing.assert_allclose([r.mean,r.sample_sd],[x.mean(),x.std(ddof=1)],atol=1e-9,rtol=1e-12)
    csv(root/'SAVED_LOG_VERIFICATION.csv',pd.DataFrame(checks))
    write(root/'VERIFICATION.json',dict(status='PASS',seconds=time.perf_counter()-start,finished_at=o.now(),logs=len(checks),historical=o.core.preserve(),protected_files=len(lock['protected']),sources_unchanged=True,lockbox_2025='CLOSED'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();verify(a.output,a.lock)
