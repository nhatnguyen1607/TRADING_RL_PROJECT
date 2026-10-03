"""Engineering prefix/replay probe on saved TRAIN-only pilot; no evaluation metrics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import options_assumed as o
from training.repair import experiment as core
from training.v1.data import FoldScaler
from training.v1.local_data import sha256
from training.v1.ensemble import evaluate_ensemble
r=Path('artifacts/options_assumed_20261003/strict_run');torch.set_num_threads(1)
raw=pd.read_parquet(r/'panel.parquet');d=pd.read_parquet(r/'quote_daily.parquet')
cal=o.parse_raw('yahoo','SPY',(o.RAW/'yahoo/SPY/response.json').read_bytes()).loc['2015-01-01':'2022-12-29'].index
changed=d.copy();cols=['SPY_PutCallRatio','SPY_ATM_PutCallRatio','SPY_IVSkew'];changed.loc['2020-01-01':,cols]*=99
before,_=o.align_assumed(d,cal,raw.index);after,_=o.align_assumed(changed,cal,raw.index)
pd.testing.assert_frame_equal(before.loc[:'2019-12-31'],after.loc[:'2019-12-31'])
alt=raw.copy();alt[o.OPTIONS]=after[o.OPTIONS]
snapshots=[]
for f in [raw,alt]:
 sc=FoldScaler().fit(f[f.attrs['feature_cols']],f.index[0],'2019-12-31',fold=0,run_id='PREFIX_ENGINEERING')
 snapshots.append(sc.snapshot())
assert snapshots[0]==snapshots[1]
p,c,s,m=o.load(r);alternate=p.copy();alternate.loc['2020-01-01':,c['features']]+=999
logs={}
for model,algorithm in o.ALGORITHMS.items():
 pilot=o.verify_fit(r,model,11,pilot=True);state=torch.load(pilot['checkpoint'],map_location='cpu',weights_only=False)
 matched=[]
 for panel in [p,alternate]:
  env=o.environment(panel,'2019-01-02','2019-03-29',11,'TRAIN_ONLY_ENGINEERING',model)
  a=core.make_agent(env,algorithm);core.restore(a,state['state']);matched.append(core.evaluate(env,a,algorithm))
 np.testing.assert_array_equal(matched[0].action_index,matched[1].action_index)
 np.testing.assert_array_equal(matched[0].next_value,matched[1].next_value)
receipt=dict(status='PASS',scope='TRAIN_ONLY_PILOT_ENGINEERING_NOT_PERFORMANCE_OR_REAL_LINEAGE',
 script_hash=sha256(__file__),execution_sha=m['git_sha'],manifest_hash=sha256(r/'MANIFEST.json'),
 options_future_mutation_from='2020-01-01',prefix_unchanged_through='2019-12-31',train_scaler_unchanged=True,
 action_replays=5,actions_each=61,ensemble_accounting_integration=False,synthetic_provenance_used_for_in_sample_adapter_test=False,
 evaluation_not_opened=not (r/'evaluation/OPEN_RECEIPT.json').exists())
o.dump(r/'PREFIX_ENGINEERING.json',receipt);print(json.dumps(receipt,indent=2))
