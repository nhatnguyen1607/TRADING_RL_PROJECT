"""Reproducible real-input future perturbation; never changes source data files."""
import argparse
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from training.repair import data
from training.repair.experiment import environment,make_agent,restore,evaluate
from training.v1.data import FoldScaler
from training.v1.local_data import sha256


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    source_root=Path(__file__).resolve().parents[1]
    sha=subprocess.check_output(['git','-C',str(source_root),'rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','-C',str(source_root),'status','--porcelain'],text=True).strip():
        raise ValueError('Commit probe implementation before recording evidence')
    args.output.mkdir(exist_ok=False,parents=True)
    pilot=args.root/'pilot';receipt=json.loads((pilot/'PILOT_RECEIPT.json').read_text())
    for name,digest in receipt['checkpoint_hashes'].items():assert sha256(pilot/name)==digest
    before,sources=data.core_panel()
    original=data.parse_raw
    def altered(*a,**kw):
        raw=original(*a,**kw).copy()
        numeric=raw.select_dtypes(include='number').columns
        raw.loc[raw.index>=pd.Timestamp('2020-01-01'),numeric]*=7
        return raw
    with patch.object(data,'parse_raw',altered):after,_=data.core_panel()
    pd.testing.assert_frame_equal(before.loc[:'2019-12-31'],after.loc[:'2019-12-31'])
    names=before.attrs['feature_cols'];scalers=[];panels=[]
    for panel in [before,after]:
        scaler=FoldScaler().fit(panel[names],panel.index[0],'2019-12-31',fold=0,run_id='PREFIX_SOFTWARE_PROBE')
        scalers.append(scaler.snapshot());scaled=panel.copy();scaled[names]=scaler.transform(panel[names]);panels.append(scaled)
    assert scalers[0]==scalers[1]
    torch.set_num_threads(1);counts={}
    for model in ['DQN','AC_TD']:
        logs=[]
        for panel in panels:
            env=environment(panel,'2019-01-02','2019-03-29',11,'CAUSALITY_NOT_PERFORMANCE')
            agent=make_agent(env,model)
            restore(agent,torch.load(pilot/f'{model}.pt',weights_only=False,map_location='cpu'))
            logs.append(evaluate(env,agent,model))
        np.testing.assert_array_equal(logs[0].action_index,logs[1].action_index)
        np.testing.assert_array_equal(np.stack(logs[0].executed_weights),np.stack(logs[1].executed_weights))
        counts[model]=len(logs[0])
    for source in sources:
        if source['status']=='INCLUDED_WITH_MODELED_AVAILABILITY':assert sha256(source['path'])==source['sha256']
    result=dict(status='PASS',scope='ENGINEERING_CAUSALITY_NOT_PERFORMANCE',code_sha=sha,
       code_source_root=str(source_root),script_hash=sha256(__file__),experiment_manifest_hash=sha256(args.root/'MANIFEST.json'),
       pilot_receipt_hash=sha256(pilot/'PILOT_RECEIPT.json'),source_hashes={s['path']:s['sha256'] for s in sources if s['status']=='INCLUDED_WITH_MODELED_AVAILABILITY'},
       mutation='Future numeric raw Yahoo fields >=2020-01-01 multiplied by7 only in memory',
       equal_features_through='2019-12-31',equal_train_scaler=True,equal_actions_by_model=counts,
       source_files_unchanged=True,validation_or_test_performance_not_used=True)
    (args.output/'REAL_INPUT_PREFIX_RECEIPT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
