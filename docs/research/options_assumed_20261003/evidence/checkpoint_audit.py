"""Read-only selected-checkpoint optimizer and lineage audit after completed replay."""
import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from training.repair import options_assumed as o
from training.v1.local_data import sha256
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args();r=args.root
assert json.loads((r/'VERIFICATION.json').read_text())['status']=='PASS'
manifest=json.loads((r/'MANIFEST.json').read_text());split=json.loads((r/'SPLIT.json').read_text());scaler=json.loads((r/'SCALER.json').read_text())
rows=[]
for seed in o.SEEDS:
 for model in o.ALGORITHMS:
  fit=o.verify_fit(r,model,seed);path=Path(fit['checkpoint']);folder=path.parent
  identity=json.loads((folder/'IDENTITY.json').read_text())
  assert identity['git_sha']==manifest['git_sha'] and identity['seed']==seed and identity['model']==model
  assert json.loads((folder/'SCALER.json').read_text())==scaler
  assert json.loads((folder/'SPLIT.json').read_text())==split
  steps=split['train_n']-30;epoch=fit['best_epoch'];n=steps*epoch
  assert len(fit['history'])==20 and all(h['steps']==steps for h in fit['history'])
  ckpt=torch.load(path,map_location='cpu',weights_only=False)
  assert ckpt['epoch']==epoch and ckpt['seed']==seed and ckpt['model']==model
  if model in ['DQN','OptionsDQN']:expected=n//4-15
  elif model=='AC':expected=((steps-1)//4+1+int((steps-1)%4!=0))*epoch
  elif model=='OptionsPPO':expected=((steps+127)//128)*4*epoch
  else:expected=n-127
  found={}
  for name,optimizer in ckpt['state'].items():
   if 'optimizer' not in name:continue
   counts={int(v['step']) for v in optimizer['state'].values() if 'step' in v}
   assert counts=={expected},(model,seed,name,counts,expected)
   assert all(g['lr']==.0003 and g['weight_decay']==.0001 for g in optimizer['param_groups'])
   found[name]=expected
  assert found
  rows.append(dict(model=model,seed=seed,selected_epoch=epoch,full_epochs=20,steps_per_epoch=steps,
    optimizer_steps=json.dumps(found,sort_keys=True),checkpoint=str(path),checkpoint_sha256=sha256(path),
    scaler_sha256=sha256(folder/'SCALER.json'),split_sha256=sha256(folder/'SPLIT.json'),execution_sha=manifest['git_sha'],status='PASS'))
out=r/'CHECKPOINT_AUDIT.csv'
from training.v1.local_data import write_once
write_once(out,pd.DataFrame(rows).to_csv(index=False))
o.dump(r/'CHECKPOINT_AUDIT_RECEIPT.json',dict(status='PASS',fits=25,script_sha256=sha256(__file__),manifest_sha256=sha256(r/'MANIFEST.json'),csv_sha256=sha256(out)))
print('PASS 25 selected checkpoints, optimizer counts, seed and scaler/split lineage')
