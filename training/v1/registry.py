"""Append-only run artifacts and explicit completion receipts (no silent overwrite)."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import uuid
from .local_data import sha256


def canonical_json(value):
    return json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n'


class RunRegistry:
    def __init__(self, root, *, model, config, dataset_manifest_hash, fold, seed,
                 cost_mode='proportional_target_L1', protocol_version='v1_causal', run_id=None):
        if not re.fullmatch(r'[A-Za-z0-9_]+',model) or protocol_version!='v1_causal':
            raise ValueError('Invalid model/protocol')
        if not re.fullmatch(r'[a-f0-9]{64}',dataset_manifest_hash):
            raise ValueError('Dataset manifest SHA256 required')
        if not isinstance(fold,dict) or not {'fold_id','train_end','validation_end','test_start','test_end'}<=fold.keys():
            raise ValueError('Explicit fold bounds required')
        if not isinstance(seed,int) or not isinstance(config,dict) or not config:
            raise ValueError('Seed/config required')
        git_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        dirty=subprocess.check_output(['git','status','--porcelain'],text=True).strip()
        if dirty:raise ValueError('Commit implementation before registering a run; dirty source is not SHA-traceable')
        now=datetime.now(timezone.utc)
        run_id=run_id or f'{model}__{protocol_version}__fold{fold["fold_id"]}__seed{seed}__{now:%Y%m%dT%H%M%S%fZ}_{uuid.uuid4().hex[:8]}'
        if not re.fullmatch(r'[A-Za-z0-9_-]+',run_id):raise ValueError('Unsafe run ID')
        self.path=Path(root)/run_id
        self.path.mkdir(parents=True,exist_ok=False)
        self.run_id=run_id
        self.metadata=dict(run_id=run_id,model=model,protocol_version=protocol_version,git_sha=git_sha,
            config=config,config_hash=hashlib.sha256(canonical_json(config).encode()).hexdigest(),
            dataset_manifest_hash=dataset_manifest_hash,fold=fold,seed=seed,cost_mode=cost_mode,
            created_at=now.isoformat(),status='RUNNING',result_paths=[])
        self.write_json('run.json',self.metadata)

    def _destination(self,name):
        if (self.path/'completion.json').exists():raise FileExistsError('Completed run is immutable')
        dest=self.path/name
        if dest.resolve().parent != self.path.resolve():raise ValueError('Artifacts must be direct children of run')
        return dest

    def write_json(self,name,value):
        with self._destination(name).open('x',encoding='utf-8',newline='') as f:f.write(canonical_json(value))

    def write_csv(self,name,frame):
        with self._destination(name).open('x',encoding='utf-8',newline='') as f:
            frame.to_csv(f,index=False,lineterminator='\n')

    def save_checkpoint(self,name,state):
        import torch
        with self._destination(name).open('xb') as f:torch.save(state,f)

    def complete(self,status='COMPLETE'):
        if status not in {'COMPLETE','FAILED'}:raise ValueError('Unknown terminal status')
        files=sorted(p for p in self.path.iterdir() if p.is_file())
        self.write_json('completion.json',dict(run_id=self.run_id,status=status,
            completed_at=datetime.now(timezone.utc).isoformat(),result_paths=[p.name for p in files],
            sha256={p.name:sha256(p) for p in files}))

    @staticmethod
    def verify(path):
        path=Path(path)
        receipt=json.loads((path/'completion.json').read_text())
        for name,digest in receipt['sha256'].items():
            if Path(name).name!=name or sha256(path/name)!=digest:raise ValueError('Artifact hash mismatch')
        metadata=json.loads((path/'run.json').read_text())
        expected=hashlib.sha256(canonical_json(metadata['config']).encode()).hexdigest()
        if expected!=metadata['config_hash']:raise ValueError('Config hash mismatch')
        return dict(metadata,status=receipt['status'],result_paths=receipt['result_paths'])
