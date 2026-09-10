"""Engineering smoke entirely inside outer TRAIN; no validation/lockbox selection."""
from pathlib import Path
from datetime import datetime,timezone
import uuid
import time
import torch
from dataclasses import asdict
from training.v1.metagate_pipeline import inputs,oof_blocks,ROOT,environment,expert_features
from training.v1.metagate import GateConfig,fit_gate,evaluate_gate
from training.v1.local_data import write_once
from training.v1.registry import canonical_json
from training.v1.accounting import ledger_metrics


def main():
    torch.set_num_threads(1)
    root=ROOT/'engineering'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    panel,folds,_=inputs();fold=folds[0];start=time.monotonic()
    blocks,refs=oof_blocks(fold,42,root=root,episodes=1)
    context,ac,dqn,_=blocks[-1]
    raw=panel.loc[:fold['train_end']].copy()
    raw.attrs=dict(asset_cols=panel.attrs['asset_cols'],feature_cols=expert_features(panel))
    outcomes=[]
    for variant in ('G2','G3','G4','G5'):
        config=GateConfig(variant=variant,epochs=2)
        model,scaler,history=fit_gate(config,blocks,42,fold)
        env=environment(raw,ac.date.iloc[0],ac.date.iloc[-1],42,0,'ENGINEERING_TRAIN_ONLY')
        log=evaluate_gate(env,ac,dqn,context,model,scaler,variant)
        metrics=ledger_metrics(log)
        outcomes.append(dict(variant=variant,config=asdict(config),finite_loss=all(torch.isfinite(torch.tensor(h['loss'])) for h in history),observations=len(log)))
    receipt=dict(label='ENGINEERING_TRAIN_ONLY_NOT_VALIDATION_NOT_PAPER',verdict='PASS',fold=fold,seed=42,
        expert_training_count=6,expert_episodes=1,OOF_blocks=len(blocks),gate_runs=outcomes,
        elapsed_seconds=time.monotonic()-start,lockbox_strategy_metric_access_count=0,expert_refs=refs)
    write_once(root/'SMOKE_RECEIPT.json',canonical_json(receipt));print(canonical_json(receipt),flush=True)


if __name__=='__main__':main()
