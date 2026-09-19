"""Synthetic-only Gen3 dry run. Research training is intentionally unavailable."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from training.v1.gen3_hold_dqn import HoldPortfolioEnv,HoldDQNAgent,future_plan
from training.v1.seeds import seed_everything


def dry_run():
    torch.set_num_threads(1);seed_everything(42)
    index=pd.bdate_range('2010-01-01',periods=40)
    frame=pd.DataFrame({f'feature{i}':np.zeros(40) for i in range(48)},index=index)
    assets=['Close_SPY','Close_SH','Close_TLT']
    for name in assets:frame[name]=100.
    frame.attrs=dict(feature_cols=[f'feature{i}' for i in range(48)],asset_cols=assets)
    env=HoldPortfolioEnv(frame,score_start=index[30],score_end=index[-1])
    model=HoldDQNAgent(env.observation_space.shape)
    with torch.no_grad():shape=list(model.policy_net(torch.tensor(env.reset()).unsqueeze(0)).shape)
    plan=future_plan()
    return dict(label='SYNTHETIC_SOFTWARE_DRY_RUN_NOT_RESEARCH',output_shape=shape,
        observation_shape=list(env.observation_space.shape),primary_fits=50,hold_only_fits=50,
        total_future_fits=len(plan),plan=plan,optimizer_steps=0,research_training_started=False,
        real_fold_performance_accessed=False,FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run',action='store_true',required=True)
    p.parse_args();print(json.dumps(dry_run(),indent=2,sort_keys=True))


if __name__=='__main__':main()
