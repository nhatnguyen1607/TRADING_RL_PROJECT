"""Local-only data preparation and deliberately tiny V1 integration smoke.

python -m scripts.run_v1_foundation --prepare-data
python -m scripts.run_v1_foundation --smoke --allow-proxy-data --seeds 42
"""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import json
from pathlib import Path
import uuid
import pandas as pd
import torch
from training.v1.local_data import create_snapshot,write_once,sha256
from training.v1.data import select_features
from training.v1.folds import walk_forward,fold_table,prepare_fold,partition_context
from training.v1.environment import CausalPortfolioEnv
from training.v1.accounting import ledger_frame,ledger_metrics
from training.v1.classical import ClassicalPolicy
from training.v1.experts import ExpertConfig,fit_expert,evaluate_test_expert
from training.v1.ensemble import evaluate_ensemble,load_expert_run
from training.v1.registry import RunRegistry,canonical_json
from training.v1.seeds import seed_everything,seed_list
from training.v1.statistics import aggregate_metrics,paired_bootstrap

LABEL='SMOKE_ONLY_NOT_PAPER_RESULT'


def prepare_data():
    prices,groups,manifest,digest=create_snapshot()
    folds=walk_forward(prices.index)
    write_once('artifacts/upgrade_v1/folds/fold_plan.csv',fold_table(folds).to_csv(index=False,lineterminator='\n'))
    return prices,groups,digest


def run_smoke(seeds,allow_proxy=False):
    if not allow_proxy:raise ValueError('EXTERNAL_DATA_REQUIRED: smoke requires explicit --allow-proxy-data')
    seeds=seed_list(seeds)
    if len(seeds)>2:raise ValueError('Phase 3 permits only one or two smoke seeds')
    prices,groups,digest=prepare_data()
    features=select_features(groups,'F1')
    # Tiny pipeline fixture, distinct from the scientifically sized fold_plan.csv.
    fold=walk_forward(prices.index[:190],train_n=120,val_n=30,test_n=40)[0]
    bounds={k:str(v) if isinstance(v,pd.Timestamp) else v for k,v in asdict(fold).items()}
    cfg=ExpertConfig()
    env_config=dict(window_size=30,transaction_cost=.001,max_total_allocation=.70,max_weight_delta=.08)
    common=dict(label=LABEL,feature_group='F1',feature_names=list(features),environment=env_config,
                expert_config=asdict(cfg),fold=bounds,data_quality='LOCAL_PROXY_NOT_PRIMARY',
                execution='AFTER_CUTOFF_NEXT_CLOSE',terminal='CANCEL_FINAL_NEW_TARGET_NO_LIQUIDATION',
                weight_accounting='TARGET_WEIGHT_L1_NO_SHARE_DRIFT',torch_threads=1)
    common['past_price_context_rows']=61
    torch.set_num_threads(1)
    root=Path('artifacts/upgrade_v1/smoke')/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=False)
    write_once(root/'SMOKE_ONLY_NOT_PAPER_RESULT.txt',LABEL+'\nTiny pipeline fixture, not the primary walk-forward experiment.\n')
    rows=[];pairs={};paths=[]
    for seed in seeds:
        logs={};expert_paths={}
        for model in ['DQN','AC',*ClassicalPolicy.NAMES,'Fixed50_50_V1Causal','HistoricalAdaptive_V1Causal']:
            config=dict(common,model=model)
            if model in ClassicalPolicy.NAMES:
                config['classical']=dict(lookback=60,min_observations=20,shrinkage=.1,ridge=1e-6,target_daily_vol=.01)
            if model in ['Fixed50_50_V1Causal','HistoricalAdaptive_V1Causal']:
                config['experts']={k:dict(path=str(p),completion_sha256=sha256(p/'completion.json')) for k,p in expert_paths.items()}
                config['ensemble']=dict(alpha=.5) if model=='Fixed50_50_V1Causal' else dict(window=20,temperature=1.,bounds=[.25,.75],drawdown_penalty=1.5,turnover_penalty=.35)
            run=RunRegistry(root,model=model,config=config,dataset_manifest_hash=digest,fold=bounds,seed=seed)
            try:
                transformed,scaler=prepare_fold(features,fold,run.run_id)
                frame=prices.loc[transformed.index].join(transformed)
                frame.attrs=dict(asset_cols=list(prices),feature_cols=list(transformed))
                def env(partition):
                    context_rows=env_config['window_size'] if partition=='train' else max(env_config['window_size'],61)
                    context,start,end=partition_context(frame,fold,partition,context_rows)
                    return CausalPortfolioEnv(context,score_start=start,score_end=end,seed=seed,
                                              run_id=run.run_id,fold=fold.fold_id,**env_config)
                run.write_json('scaler.json',dict(scaler.snapshot(),label=LABEL))
                seed_everything(seed)
                if model in ['DQN','AC']:
                    agent,history=fit_expert(env('train'),env('validation'),fold,model,cfg)
                    log=evaluate_test_expert(env('test'),agent,model,fold)
                    run.write_json('training.json',dict(label=LABEL,history=history,provenance=agent.v1_provenance))
                    net=agent.policy_net if model=='DQN' else agent.model
                    run.save_checkpoint('checkpoint.pt',dict(state_dict=net.state_dict(),provenance=agent.v1_provenance,
                                                             label=LABEL,config_hash=run.metadata['config_hash']))
                    logs[model]=log;expert_paths[model]=run.path
                elif model in ClassicalPolicy.NAMES:
                    e=env('test');e.reset();policy=ClassicalPolicy(model,**config['classical'])
                    while not e.done:e.step(policy(e))
                    log=ledger_frame(e.rows)
                    run.write_json('diagnostics.json',dict(label=LABEL,decisions=policy.diagnostics))
                else:
                    ac_stream,ac_meta=load_expert_run(expert_paths['AC'])
                    dqn_stream,dqn_meta=load_expert_run(expert_paths['DQN'])
                    if ac_meta['dataset_manifest_hash']!=digest or dqn_meta['dataset_manifest_hash']!=digest:
                        raise ValueError('Unmatched expert dataset')
                    log=evaluate_ensemble(env('test'),ac_stream,dqn_stream,adaptive=model.startswith('Historical'))
                log['label']=LABEL
                metrics=ledger_metrics(log)
                run.write_csv('trades.csv',log)
                run.write_json('metrics.json',dict(label=LABEL,**metrics))
                run.complete();RunRegistry.verify(run.path)
                paths.append(str(run.path))
                rows.append(dict(model=model,fold=fold.fold_id,seed=seed,label=LABEL,**metrics))
                meta=dict(dataset_manifest_hash=digest,protocol_version='v1_causal',cost_mode=run.metadata['cost_mode'],
                          test_start=bounds['test_start'],test_end=bounds['test_end'])
                pairs.setdefault(model,{})[(fold.fold_id,seed)]=(log,meta)
                print(f'{model}: PASS ({len(log)} test rows, seed {seed})',flush=True)
            except Exception:
                if not (run.path/'completion.json').exists():run.complete('FAILED')
                raise
    results=pd.DataFrame(rows)
    summary=aggregate_metrics(results,samples=100,seed=42);summary['label']=LABEL
    paired=paired_bootstrap(pairs['HistoricalAdaptive_V1Causal'],pairs['Fixed50_50_V1Causal'],samples=100,block_length=5,seed=42)
    paired['label']=LABEL
    write_once(root/'metrics.csv',results.to_csv(index=False,lineterminator='\n'))
    write_once(root/'aggregate.csv',summary.to_csv(index=False,lineterminator='\n'))
    write_once(root/'paired_diagnostic.csv',paired.to_csv(index=False,lineterminator='\n'))
    write_once(root/'SMOKE_RECEIPT.json',canonical_json(dict(verdict='PASS',label=LABEL,seeds=seeds,
        fold=bounds,dataset_manifest_hash=digest,run_paths=paths,primary_results=False,
        limitation='ONE_TINY_PROXY_FOLD_CI_NOT_INFORMATIVE',
        artifacts_sha256={name:sha256(root/name) for name in ['metrics.csv','aggregate.csv','paired_diagnostic.csv']})))
    print(str(root),flush=True)
    return root


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-data',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--allow-proxy-data',action='store_true')
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    args=parser.parse_args()
    if args.smoke:run_smoke(args.seeds,args.allow_proxy_data)
    elif args.prepare_data:
        p,_,h=prepare_data();print(h,p.index.min(),p.index.max(),len(p))
    else:parser.error('Choose --prepare-data or --smoke')
