"""One preregistered positive-score and incremental-cost gate; no tuning grid."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import options_evidence as d
from training.repair.options_cap_study import SOURCE,write,csv,constraints
from training.repair.options_v2 import save_log,verify_hashes
from training.v1.local_data import sha256
from training.v1.statistics import METRICS

CONFIG=dict(name='PositiveEvidence15',cap=.15,window=20,min_history=5,temperature=1.,cost_horizon=1,
    folds=d.FOLDS,seeds=d.o.SEEDS,cost_guards=['Fixed50_50','MetaCap0.15'],
    fold_guards=['wealth > Fixed','Sharpe >= Fixed','signed MDD >= Fixed'],
    scope='RETROSPECTIVE_REUSED_DEVELOPMENT_NOT_OOF',grid_size=1)

def choose(env,bw,ow,base,opt,i):
    scores=d.score_details(base,opt,i);gap=scores['score_gap'];history=slice(max(0,i-20),i)
    mu=float((opt.gross_return.iloc[history]-base.gross_return.iloc[history]).mean()) if i else 0.
    proposal=.15*np.tanh(max(0.,gap)/2) if i>=5 else 0.
    def fee(beta):
        target=(1-beta)*np.asarray(bw)+beta*np.asarray(ow)
        return float(env.transaction_cost*abs(env._smooth_target_weights(target)-env.weights).sum())
    base_fee=fee(0.);proposed_fee=fee(proposal);hurdle=max(0.,proposed_fee-base_fee)
    beta=proposal if proposal>0 and proposal*mu>hurdle else 0.
    return beta,dict(**scores,proposal_beta=float(proposal),past_gross_advantage=mu,
        benefit_fraction=float(proposal*mu),incremental_cost_hurdle=hurdle,
        base_preview_fee=base_fee,proposal_preview_fee=proposed_fee,predicted_cost_fraction=fee(beta),
        warmup=i<5,admitted=bool(beta>0))

def gate(env,base,opt):
    expected=env.dates[env.start_cutoff+1:env.end_index+1]
    for log in [base,opt]:
        if not log.seed.eq(env.seed_value).all() or not pd.DatetimeIndex(log.date).equals(expected):raise ValueError('Seed/calendar mismatch')
        d.o.ledger_metrics(log)
    if not base.decision_cutoff.equals(opt.decision_cutoff):raise ValueError('Cutoff mismatch')
    env.reset();previous=0.
    for i in range(len(base)):
        bw=np.asarray(base.iloc[i].executed_weights);ow=np.asarray(opt.iloc[i].executed_weights)
        beta,info=choose(env,bw,ow,base,opt,i);terminal=i==len(base)-1
        if terminal:beta=previous;info['predicted_cost_fraction']=0.;info['admitted']=False
        before=env.weights.copy();target=(1-beta)*bw+beta*ow;env.step(target);row=env.rows[-1]
        np.testing.assert_allclose(row['cost_fraction'],info['predicted_cost_fraction'],atol=1e-15,rtol=0)
        row.update(beta=beta,previous_beta=previous,**info,
            delta_block=bool(np.any(abs(target-before)>.05+1e-12)) and not terminal,
            risky_capacity_block=bool((before+np.clip(target-before,-.05,.05)).sum()>.7+1e-12) and not terminal,
            score_history_end=None if i==0 else str(base.date.iloc[i-1]))
        previous=beta
    result=d.o.ledger_frame(env.rows);constraints(result);return result

def select(result):
    means=result.groupby(['model','fold'])[list(METRICS)].mean();a=means.loc[CONFIG['name']];b=means.loc['Fixed50_50'];checks=[]
    for fold in [0,1]:
        x=a.loc[fold];y=b.loc[fold]
        checks.append(dict(fold=fold,wealth=bool(x.final_wealth>y.final_wealth+1e-12),sharpe=bool(x.sharpe>=y.sharpe-1e-12),drawdown=bool(x.max_drawdown>=y.max_drawdown-1e-12)))
    costs={m:bool(a.transaction_cost.mean()<=means.loc[m].transaction_cost.mean()+1e-12) for m in CONFIG['cost_guards']}
    accepted=all(all(r[k] for k in ['wealth','sharpe','drawdown']) for r in checks) and all(costs.values())
    return dict(status='DEVELOPMENT_CANDIDATE_ONLY' if accepted else 'NO_CANDIDATE',fold_checks=checks,cost_checks=costs,independent_test='BLOCKED')

def run(root,diagnostic,lock_path):
    started=time.perf_counter();sha=d.o.core.clean_sha();lock=json.loads(lock_path.read_text())
    if lock['config']!=CONFIG:raise ValueError('Config changed')
    verify_hashes(lock['source']);verify_hashes(lock['protected']);verify_hashes(lock['diagnostic'])
    write(root/'OPEN.json',dict(git_sha=sha,opened_at=d.o.now(),lock_sha256=sha256(lock_path)))
    panel,*_=d.o.load(SOURCE);timeline=pd.read_csv(SOURCE/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    logs={};records=[];manifest=[];replays=[]
    for fold in d.FOLDS:
        for seed in d.o.SEEDS:
            def env():
                e=d.o.environment(panel,fold['start'],fold['end'],seed,'positive_evidence');e.fold=fold['fold'];return e
            group={m:d.load_log(diagnostic/'logs'/f'fold{fold["fold"]}_{m}_seed{seed}.csv') for m in d.BASES}
            x=gate(env(),group['Fixed50_50'],group['OptionsEnsemble']);group[CONFIG['name']]=x
            y=gate(env(),group['Fixed50_50'],group['OptionsEnsemble'])
            np.testing.assert_array_equal(x.beta,y.beta);np.testing.assert_array_equal(x.next_value,y.next_value)
            for model,log in group.items():
                path=root/'logs'/f'fold{fold["fold"]}_{model}_seed{seed}.csv';save_log(path,log,timeline)
                saved=d.load_log(path);e=env();e.reset()
                for target in saved.target_weights:e.step(target)
                np.testing.assert_array_equal(saved.next_value,d.o.ledger_frame(e.rows).next_value)
                records.append(dict(fold=fold['fold'],seed=seed,model=model,**d.o.ledger_metrics(saved)))
                logs[(fold['fold'],seed,model)]=saved;manifest.append(dict(fold=fold['fold'],seed=seed,model=model,path=str(path),sha256=sha256(path)))
                replays.append(dict(fold=fold['fold'],seed=seed,model=model,status='PASS',sessions=len(saved)))
    d.summarize(root,records,logs,[(CONFIG['name'],m) for m in d.BASES]);csv(root/'LOG_MANIFEST.csv',pd.DataFrame(manifest));csv(root/'REPLAY.csv',pd.DataFrame(replays))
    selection=select(pd.DataFrame(records));write(root/'SELECTION.json',selection);verify_hashes(lock['protected'])
    write(root/'COMPLETE.json',dict(**selection,git_sha=sha,seconds=time.perf_counter()-started,finished_at=d.o.now(),logs=len(manifest),gate_replays=10,saved_target_replays=len(replays),historical=d.o.core.preserve(),protected_files=len(lock['protected']),lockbox_2025='CLOSED'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--diagnostic',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();run(a.output,a.diagnostic,a.lock)
