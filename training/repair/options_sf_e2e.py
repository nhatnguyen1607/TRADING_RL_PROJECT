"""Chronological frozen-checkpoint inference with private self-financing books."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from training.repair import options_evidence as d
from training.repair import options_positive_evidence as candidate
from training.repair.self_financing import transition
from training.repair.options_self_financing import MODELS,export
from training.repair.options_cap_study import SOURCE,write,csv
from training.repair.options_v2 import verify_hashes
from training.repair.shared_bootstrap import paired_many
from training.v1.local_data import sha256
from training.v1.statistics import METRICS

EXPERTS=list(d.o.ALGORITHMS)
FROZEN=Path('artifacts/options_self_financing_20261008')
CONFIG=dict(parent='831b782aedac02264c027206c18e855a34ce1c58',seeds=d.o.SEEDS,folds=d.FOLDS,models=MODELS,
    mode='FROZEN_CHECKPOINT_PRIVATE_SELF_FINANCING_FEEDBACK_NOT_RETRAINED',fee=.001,initial_cash=10000.,
    cap=.7,delta=.05,outer_cap=.15,score_window=20,temperature=1.,min_history=5,
    positive_formula='0.15*tanh(max(qopt-qbase,0)/2); prior gross benefit > positive incremental preview fee',
    fee_forecast='exact self-financing sizing at decision-known close, ZERO_PRICE_MOVE forecast; not execution-price oracle',
    gate_rule=candidate.CONFIG,account='private cash/value and units*decision_close/value, tiled across L=30',
    order='all decisions/proposals/scores before any next-close transition; terminal no trade',
    bootstrap=dict(block_lengths=[10,20,40],samples=2000,seed=11),scope='ALREADY_SEEN_2020_DEVELOPMENT')

class Book:
    def __init__(self):self.cash=10000.;self.units=np.zeros(3);self.rows=[]
    def account(self,prices):
        holdings=self.units*np.asarray(prices);value=float(self.cash+holdings.sum())
        return np.r_[self.cash/value,holdings/value],value
    def smooth(self,raw,prices):
        w=self.account(prices)[0][1:]
        return d.o.StrictDeltaEnv._smooth_target_weights(SimpleNamespace(weights=w,max_weight_delta=.05,max_total_allocation=.7),raw)
    def preview(self,target,prices):
        return transition(self.cash,self.units,prices,prices,target)[2]['cost_fraction']
    def execute(self,target,p0,p1,metadata):
        self.cash,self.units,row=transition(self.cash,self.units,p0,p1,target,cancel=metadata['terminal_order_cancelled'])
        row.update(metadata);self.rows.append(row)

def scores(base,opt):
    if len(base.rows)!=len(opt.rows):raise ValueError('History mismatch')
    def frame(b):return pd.DataFrame(b.rows,columns=['net_return','turnover','gross_return'])
    return d.score_details(frame(base),frame(opt),len(base.rows))

def positive(book,bw,ow,base,opt,prices,score):
    n=len(base.rows);gap=score['score_gap'];b=.15*np.tanh(max(0.,gap)/2) if n>=5 else 0.
    mu=float(np.mean([y['gross_return']-x['gross_return'] for x,y in zip(base.rows[-20:],opt.rows[-20:])])) if n else 0.
    f0=book.preview(book.smooth(bw,prices),prices)
    fb=book.preview(book.smooth((1-b)*bw+b*ow,prices),prices);hurdle=max(0.,fb-f0)
    beta=float(b) if b>0 and b*mu>hurdle else 0.
    return beta,dict(proposal_beta=float(b),past_gross_advantage=mu,benefit_fraction=float(b*mu),
        base_preview_fee=f0,proposal_preview_fee=fb,incremental_cost_hurdle=hurdle,
        predicted_cost_fraction=fb if beta>0 else f0,admitted=beta>0,warmup=n<5)

def validate_clock(clock,cutoff):
    decision=pd.Timestamp(clock['decision_time']);available=pd.Timestamp(clock['available_at_assumed']);quote=pd.Timestamp(clock['quote_session'])
    if decision.tz is None or available.tz is None:raise ValueError('Timezone required')
    if quote>=cutoff or available>decision or (cutoff-quote).days>7:raise ValueError('Unavailable quote')
    if pd.Timestamp(clock['quote_time_max'])>available:raise ValueError('Quote after assumed availability')

def rollout(panel,timeline,fold,seed,agent_factory=None):
    """No old action/target/beta files are read anywhere in this function."""
    d.o.seed_everything(seed);envs={m:d.o.environment(panel,fold['start'],fold['end'],seed,'sf_e2e',m) for m in EXPERTS}
    agents={m:(d.agent_for(e,m,seed) if agent_factory is None else agent_factory(m,e,seed)) for m,e in envs.items()}
    books={m:Book() for m in [*EXPERTS,*MODELS]};first=envs['DQN'];n=first.end_index-first.start_cutoff;previous_beta=0.
    for i in range(n):
        cutoff=first.dates[first.start_cutoff+i];execution=first.dates[first.start_cutoff+i+1]
        p0=panel.loc[cutoff,['Close_SPY','Close_SH','Close_TLT']].to_numpy(float)
        clock=timeline.loc[cutoff];validate_clock(clock,cutoff);terminal=i==n-1
        raw={};targets={};extra={}
        # Phase A: account-state and decisions use ONLY the decision close/history.
        for m,e in envs.items():
            account,value=books[m].account(p0);e.current_step=e.start_cutoff+i;e.cash_weight=account[0];e.weights=account[1:].copy()
            state=e._get_obs();action=d.act(agents[m],m,state);raw[m]=e.portfolios[action].astype(float)
            targets[m]=books[m].smooth(raw[m],p0)
            extra[m]=dict(action_index=action,decision_account=state[-1,-4:].tolist(),decision_equity=value,state_end_date=str(cutoff))
        base=books['Fixed50_50'];opt=books['OptionsEnsemble']
        raw['Fixed50_50']=.5*targets['AC']+.5*targets['DQN']
        raw['OptionsEnsemble']=.5*targets['OptionsPPO']+.5*targets['OptionsDQN']
        for m in ['Fixed50_50','OptionsEnsemble']:targets[m]=books[m].smooth(raw[m],p0)
        score=scores(base,opt)
        for book in [base,opt]:
            if book.rows and pd.Timestamp(book.rows[-1]['date'])>cutoff:raise ValueError('Future score observation')
        bw,ow=targets['Fixed50_50'],targets['OptionsEnsemble']
        beta,info=positive(books['PositiveEvidence15'],bw,ow,base,opt,p0,score)
        if terminal:beta=previous_beta;info['predicted_cost_fraction']=0.;info['admitted']=False
        betas={'Fixed50_50':0.,'OptionsEnsemble':1.,'Constant15':.15,'MetaCap0.15':score['beta_after_cap'],'PositiveEvidence15':beta}
        for m in ['Constant15','MetaCap0.15','PositiveEvidence15']:
            raw[m]=(1-betas[m])*bw+betas[m]*ow;targets[m]=books[m].smooth(raw[m],p0)
        for m in MODELS:
            account,value=books[m].account(p0)
            extra[m]=dict(beta=betas[m],decision_account=account.tolist(),decision_equity=value,
                score_history_count=len(base.rows),score_history_end=None if not base.rows else base.rows[-1]['date'],**score)
        extra['PositiveEvidence15'].update(info)
        # Phase B: only AFTER all orders are fixed may next-close prices be read.
        p1=panel.loc[execution,['Close_SPY','Close_SH','Close_TLT']].to_numpy(float)
        for m,book in books.items():
            before=book.account(p0)[0][1:]
            assert targets[m].sum()<=.7+1e-12 and max(abs(targets[m]-before))<=.05+1e-12
            meta=dict(date=str(execution),decision_cutoff=str(cutoff),execution_date=str(execution),fold=fold['fold'],seed=seed,
                terminal_order_cancelled=terminal,raw_proposal=raw[m].tolist(),**extra[m])
            for col in ['quote_session','available_at_assumed','decision_time','quote_time_min','quote_time_max']:meta[col]=str(clock[col])
            book.execute(targets[m],p0,p1,meta)
            if m=='PositiveEvidence15':book.rows[-1]['fee_forecast_error']=book.rows[-1]['cost_fraction']-info['predicted_cost_fraction']
        previous_beta=beta
    return {m:d.o.ledger_frame(b.rows) for m,b in books.items()}

def compare(root,new_logs):
    """Post-run analysis only: prior published traces never drive rollout."""
    days=[];actions=[];frozen_records=[]
    for fold in d.FOLDS:
        for seed in d.o.SEEDS:
            for m in EXPERTS:
                old=d.load_log(d.PRIOR/'logs'/f'fold{fold["fold"]}_{m}_seed{seed}.csv');new=new_logs[(fold['fold'],seed,m)]
                for i,row in new.iterrows():
                    oa=int(old.iloc[i].action_index)
                    actions.append(dict(fold=fold['fold'],seed=seed,model=m,date=row.date,decision_cutoff=row.decision_cutoff,old_action=oa,new_action=int(row.action_index),changed=oa!=row.action_index,
                        old_account=json.dumps([1-sum(old.iloc[i].previous_weights),*old.iloc[i].previous_weights]),new_account=json.dumps(row.decision_account)))
            for m in MODELS:
                old=d.load_log(FROZEN/'logs'/f'fold{fold["fold"]}_{m}_seed{seed}.csv');new=new_logs[(fold['fold'],seed,m)]
                assert old.date.equals(new.date)
                frozen_records.append(dict(fold=fold['fold'],seed=seed,model=m,**d.o.ledger_metrics(old)))
                for i,row in new.iterrows():
                    x=old.iloc[i];ob={'Fixed50_50':0.,'OptionsEnsemble':1.,'Constant15':.15}.get(m,float(x.beta))
                    target_old=np.asarray(x.target_weights);delta=np.asarray(row.target_weights)-target_old
                    days.append(dict(fold=fold['fold'],seed=seed,model=m,date=row.date,decision_cutoff=row.decision_cutoff,
                        terminal=bool(row.terminal_order_cancelled),old_beta=ob,new_beta=row.beta,beta_delta=row.beta-ob,
                        target_l1_delta=float(abs(delta).sum()),old_target=json.dumps(target_old.tolist()),new_target=json.dumps(row.target_weights),
                        executed_l1_delta=float(abs(np.asarray(row.executed_weights)-np.asarray(x.executed_weights)).sum()),
                        old_turnover=x.turnover,new_turnover=row.turnover,turnover_delta=row.turnover-x.turnover,
                        old_cost=x.cost_dollars,new_cost=row.cost_dollars,cost_delta=row.cost_dollars-x.cost_dollars,
                        old_equity=x.next_value,new_equity=row.next_value,equity_delta=row.next_value-x.next_value))
    daily=pd.DataFrame(days);action=pd.DataFrame(actions);csv(root/'DAILY_POLICY_DIFF.csv',daily);csv(root/'DAILY_ACTION_DIFF.csv',action)
    csv(root/'CHANGED_ACTIONS.csv',action[action.changed]);csv(root/'SEED44_POLICY_DIFF.csv',daily[daily.seed==44]);csv(root/'SEED44_ACTION_DIFF.csv',action[action.seed==44])
    csv(root/'FROZEN_PER_FOLD_SEED.csv',pd.DataFrame(frozen_records))
    return pd.DataFrame(frozen_records)

def run(root,lock_path):
    start=time.perf_counter();torch.set_num_threads(1);sha=d.o.core.clean_sha();lock=json.loads(lock_path.read_text())
    assert lock['config']==CONFIG;verify_hashes(lock['source']);verify_hashes(lock['protected'])
    write(root/'OPEN.json',dict(git_sha=sha,opened_at=d.o.now(),lock_sha256=sha256(lock_path)))
    panel,*_=d.o.load(SOURCE);timeline=pd.read_csv(SOURCE/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    logs={};records=[];manifest=[];checks=[]
    for fold in d.FOLDS:
        for seed in d.o.SEEDS:
            result=rollout(panel,timeline,fold,seed);repeat=rollout(panel,timeline,fold,seed)
            for m,log in result.items():
                pd.testing.assert_frame_equal(log,repeat[m],check_exact=True)
                out=root/'logs'/f'fold{fold["fold"]}_{m}_seed{seed}.csv';export(out,log)
                manifest.append(dict(fold=fold['fold'],seed=seed,model=m,path=str(out),sha256=sha256(out)))
                records.append(dict(fold=fold['fold'],seed=seed,model=m,**d.o.ledger_metrics(log)));logs[(fold['fold'],seed,m)]=log
                checks.append(dict(fold=fold['fold'],seed=seed,model=m,status='PASS',sessions=len(log)))
            print('requeried twice',fold['fold'],seed,flush=True)
    write(root/'ROLLOUTS_FINISHED_BEFORE_OLD_LOG_ANALYSIS.json',dict(finished_at=d.o.now(),logs=len(logs)))
    frozen=compare(root,logs);frame=pd.DataFrame(records)
    d.summarize(root,records,logs,[('PositiveEvidence15',m) for m in ['Fixed50_50','MetaCap0.15','Constant15','OptionsEnsemble']])
    old=frozen.set_index(['fold','seed','model']);new=frame[frame.model.isin(MODELS)].set_index(['fold','seed','model'])
    differences=new[list(METRICS)]-old[list(METRICS)];csv(root/'DELTA_VS_FROZEN_FOLD_SEED.csv',differences.reset_index());csv(root/'DELTA_VS_FROZEN_PER_SEED.csv',differences.groupby(['model','seed']).mean().reset_index())
    csv(root/'PAIRED_PER_SEED.csv',pd.read_csv(root/'PAIRED.csv').groupby(['model','comparator','seed'])[list(METRICS)].mean().reset_index())
    csv(root/'LOG_MANIFEST.csv',pd.DataFrame(manifest));csv(root/'DETERMINISM.csv',pd.DataFrame(checks));selection=candidate.select(frame)
    write(root/'COST_GATE.json',selection);verify_hashes(lock['protected'])
    write(root/'COMPLETE.json',dict(selection=selection,seconds=time.perf_counter()-start,git_sha=sha,finished_at=d.o.now(),logs=len(logs),rollout_passes=20,expert_checkpoint_passes=100,
        historical=d.o.core.preserve(),protected_files=len(lock['protected']),trained=False,lockbox_2025='CLOSED'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();run(a.output,a.lock)
