"""One preregistered, cost break-even outer inaction rule; no fitting/grid."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair import options_sf_train as train
from training.repair import options_sf_e2e as e
from training.repair.options_notrade_diagnostic import OLD,ROOT,DOC
from training.repair.options_sf_e2e_verify import load
from training.repair.options_cap_study import write,csv
from training.repair.options_self_financing import export
from training.repair.shared_bootstrap import paired_many
from training.repair.options_v2 import verify_hashes
from training.v1.local_data import sha256
from training.v1.statistics import METRICS

NAME='CostBreakEvenHold15'
BASES=['Fixed50_50','MetaCap0.15','Constant15','OptionsEnsemble']
CONFIG=dict(name=NAME,fee=.001,risky_cap=.7,delta=.05,beta_cap=.15,window=20,min_history=5,
    forecast_horizon_sessions=1,break_even_multiplier=1.,tolerance=1e-12,seeds=[11,22,33,44,55],
    bootstrap=dict(block_lengths=[10,20,40],samples=2000,seed=11),
    gate='unchanged options_positive_evidence.select; rename candidate for adapter only',
    hold='retain cash and units; conditional risk check at execution; no beta recomputation at fill',
    scope='DEVELOPMENT/EXPLORATORY; no independent confirmation; no expert retraining')

def plan(book,bw,ow,history,prices,score):
    """Decision stage: no execution prices or current realized returns accepted."""
    beta=float(score['beta_after_cap']);assert 0<=beta<=.15
    weights=book.account(prices)[0][1:];raw=(1-beta)*np.asarray(bw)+beta*np.asarray(ow)
    target=book.smooth(raw,prices);mu=np.zeros(3)
    if history:
        mu=np.mean([np.asarray(r['execution_prices'])/np.asarray(r['previous_prices'])-1 for r in history[-20:]],axis=0)
    benefit=float((target-weights)@mu);fee=book.preview(target,prices)
    warmup=len(history)<5
    # Strict economic break-even, with no calibrated multiplier or return horizon.
    hold=not warmup and benefit<=fee
    return dict(proposal_beta=beta,raw_proposal=raw.tolist(),target_weights=target.tolist(),decision_weights=weights.tolist(),
        past_asset_mean=mu.tolist(),predicted_gross_benefit=benefit,predicted_fee=fee,hold_requested=bool(hold),warmup=warmup)

def fill(book,proposal,p0,p1,previous_beta,terminal=False):
    """Precommitted fill contingency: only risk feasibility uses current fill price."""
    drift=book.account(p1)[0][1:];known=np.asarray(proposal['decision_weights'])
    feasible=bool(drift.sum()<=.7+1e-12 and max(abs(drift-known))<=.05+1e-12)
    hold=bool(terminal or (proposal['hold_requested'] and feasible))
    target=np.asarray(proposal['target_weights'])
    assert target.sum()<=.7+1e-12 and max(abs(target-known))<=.05+1e-12
    cash,units,row=e.transition(book.cash,book.units,p0,p1,target,cancel=hold)
    book.cash=cash;book.units=units
    row.update(proposal)
    row.update(beta=float(previous_beta if hold else proposal['proposal_beta']),hold_feasible=feasible,order_cancelled=hold,
        terminal_order_cancelled=bool(terminal),risk_override=bool(proposal['hold_requested'] and not feasible and not terminal),
        reason='TERMINAL' if terminal else 'HOLD' if hold else 'RISK_OVERRIDE' if proposal['hold_requested'] else 'WARMUP' if proposal['warmup'] else 'BENEFIT_GT_FEE')
    return row

def gate(base,opt):
    """Inputs are newly regenerated independent private branches, never old policy logs.

    Sequential slicing makes the score/forecast history boundary explicit. A branch
    has no feedback from an outer comparator, so this factorization is exact.
    """
    assert base.date.equals(opt.date);book=e.Book();previous_beta=0.;a=e.Book();b=e.Book()
    for i in range(len(base)):
        r=base.iloc[i];s=opt.iloc[i];cut=pd.Timestamp(r.decision_cutoff)
        e.validate_clock(r,cut)
        if a.rows:assert pd.Timestamp(a.rows[-1]['date'])<=cut
        score=e.scores(a,b);p0=np.asarray(r.previous_prices)
        proposal=plan(book,r.target_weights,s.target_weights,a.rows,p0,score)
        # No current/future return is supplied to plan. Fill prices arrive only here.
        row=fill(book,proposal,p0,np.asarray(r.execution_prices),previous_beta,bool(r.terminal_order_cancelled))
        row.update({k:r[k] for k in ['date','decision_cutoff','execution_date','fold','seed','quote_session','available_at_assumed','decision_time','quote_time_min','quote_time_max']})
        row.update(score);row['score_history_count']=len(a.rows);row['score_history_end']=None if not a.rows else a.rows[-1]['date']
        book.rows.append(row);previous_beta=row['beta'];a.rows.append(r.to_dict());b.rows.append(s.to_dict())
    return e.d.o.ledger_frame(book.rows)

def select(frame):
    adapted=frame[frame.model.isin([NAME,*BASES])].copy()
    adapted.loc[adapted.model==NAME,'model']=e.candidate.CONFIG['name']
    return e.candidate.select(adapted)

def factory_for(registry):
    def factory(model,env,seed):
        ref=next(r for r in registry['fits'] if r['model']==model and r['seed']==seed)
        assert sha256(ref['checkpoint'])==ref['checkpoint_hash']
        state=torch.load(ref['checkpoint'],weights_only=False,map_location='cpu')
        assert state['identity']==registry['identity'] and not state['pilot'] and state['seed']==seed and state['model']==model
        agent=e.d.o.core.make_agent(env,e.d.o.ALGORITHMS[model]);e.d.o.core.restore(agent,state['state'])
        if hasattr(agent,'epsilon'):agent.epsilon=0.
        for module in vars(agent).values():
            if isinstance(module,torch.nn.Module):module.eval()
        return agent
    return factory

def verify_log(x):
    q0=np.stack(x.units_before);q1=np.stack(x.units_after);p=np.stack(x.execution_prices);trade=np.stack(x.trade_dollars)
    np.testing.assert_allclose(trade,(q1-q0)*p,atol=1e-9,rtol=1e-12)
    np.testing.assert_allclose(x.cost_dollars,.001*abs(trade).sum(axis=1),atol=1e-9)
    np.testing.assert_allclose(x.cash_after,x.cash_before-trade.sum(axis=1)-x.cost_dollars,atol=1e-9)
    np.testing.assert_allclose(x.next_value,x.cash_after+(q1*p).sum(axis=1),atol=1e-9)
    np.testing.assert_array_equal(q1[:-1],q0[1:]);np.testing.assert_array_equal(x.cash_after.iloc[:-1],x.cash_before.iloc[1:])
    hold=x.order_cancelled.to_numpy(bool);np.testing.assert_array_equal(q1[hold],q0[hold]);assert (x.cost_dollars[hold]==0).all()
    nonterminal=~x.terminal_order_cancelled.to_numpy(bool);actual=np.stack(x.executed_weights);known=np.stack(x.decision_weights)
    assert (actual[nonterminal].sum(axis=1)<=.7+1e-12).all()
    assert np.max(abs(actual[nonterminal]-known[nonterminal]))<=.05+1e-12
    assert x.beta.between(0,.15).all() and x.proposal_beta.between(0,.15).all()

def run(output,lockpath):
    start=time.perf_counter();torch.set_num_threads(1);lock=json.loads(lockpath.read_text())
    assert lock['config']==CONFIG;verify_hashes(lock['source']);verify_hashes(lock['protected']);verify_hashes(lock['diagnostic'])
    panel,cfg,_,_=train.load(OLD);registry=json.loads((OLD/'REGISTRY_LOCK.json').read_text());factory=factory_for(registry)
    timeline=pd.read_csv(OLD/'TIMELINE.csv',index_col=0);timeline.index=pd.to_datetime(timeline.index)
    sha=e.d.o.core.clean_sha();write(output/'OPEN.json',dict(opened_at=e.d.o.now(),git_sha=sha,lock_sha256=sha256(lockpath)))
    manifests=[];checks=[];decision=None
    for group,folds in cfg['eval_groups'].items():
        if group!='development':
            if decision['status']=='NO_CANDIDATE':
                write(output/'EXPLORATORY_NOT_RUN.json',dict(reason='DEVELOPMENT_GATE_FAILED',candidate_2021_2022_evaluated=False));break
            frozen={r['path']:r['sha256'] for r in manifests}
            write(output/'DEVELOPMENT_LOCK_BEFORE_EXPLORATORY.json',dict(locked_at=e.d.o.now(),gate=decision,artifacts=frozen,source=lock['source']))
        logs={};records=[]
        for fold in folds:
            for seed in e.d.o.SEEDS:
                result=e.rollout(panel,timeline,fold,seed,factory)
                # Independent repeat of expert/branch inference; old logs are comparison evidence only.
                repeat=e.rollout(panel,timeline,fold,seed,factory)
                for m,x in result.items():pd.testing.assert_frame_equal(x,repeat[m],check_exact=True)
                for m in BASES:
                    old=load(OLD/'evaluation'/group/'logs'/f'fold{fold["fold"]}_{m}_seed{seed}.csv')
                    for k in ['next_value','cost_dollars','beta','target_weights','units_after']:
                        np.testing.assert_array_equal(np.asarray(result[m][k].tolist()),np.asarray(old[k].tolist()))
                result[NAME]=gate(result['Fixed50_50'],result['OptionsEnsemble'])
                again=gate(repeat['Fixed50_50'],repeat['OptionsEnsemble']);pd.testing.assert_frame_equal(result[NAME],again,check_exact=True);verify_log(result[NAME])
                for m in [*BASES,NAME]:
                    x=result[m];path=output/group/'logs'/f'fold{fold["fold"]}_{m}_seed{seed}.csv';export(path,x)
                    if m==NAME:verify_log(load(path))
                    manifests.append(dict(group=group,fold=fold['fold'],seed=seed,model=m,path=str(path),sha256=sha256(path)))
                    logs[(fold['fold'],seed,m)]=x;records.append(dict(group=group,fold=fold['fold'],seed=seed,model=m,sessions=len(x),**e.d.o.ledger_metrics(x)))
                checks.append(dict(group=group,fold=fold['fold'],seed=seed,inference_repeat='EXACT_PASS',incumbents_vs_frozen='EXACT_PASS',candidate_repeat='EXACT_PASS',saved_ledger='PASS'))
                print('replayed',group,fold['fold'],seed,flush=True)
        frame=pd.DataFrame(records);out=output/group;csv(out/'PER_FOLD_SEED.csv',frame)
        per=frame.groupby(['model','seed'])[list(METRICS)].mean().reset_index();csv(out/'PER_SEED.csv',per)
        csv(out/'SUMMARY.csv',pd.DataFrame([dict(model=m,metric=k,mean=g[k].mean(),sample_sd=g[k].std(ddof=1)) for m,g in per.groupby('model') for k in METRICS]))
        comparisons=[(NAME,m) for m in BASES];pairs=[]
        for a,b in comparisons:
            for fold in folds:
                for seed in e.d.o.SEEDS:
                    ma=e.d.o.ledger_metrics(logs[(fold['fold'],seed,a)]);mb=e.d.o.ledger_metrics(logs[(fold['fold'],seed,b)])
                    pairs.append(dict(model=a,comparator=b,fold=fold['fold'],seed=seed,**{k:ma[k]-mb[k] for k in METRICS}))
        pairs=pd.DataFrame(pairs);csv(out/'PAIRED_FOLD_SEED.csv',pairs)
        csv(out/'PAIRED_PER_SEED.csv',pairs.groupby(['model','comparator','seed'])[list(METRICS)].mean().reset_index())
        csv(out/'CI.csv',paired_many(logs,comparisons,**CONFIG['bootstrap']))
        if group=='development':decision=select(frame);write(output/'COST_GATE.json',decision)
    csv(output/'LOG_MANIFEST.csv',pd.DataFrame(manifests));csv(output/'REPLAY_RECEIPT.csv',pd.DataFrame(checks))
    verify_hashes(lock['protected']);verify_hashes(lock['source'])
    write(output/'COMPLETE.json',dict(seconds=time.perf_counter()-start,finished_at=e.d.o.now(),git_sha=sha,gate=decision,
        historical=e.d.o.core.preserve(),protected=len(lock['protected']),checkpoint_count=len(registry['fits']),trained=False,
        vendor_delivery_revision='UNKNOWN',lockbox_2025='CLOSED'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'run');p.add_argument('--lock',type=Path,default=DOC/'CONFIG_LOCK.json');a=p.parse_args();run(a.output,a.lock)
