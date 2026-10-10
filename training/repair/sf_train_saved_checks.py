"""Read-only verification of completed fresh-fit exported books (writes new receipts)."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from training.repair.options_sf_train import ROOT,load,o,e2e,environment,write,csv,sha256,verify_hashes
from training.repair.options_sf_e2e_verify import load as read_log
from training.v1.statistics import METRICS

def verify(root):
    started=time.perf_counter();root=Path(root);panel,cfg,split,lock=load(root);out=root/'evaluation'
    registry=json.loads((root/'REGISTRY_LOCK.json').read_text());opening=json.loads((out/'OPEN.json').read_text())
    assert opening['registry_hash']==sha256(root/'REGISTRY_LOCK.json')
    assert pd.Timestamp(opening['opened_at'])>=pd.Timestamp(registry['locked_at'])>pd.Timestamp(lock['locked_at'])
    torch.set_num_threads(1);validation_checks=[];resume_checks=[]
    for fit in registry['fits']:
        complete=json.loads((Path(fit['checkpoint']).parent/'COMPLETE.json').read_text())
        assert pd.Timestamp(complete['finished_at'])<=pd.Timestamp(registry['locked_at'])
        assert sha256(fit['checkpoint'])==fit['checkpoint_hash']
        state=torch.load(fit['checkpoint'],map_location='cpu',weights_only=False)
        assert (state['model'],state['seed'],state['epoch'],state['pilot'])==(fit['model'],fit['seed'],fit['best_epoch'],False)
        env=environment(panel,split['validation_start'],split['validation_end'],fit['seed'],'validation_replay',fit['model'])
        agent=o.core.make_agent(env,o.ALGORITHMS[fit['model']]);o.core.restore(agent,state['state'])
        replay=o.core.evaluate(env,agent,o.ALGORITHMS[fit['model']]);actual=o.ledger_metrics(replay)
        expected=complete['history'][fit['best_epoch']-1]['validation']
        for metric in METRICS:np.testing.assert_allclose(actual[metric],expected[metric],atol=1e-9,rtol=1e-12)
        validation_checks.append(dict(model=fit['model'],seed=fit['seed'],best_epoch=fit['best_epoch'],sessions=len(replay),
            maximum_metric_difference=max(abs(actual[k]-expected[k]) for k in METRICS),status='PASS'))
        def expected_updates(epoch):
            return {'DQN':1168*epoch//4-15,'OptionsDQN':1168*epoch//4-15,
                    'AC':293*epoch,'SAC':1168*epoch-127,'OptionsPPO':40*epoch}[fit['model']]
        for checkpoint,epoch in [(state['state'],fit['best_epoch'])]:
            for name,value in checkpoint.items():
                if isinstance(value,dict) and 'param_groups' in value:
                    steps=[int(x['step']) for x in value['state'].values() if 'step' in x]
                    assert steps and set(steps)=={expected_updates(epoch)},(fit['model'],name,steps,epoch)
        resume=torch.load(Path(fit['checkpoint']).parent/'RESUME.pt',map_location='cpu',weights_only=False)
        for name,value in resume['agent'].items():
            if isinstance(value,dict) and 'param_groups' in value:
                steps=[int(x['step']) for x in value['state'].values() if 'step' in x]
                assert steps and set(steps)=={expected_updates(20)}
        memory=resume['attributes'].get('memory',[]);sampled=0
        if fit['model'] in ['DQN','OptionsDQN','SAC']:
            expected_length=min(23360,50000 if fit['model']=='SAC' else 20000)
            assert len(memory)==expected_length
            features=cfg['core_features']+(o.OPTIONS if fit['model'].startswith('Options') else [])
            market=panel.loc[:split['train_end'],features].to_numpy(dtype=np.float32)
            for j in [0,len(memory)//2,len(memory)-1]:
                a,action,reward,b,done=memory[j];k=(23360-len(memory)+j)%1168
                np.testing.assert_array_equal(a[:,:-4],market[k:k+30]);np.testing.assert_array_equal(b[:,:-4],market[k+1:k+31])
                assert 0<=action<8 and np.isfinite(reward) and bool(done)==(k==1167);sampled+=1
        if fit['model'] in ['DQN','OptionsDQN']:
            assert resume['attributes']['learn_step']==23360
            np.testing.assert_allclose(resume['attributes']['epsilon'],.985**20,rtol=1e-14)
        resume_checks.append(dict(model=fit['model'],seed=fit['seed'],selected_optimizer_updates=expected_updates(fit['best_epoch']),
            final_optimizer_updates=expected_updates(20),replay_transitions=len(memory),sampled_market_windows_checked=sampled,status='PASS'))
        del resume
    manifest=pd.read_csv(out/'LOG_MANIFEST.csv');results=pd.read_csv(out/'PER_SEED.csv');checks=[]
    for r in manifest.itertuples():
        assert sha256(r.path)==r.sha256;log=read_log(r.path)
        v=lambda k:np.stack(log[k]);q0=v('units_before');q1=v('units_after');p=v('execution_prices');p0=v('previous_prices');tr=v('trade_dollars')
        c0=log.cash_before.to_numpy();c1=log.cash_after.to_numpy();pre=c0+(q0*p).sum(1);prev=c0+(q0*p0).sum(1)
        np.testing.assert_array_equal(q0[0],np.zeros(3));assert c0[0]==10000
        np.testing.assert_array_equal(q0[1:],q1[:-1]);np.testing.assert_array_equal(c0[1:],c1[:-1])
        for left,right in [(tr,(q1-q0)*p),(c1,c0-tr.sum(1)-log.cost_dollars),
            (log.cost_dollars,.001*abs(tr).sum(1)),(log.next_value,c1+(q1*p).sum(1)),
            (log.next_value+log.cost_dollars,pre),(log.turnover,abs(tr).sum(1)/pre),
            (log.net_return,log.next_value/prev-1)]:
            np.testing.assert_allclose(left,right,atol=1e-9,rtol=1e-12)
        account=np.c_[c0/prev,q0*p0/prev[:,None]]
        if r.model in e2e.EXPERTS:account=account.astype(np.float32).astype(float)
        np.testing.assert_allclose(v('decision_account'),account,rtol=1e-12,atol=1e-14)
        assert (log.cash_after>=0).all();np.testing.assert_array_equal(q0[-1],q1[-1]);assert log.cost_dollars.iloc[-1]==0
        assert (v('target_weights').sum(1)<=.7+1e-12).all()
        assert np.max(abs(v('target_weights')-v('previous_weights')))<=.05+1e-12
        for day in log.itertuples():e2e.validate_clock(day._asdict(),pd.Timestamp(day.decision_cutoff))
        np.testing.assert_allclose(p,panel.loc[pd.to_datetime(log.date),['Close_SPY','Close_SH','Close_TLT']].to_numpy(),rtol=0,atol=0)
        assert log.seed.eq(r.seed).all() and log.fold.eq(r.fold).all()
        row=results.loc[(results.group==r.group)&(results.fold==r.fold)&(results.seed==r.seed)&(results.model==r.model)].iloc[0]
        metrics=o.ledger_metrics(log)
        for k in METRICS:np.testing.assert_allclose(row[k],metrics[k],rtol=1e-12,atol=1e-9)
        checks.append(dict(group=r.group,fold=r.fold,seed=r.seed,model=r.model,days=len(log),status='PASS'))
    for group,folds in cfg['eval_groups'].items():
        frame=results.loc[results.group==group];per=frame.groupby(['model','seed'])[list(METRICS)].mean()
        for r in pd.read_csv(out/group/'SUMMARY.csv').itertuples():
            x=per.loc[r.model,r.metric];np.testing.assert_allclose([r.mean,r.sample_sd],[x.mean(),x.std(ddof=1)],rtol=1e-12,atol=1e-9)
        for fold in folds:
            for seed in o.SEEDS:
                entries=manifest.loc[(manifest.group==group)&(manifest.fold==fold['fold'])&(manifest.seed==seed)]
                logs={r.model:read_log(r.path) for r in entries.itertuples()}
                base=e2e.Book();opt=e2e.Book()
                for i in range(len(logs['Fixed50_50'])):
                    score=e2e.scores(base,opt)
                    bw=np.asarray(logs['Fixed50_50'].iloc[i].target_weights);ow=np.asarray(logs['OptionsEnsemble'].iloc[i].target_weights)
                    for name in e2e.MODELS:
                        row=logs[name].iloc[i];assert row.score_history_count==i
                        if i:assert pd.Timestamp(row.score_history_end)<=pd.Timestamp(row.decision_cutoff)
                        for k in ['q_base','q_opt','score_gap','beta_before_cap','beta_after_cap']:
                            np.testing.assert_allclose(row[k],score[k],rtol=1e-12,atol=1e-12)
                        if name=='PositiveEvidence15':
                            book=e2e.Book();book.cash=row.cash_before;book.units=np.asarray(row.units_before)
                            beta,_=e2e.positive(book,bw,ow,base,opt,row.previous_prices,score)
                            if i==len(logs[name])-1:beta=logs[name].iloc[i-1].beta
                        else:beta={'Fixed50_50':0.,'OptionsEnsemble':1.,'Constant15':.15,'MetaCap0.15':score['beta_after_cap']}[name]
                        np.testing.assert_allclose(row.beta,beta,rtol=1e-12,atol=1e-13)
                    base.rows.append(logs['Fixed50_50'].iloc[i].to_dict());opt.rows.append(logs['OptionsEnsemble'].iloc[i].to_dict())
    assert json.loads((out/'COST_GATE.json').read_text())==e2e.candidate.select(results.loc[results.group=='development'])
    verify_hashes(lock['protected']);verify_hashes(lock['source']);verify_hashes(lock['inputs'])
    csv(root/'SAVED_LOG_CHECKS.csv',pd.DataFrame(checks))
    csv(root/'VALIDATION_REPLAY_CHECKS.csv',pd.DataFrame(validation_checks))
    csv(root/'RESUME_STATE_CHECKS.csv',pd.DataFrame(resume_checks))
    write(root/'SAVED_VERIFICATION.json',dict(status='PASS',logs=len(checks),seconds=time.perf_counter()-started,
        historical=o.core.preserve(),protected=len(lock['protected']),at=o.now()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();verify(a.root)
