import unittest
from dataclasses import replace
import numpy as np
import pandas as pd
import torch
from training.v1.metagate import (MetaGate,GateConfig,sequential_rollout,portfolio_loss,
    context_rows,assert_oof,bounded_options_overlay,EXPERT_FEATURES,MARKET_FEATURES,RELATION_FEATURES)
from training.v1.environment import CausalPortfolioEnv
from training.v1.accounting import ledger_frame
from .helpers import frame


class MetaGateTests(unittest.TestCase):
    def test_validation_tie_and_incomplete_seed_guard(self):
        from training.v1.metagate_pipeline import select_candidate,SEEDS
        g0=[dict(sharpe=.4,sortino=.5,turnover=.1,max_drawdown=-.05)]*10
        def rows(architecture,sharpe,turnover=.1):
            return [dict(architecture=architecture,seed=s,sharpe=sharpe,sortino=.6,
                turnover=turnover,max_drawdown=-.05) for s in SEEDS]
        result=select_candidate({'linear':rows('M0',.5),'mlp':rows('M1',.519)},g0)
        self.assertEqual(result['selected']['candidate'],'linear')
        result=select_candidate({'linear':rows('M0',.5),'mlp':rows('M1',.8,.2)},g0)
        self.assertEqual(result['selected']['candidate'],'linear')
        with self.assertRaises(ValueError):select_candidate({'linear':rows('M0',.5)[:-1]},g0)

    def test_fixed_prefix_has_no_validation_access(self):
        from training.v1.experts import fit_expert,ExpertConfig
        from types import SimpleNamespace
        torch.set_num_threads(1)
        f=frame();env=CausalPortfolioEnv(f,score_start=f.index[40],score_end=f.index[44],cache_arrays=True)
        fold=SimpleNamespace(train_start=f.index[0],train_end=f.index[44],fold_id=0)
        agent,history=fit_expert(env,None,fold,'DQN',ExpertConfig(),fixed_prefix=True)
        self.assertIsNone(history[0]['validation'])
        self.assertEqual(agent.v1_provenance['expert_fit_end'],agent.v1_provenance['selection_end'])

    def test_bounds_state_and_gradient(self):
        for architecture in ('M0','M1'):
            gate=MetaGate(GateConfig(variant='G3',architecture=architecture,max_alpha_delta=.02))
            x=torch.ones((60,8),dtype=torch.float64);ready=torch.ones(60,dtype=torch.bool)
            ac=torch.tensor([[.7,0.,0.]]*60,dtype=torch.float64)
            dqn=torch.tensor([[0.,.7,0.]]*60,dtype=torch.float64)
            returns=torch.tensor([[.01,-.01,0.]]*60,dtype=torch.float64)
            out=sequential_rollout(gate,x,ready,ac,dqn,returns)
            loss,_=portfolio_loss(out,gate.config);loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in gate.parameters()))
            self.assertTrue(((out[:,3]>=.25)&(out[:,3]<=.75)).all())
            self.assertLessEqual(float(out[:,2].detach().max()),.020000001)
            with torch.no_grad():
                for p in gate.parameters():p.add_(5.)
            saturated=sequential_rollout(gate,x,ready,ac,dqn,returns)
            self.assertLessEqual(float(saturated[:,2].detach().max()),.020000001)
            self.assertLessEqual(float(saturated[:,3].detach().max()),.75)

    def test_differentiable_ledger_and_cached_environment_parity(self):
        f=frame();start=f.index[40];end=f.index[80]
        env=CausalPortfolioEnv(f,score_start=start,score_end=end)
        cached=CausalPortfolioEnv(f,score_start=start,score_end=end,cache_arrays=True)
        n=41;gate=MetaGate(GateConfig())
        with torch.no_grad():gate.net.weight.fill_(.1)
        x=torch.linspace(-1,1,n,dtype=torch.float64)[:,None].repeat(1,8)
        a=torch.tensor([[.7,0.,0.]]*n,dtype=torch.float64)
        d=torch.tensor([[0.,0.,.7]]*n,dtype=torch.float64)
        prices=f[f.attrs['asset_cols']].iloc[39:81].to_numpy()
        returns=torch.tensor(prices[1:]/prices[:-1]-1,dtype=torch.float64)
        out=sequential_rollout(gate,x,torch.ones(n,dtype=torch.bool),a,d,returns)
        for i in range(n):
            alpha=float(out[i,3].detach());target=alpha*a[i].numpy()+(1-alpha)*d[i].numpy()
            env.step(target);cached.step(target)
        log=ledger_frame(env.rows)
        np.testing.assert_allclose(log.net_return,out[:,0].detach().numpy(),rtol=0,atol=1e-12)
        np.testing.assert_allclose(log.turnover,out[:,1].detach().numpy(),rtol=0,atol=1e-12)
        pd.testing.assert_frame_equal(log,ledger_frame(cached.rows))
        # A future input cannot change any earlier alpha or portfolio return.
        changed=x.clone();changed[25:]+=100
        later=sequential_rollout(gate,changed,torch.ones(n,dtype=torch.bool),a,d,returns)
        torch.testing.assert_close(out[:25],later[:25])

    def test_oof_and_options_provenance(self):
        log=pd.DataFrame(dict(expert_train_start=['2018-01-02'],expert_train_end=['2018-12-31'],
            prediction_date=['2019-01-02'],decision_cutoff=['2019-01-02'],date=['2019-01-03'],
            inner_block=[0],checkpoint_hash=['a'*64],scaler_hash=['b'*64],dataset_hash=['c'*64],seed=[42]))
        assert_oof(log,'2019-12-31')
        log['expert_train_end']='2019-01-02'
        with self.assertRaises(ValueError):assert_oof(log,'2019-12-31')
        with self.assertRaises(PermissionError):bounded_options_overlay([.7,0,0],[0,0,.7],.15)
        np.testing.assert_allclose(bounded_options_overlay([.7,0,0],[0,0,.7],.15,fixture=True),[.595,0,.105])
        with self.assertRaises(ValueError):bounded_options_overlay([.7,0,0],[0,0,.7],.16,fixture=True)

    def test_feature_groups_and_current_return_exclusion(self):
        f=frame();env=CausalPortfolioEnv(f,score_start=f.index[40],score_end=f.index[80])
        while not env.done:env.step([.3,.1,.2])
        log=ledger_frame(env.rows)
        for key,value in dict(dataset_hash='a'*64,expert_stage='fixture',transaction_cost=.001).items():log[key]=value
        market=pd.DataFrame(1.,index=pd.DatetimeIndex(log.decision_cutoff),columns=MARKET_FEATURES+RELATION_FEATURES)
        original=context_rows(log,log,market)
        changed=log.copy();i=25
        # Validly change a later ledger segment by rescaling gross returns/equity.
        from training.v1.accounting import transition
        wealth=float(log.previous_value.iloc[i])
        for j in range(i,len(changed)):
            row=transition(wealth,np.array([.3,.1,.2]),np.array([.3,.1,.2]),np.array([.1,0,0]),.001)
            for k,v in row.items():changed.loc[j,k]=v
            wealth=row['next_value']
        after=context_rows(changed,changed,market)
        pd.testing.assert_frame_equal(original.iloc[:i+1],after.iloc[:i+1])
        self.assertEqual(MetaGate(GateConfig()).features,EXPERT_FEATURES)
        self.assertEqual(len(MetaGate(GateConfig(variant='G5')).features),22)


if __name__=='__main__':unittest.main()
