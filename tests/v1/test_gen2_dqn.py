import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from training.v1.gen2_dqn import DQNTrainingAdapter,target_gap,replay_reward,create_run
from training.v1.environment import CausalPortfolioEnv
from training.v1.seeds import seed_everything
from training.v1.registry import RunRegistry
from agents.dqn_agent import DQNAgent
from .helpers import frame

class Gen2SyntheticTests(unittest.TestCase):
    def env(self,end=50):
        f=frame();return CausalPortfolioEnv(f,score_start=f.index[40],score_end=f.index[end])

    def test_formula_nonnegative_sign_and_action_coverage(self):
        e=self.env();self.assertEqual(e.action_space.n,8)
        for w in ([0,0,0],[.35,0,.35],[.2,.25,.25]):
            e.weights=np.array(w,float)
            for q in e.portfolios:
                u=e._smooth_target_weights(q);d,t,p=target_gap(w,q,u)
                self.assertGreaterEqual(p,0);self.assertAlmostEqual(p,max(0,d-t))
                for lam in (0,.0005,.001):
                    self.assertAlmostEqual(replay_reward(1,p,lam),1-100*lam*p)
                    self.assertEqual(replay_reward(1,p,lam,training=False),1)
        e.weights=np.array([.35,0,.35]);u1=e._smooth_target_weights(e.portfolios[1]);u4=e._smooth_target_weights(e.portfolios[4])
        np.testing.assert_array_equal(u1,u4)
        self.assertAlmostEqual(target_gap(e.weights,e.portfolios[1],u1)[2],.54,places=6)
        self.assertAlmostEqual(target_gap(e.weights,e.portfolios[4],u4)[2],.04,places=6)
        with self.assertRaises(ValueError):replay_reward(1,1,.01)
        with self.assertRaises(ValueError):target_gap([0,0,0],[-1,0,0],[0,0,0])

    def test_zero_lambda_optimizer_and_seed_equivalence(self):
        torch.set_num_threads(1)
        def trace(adapter):
            e=self.env();env=DQNTrainingAdapter(e,0) if adapter else e
            seed_everything(42,env);s=env.reset()
            agent=DQNAgent(state_dim=env.observation_space.shape,action_dim=8,batch_size=4,train_every=1)
            actions=[];losses=[]
            while not env.done:
                a=agent.act(s);ns,r,done,_=env.step(a)
                agent.store_transition(s,a,r,ns,done);actions.append(a);losses.append(agent.train_step());s=ns
            return actions,losses,json.dumps(e.rows,sort_keys=True),list(agent.memory),agent.policy_net.state_dict()
        a=trace(False);b=trace(True);c=trace(True)
        for other in (b,c):
            self.assertEqual(a[:3],other[:3])
            for left,right in zip(a[3],other[3]):
                np.testing.assert_array_equal(left[0],right[0]);self.assertEqual(left[1:3],right[1:3]);np.testing.assert_array_equal(left[3],right[3]);self.assertEqual(left[4],right[4])
            for k in a[4]:self.assertTrue(torch.equal(a[4][k],other[4][k]))

    def test_accounting_cost_and_inference_unchanged(self):
        for training in (False,True):
            base=self.env();wrapped=DQNTrainingAdapter(self.env(),.001,training=training)
            base.reset();wrapped.reset()
            for a in [1,4,2,7,0,6,3,1,5,4,0]:
                x,r,d,info=base.step(a);xx,rr,dd,ii=wrapped.step(a)
                np.testing.assert_array_equal(x,xx);self.assertEqual(json.dumps(base.rows,sort_keys=True),json.dumps(wrapped.rows,sort_keys=True))
                self.assertEqual(info['cost_fraction'],ii['cost_fraction'])
                self.assertEqual(ii['cost_fraction'],.001*ii['turnover'])
                self.assertAlmostEqual(rr,r-(.1*wrapped.shaping_rows[-1]['target_gap'] if training else 0))
            self.assertIs(wrapped.inference_environment,wrapped.env)

    def test_terminal_all_actions_no_loophole(self):
        rewards=[]
        for a in range(8):
            wrapped=DQNTrainingAdapter(self.env(end=40),.001);wrapped.reset()
            wrapped.env.weights=np.array([.3,.2,.1]);wrapped.env.cash_weight=.4
            _,r,done,info=wrapped.step(a);rewards.append(r)
            self.assertTrue(done);self.assertEqual(wrapped.shaping_rows[-1]['target_gap'],0)
            self.assertEqual(info['turnover'],0);self.assertEqual(info['cost_dollars'],0)
        self.assertTrue(all(r==rewards[0] for r in rewards))

    def test_no_lookahead_and_lockbox(self):
        e=self.env();other=self.env();other.df.loc[other.current_step+2:,other.asset_cols]*=10
        a=DQNTrainingAdapter(e,.001);b=DQNTrainingAdapter(other,.001);a.reset();b.reset();a.step(4);b.step(4)
        self.assertEqual(a.shaping_rows[0],b.shaping_rows[0])
        future=frame();future.index=pd.bdate_range('2025-01-01',periods=len(future))
        with self.assertRaises(PermissionError):CausalPortfolioEnv(future,score_start=future.index[40],score_end=future.index[50])
        e.dates=pd.date_range('2025-01-01',periods=3)
        with self.assertRaises(PermissionError):DQNTrainingAdapter(e,.001)

    def test_registry_namespace_and_immutability(self):
        fold=dict(fold_id=0,train_start='2015-01-01',train_end='2018-12-31',validation_start='2019-01-01',validation_end='2019-12-31',test_start='2020-01-01',test_end='2020-12-31')
        cfg={k:'a'*64 for k in ('dataset_hash','scaler_hash','preregistration_hash','design_hash')}
        with tempfile.TemporaryDirectory() as temp,patch('training.v1.gen2_dqn.ROOT',Path(temp)/'gen2'),patch('training.v1.registry.subprocess.check_output',side_effect=lambda args,**kw:'b'*40 if args[1]=='rev-parse' else ''):
            kwargs=dict(fold=fold,seed=42,lambda_change=.001,dataset_manifest_hash='a'*64,config=cfg)
            for key in ('../metagate','D:/trading_rl_project/artifacts/upgrade_v1/metagate','/tmp/old'):
                with self.assertRaises(ValueError):create_run(key,**kwargs)
            run=create_run('synthetic',**kwargs);run.write_json('synthetic.json',{'no_research':True});run.complete()
            meta=RunRegistry.verify(run.path);self.assertEqual(meta['config']['lambda_change'],.001)
            self.assertTrue(run.path.is_relative_to(Path(temp)/'gen2'))
            with self.assertRaises(FileExistsError):run.write_json('new.json',{})
            kwargs['fold']=dict(fold,test_end='2025-01-01')
            with self.assertRaises(PermissionError):create_run('future',**kwargs)
