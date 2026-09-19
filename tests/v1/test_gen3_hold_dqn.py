"""Outcome-independent Gen3 synthetic gates T01-T30 plus protocol regressions."""
import io,json,pickle,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from agents.dqn_agent import DQNAgent
from training.v1.gen3_hold_dqn import (HoldPortfolioEnv,HoldDQNAgent,HoldConfig,greedy_decision,
    training_adapter,future_plan,create_run,INHERITED_LAMBDAS,ACTION_COUNT,HOLD_ACTION_INDEX)
from training.v1.environment import CausalPortfolioEnv
from training.v1.gen2_dqn import DQNTrainingAdapter,target_gap
from training.v1.registry import RunRegistry
from training.v1.seeds import seed_everything
from .helpers import frame


class Gen3HoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def env(self,cls=HoldPortfolioEnv,cache=False,end=55,returns=None):
        f=frame();f.index=pd.bdate_range('2010-01-01',periods=len(f))
        if returns is not None:
            for name,r in zip(f.attrs['asset_cols'],returns):
                f[name]=100.;f.loc[f.index[40]:,name]=100*(1+r)
        return cls(f,score_start=f.index[40],score_end=f.index[end],cache_arrays=cache)

    def held(self,e,w=(.3,.2,.1)):
        e.reset();e.weights=np.asarray(w,dtype=float).copy();e.cash_weight=1-e.weights.sum();return e

    def hold_step(self,returns=None,w=(.3,.2,.1)):
        e=self.held(self.env(returns=returns),w);return e,e.step(8)

    def test_T01_exact_holdings(self):
        e=self.held(self.env(),(.333333333333,.166666666666,.199999999999));old=e.weights.copy()
        _,_,_,info=e.step(8)
        np.testing.assert_array_equal(old,e.weights);np.testing.assert_array_equal(old,info['target_weights'])
        row=json.loads(json.dumps(e.action_rows[-1]));self.assertEqual(row['action_index'],8);self.assertTrue(row['hold_selected'])

    def test_T02_zero_turnover(self):self.assertEqual(self.hold_step()[1][3]['turnover'],0.)
    def test_T03_zero_cost(self):
        row=self.hold_step()[1][3];self.assertEqual(row['cost_fraction'],0.);self.assertEqual(row['cost_dollars'],0.)
    def test_T04_zero_P(self):
        e=self.held(self.env());a=training_adapter(e,HoldConfig(0));a.step(8);self.assertEqual(a.shaping_rows[-1]['target_gap'],0.)
    def test_T05_positive_PnL(self):
        e,(_,r,_,row)=self.hold_step((.02,.01,.03));self.assertGreater(row['next_value'],row['previous_value']);self.assertNotEqual(r,0)
    def test_T06_negative_PnL(self):
        e,(_,r,_,row)=self.hold_step((-.02,-.01,-.03));self.assertLess(row['next_value'],row['previous_value']);self.assertLess(r,0)
    def test_T07_cash_distinct(self):
        a=self.held(self.env());b=self.held(self.env());x=a.step(0)[3];y=b.step(8)[3]
        self.assertNotEqual(x['target_weights'],y['target_weights']);self.assertNotEqual(x['executed_weights'],y['executed_weights'])
        self.assertGreater(x['turnover'],y['turnover']);self.assertGreater(x['cost_dollars'],y['cost_dollars'])

    def old_regression(self,actions,cache=False):
        a=self.held(self.env(CausalPortfolioEnv,cache));b=self.held(self.env(cache=cache))
        for action in actions:
            x,r,d,info=a.step(action);xx,rr,dd,ii=b.step(action)
            np.testing.assert_array_equal(x,xx);self.assertEqual((r,d),(rr,dd))
            self.assertEqual(json.dumps(a.rows,sort_keys=True),json.dumps(b.rows,sort_keys=True))
            np.testing.assert_array_equal(a.weights,b.weights)
    def test_T08_old_cash_action(self):self.old_regression([0]*16)
    def test_T09_old_actions_1_to_7(self):
        for a in range(1,8):self.old_regression([a]*16)
    def test_T10_nine_outputs(self):
        a=HoldDQNAgent((30,52));x=torch.zeros(2,30,52)
        self.assertEqual(tuple(a.policy_net(x).shape),(2,9));self.assertEqual(tuple(a.target_net(x).shape),(2,9))
        self.assertEqual(a.policy_net.encoder.hidden_size,64)
        old=DQNAgent((30,52),8).policy_net.state_dict();new=a.policy_net.state_dict()
        changed=[k for k in old if old[k].shape!=new[k].shape]
        self.assertEqual(changed,['advantage_stream.2.weight','advantage_stream.2.bias'])
        self.assertIs(HoldDQNAgent.train_step,DQNAgent.train_step)
    def test_T11_replay_serializes_action8(self):
        a=HoldDQNAgent((30,5));s=np.zeros((30,5));a.store_transition(s,8,.1,s,False)
        memory=pickle.loads(pickle.dumps(a.memory));self.assertEqual(memory[0][1],8)
        tensor=torch.LongTensor([memory[0][1]]).unsqueeze(1);self.assertEqual(tensor.item(),8)
        for bad in (-1,9,8.5,float('nan')):
            with self.assertRaises(ValueError):a.store_transition(s,bad,0,s,False)
    def test_T12_double_dqn_selects8_targets_and_loss(self):
        a=HoldDQNAgent((30,5));s=np.zeros((30,5))
        class Fixed(torch.nn.Module):
            def __init__(self,values):super().__init__();self.q=torch.nn.Parameter(torch.tensor(values,dtype=torch.float32))
            def forward(self,x):return self.q.expand(len(x),-1)
        a.policy_net=Fixed([0]*8+[2]);a.target_net=Fixed([0]*8+[3])
        a.optimizer=torch.optim.AdamW(a.policy_net.parameters(),lr=.0003,weight_decay=.0001)
        for i in range(64):a.store_transition(s,8,.5,s,False)
        captured=[]
        def loss(q,t):captured.append((q.detach().clone(),t.detach().clone()));return torch.nn.functional.smooth_l1_loss(q,t)
        a.loss_fn=loss
        for _ in range(4):value=a.train_step()
        self.assertEqual(len(captured),1);self.assertTrue(torch.equal(captured[0][0],torch.full((64,1),2.)))
        torch.testing.assert_close(captured[0][1],torch.full((64,1),.5+.995*3))
        self.assertGreater(value,0);self.assertNotEqual(float(a.policy_net.q[8].detach()),2.)
    def test_T13_dueling_mean_over9(self):
        a=HoldDQNAgent((30,5));net=a.policy_net;x=torch.randn(3,30,5);parts={}
        h1=net.value_stream.register_forward_hook(lambda m,i,o:parts.update(v=o))
        h2=net.advantage_stream.register_forward_hook(lambda m,i,o:parts.update(a=o))
        out=net(x);h1.remove();h2.remove()
        self.assertEqual(parts['a'].shape[-1],9)
        torch.testing.assert_close(out,parts['v']+parts['a']-parts['a'].mean(1,keepdim=True),rtol=0,atol=3e-8)
    def test_T14_exploration_uniform_cardinality(self):
        a=HoldDQNAgent((30,5));a.epsilon=1
        with patch('training.v1.gen3_hold_dqn.random.random',return_value=0),patch('training.v1.gen3_hold_dqn.random.randrange',return_value=8) as rand:
            self.assertEqual(a.act(np.zeros((30,5))),8);rand.assert_called_once_with(9)
        before=a.epsilon;a.decay_epsilon();self.assertEqual(a.epsilon,max(.03,before*.985))
    def test_T15_agent_greedy_HOLD(self):
        a=HoldDQNAgent((30,5));a.epsilon=0
        with patch.object(a.policy_net,'forward',return_value=torch.zeros(1,9)):
            self.assertEqual(a.act(np.zeros((30,5))),8)
    def test_T16_advantage_formula(self):
        q=torch.tensor([-3.,-2.,-4.,-5.,-6.,-7.,-8.,-9.,-2.5]);r=greedy_decision(q)
        self.assertEqual(r['advantage'],(q[:8].max()-q[8]).item());self.assertEqual(r['best_trade'],1)
    def test_T17_positive_advantage(self):
        r=greedy_decision([2.,2.,0,0,0,0,0,0,1]);self.assertEqual(r['action'],0);self.assertGreater(r['advantage'],0)
    def test_T18_negative_advantage(self):self.assertEqual(greedy_decision([-3.]*8+[-2.])['action'],8)
    def test_T19_exact_tie(self):
        for q in ([0.]*9,[-2.]*9,[1.,0,0,0,0,0,0,0,1.]):self.assertEqual(greedy_decision(q)['action'],8)
    def test_T20_Gen2_regularizer_trade_exact(self):
        for k in range(5):
            a=DQNTrainingAdapter(self.env(CausalPortfolioEnv),INHERITED_LAMBDAS[k]);b=training_adapter(self.env(),HoldConfig(k))
            a.reset();b.reset()
            for act in list(range(8))*2:
                x,r,d,_=a.step(act);xx,rr,dd,_=b.step(act)
                self.assertEqual(r,rr);np.testing.assert_array_equal(x,xx);self.assertEqual(a.shaping_rows,b.shaping_rows)
    def test_T21_seed_repeat_optimizer_trace(self):
        def trace():
            seed_everything(42);a=HoldDQNAgent((30,5));s=np.zeros((30,5));actions=[a.act(s) for _ in range(64)]
            for action in actions:a.store_transition(s,action,.01,s,False)
            losses=[a.train_step() for _ in range(4)]
            return actions,losses,{k:v.clone() for k,v in a.policy_net.state_dict().items()}
        a,b=trace(),trace();self.assertEqual(a[:2],b[:2])
        for k in a[2]:self.assertTrue(torch.equal(a[2][k],b[2][k]))
    def test_T22_manual_canonical_timing(self):
        for returns in ((.02,.01,.03),(-.02,-.01,-.03),(.03,-.04,.01)):
            for w in ((.3,.2,.1),(0,0,0)):
                e=self.held(self.env(returns=returns),w);value=e.net_worth
                _,reward,_,r=e.step(8);gross=float(np.asarray(w)@np.asarray(returns))
                self.assertAlmostEqual(r['gross_return'],gross,places=14);self.assertAlmostEqual(r['next_value'],value*(1+gross),places=9)
                dd=1-r['next_value']/max(value,r['next_value'])
                expected=np.clip(100*(np.log1p(r['net_return'])-.10*abs(min(r['net_return'],0))-.003*dd),-5,5)
                self.assertEqual(reward,expected);np.testing.assert_array_equal(e.weights,w)
    def test_T23_current_state_not_cached_or_previous_episode(self):
        e=self.held(self.env());e.step(1);w=e.weights.copy();e.step(8);np.testing.assert_array_equal(e.weights,w)
        e.weights=np.array([.05,.1,.15]);e.cash_weight=.7
        np.testing.assert_array_equal(e._target_weights(8),e.weights)
        e.reset();np.testing.assert_array_equal(e._target_weights(8),np.zeros(3))
    def test_T24_future_prices_do_not_change_decision(self):
        seed_everything(42);a=self.held(self.env());b=self.held(self.env());cut=a.current_step
        b.df.loc[b.df.index[cut+1]:,b.asset_cols]*=1.2
        np.testing.assert_array_equal(a._get_obs(),b._get_obs())
        net=HoldDQNAgent(a.observation_space.shape).policy_net
        with torch.no_grad():
            q1=net(torch.tensor(a._get_obs()).unsqueeze(0))[0];q2=net(torch.tensor(b._get_obs()).unsqueeze(0))[0]
        self.assertEqual(greedy_decision(q1),greedy_decision(q2))
        ra=a.step(8)[3];rb=b.step(8)[3]
        self.assertEqual(ra['target_weights'],rb['target_weights']);self.assertEqual(ra['executed_weights'],rb['executed_weights'])
        self.assertNotEqual(ra['next_value'],rb['next_value'])
    def test_T25_registry_isolation(self):
        fold=dict(fold_id=0,train_start='2010-01-01',train_end='2011-12-31',validation_start='2012-01-01',validation_end='2012-12-31',test_start='2013-01-01',test_end='2013-12-31')
        config={k:'a'*64 for k in ('dataset_hash','scaler_hash','preregistration_hash','design_hash','inherited_selection_hash')}
        with tempfile.TemporaryDirectory() as tmp,patch('training.v1.gen3_hold_dqn.ROOT',Path(tmp)/'gen3'),patch('training.v1.registry.subprocess.check_output',side_effect=lambda args,**kw:'b'*40 if args[1]=='rev-parse' else ''):
            kw=dict(fold=fold,seed=42,mode='V3_PRIMARY',dataset_manifest_hash='a'*64,config=config)
            for key in ('../gen2','../metagate','D:/old','/tmp/old'):
                with self.assertRaises(ValueError):create_run(key,**kw)
            r=create_run('fixture',**kw);r.complete();m=RunRegistry.verify(r.path)
            self.assertEqual(m['config']['action_count'],9);self.assertEqual(m['config']['hold_action_index'],8)
            self.assertTrue(r.path.is_relative_to(Path(tmp)/'gen3'))
            with self.assertRaises(FileExistsError):create_run('fixture',**kw)
            with self.assertRaises(FileExistsError):r.write_json('overwrite',{})
            kw['config']=dict(config,lambda_change=.2)
            with self.assertRaises(ValueError):create_run('wrong',**kw)
    def test_T26_lockbox_guards(self):
        f=frame();f.index=pd.bdate_range('2025-01-01',periods=len(f))
        for allow in (False,True):
            with self.assertRaises(PermissionError):HoldPortfolioEnv(f,score_start=f.index[40],score_end=f.index[50],allow_lockbox=allow)
    def test_T27_frozen_mapping(self):
        self.assertEqual(dict(INHERITED_LAMBDAS),{0:.001,1:.0005,2:.001,3:.001,4:.0005})
        for k,v in INHERITED_LAMBDAS.items():self.assertEqual(HoldConfig(k).lambda_change,v)
        with self.assertRaises(TypeError):HoldConfig(0,lambda_change=.2)
        with self.assertRaises(TypeError):future_plan(performance={})
        with self.assertRaises(TypeError):INHERITED_LAMBDAS[0]=0
    def test_T28_hold_only(self):
        for k in range(5):
            c=HoldConfig(k,'V3_HOLD_ONLY');self.assertEqual(c.lambda_change,0);self.assertFalse(c.identity()['candidate_eligible'])
    def test_T29_no_HOLD_reward_modification(self):
        for mode in ('V3_PRIMARY','V3_HOLD_ONLY'):
            a=self.held(self.env());b=self.held(self.env());wrapped=training_adapter(b,HoldConfig(0,mode))
            _,r,_,_=a.step(8);_,rr,_,_=wrapped.step(8);self.assertEqual(r,rr)
            self.assertIs(wrapped.inference_environment,b);self.assertEqual(a.rows,b.rows)
    def test_T30_all_original_actions_regression_cache(self):
        for cache in (False,True):self.old_regression(list(range(8))*2,cache)

    def test_hold_property_518_portfolios(self):
        rng=np.random.default_rng(593);weights=[np.zeros(3),np.array([.7,0,0]),np.array([0,.7,0]),np.array([0,0,.7]),np.array([.35,0,.35]),np.array([1e-14,.2,.499999999999])]
        for _ in range(256):
            w=rng.dirichlet(np.ones(3))*rng.uniform(0,.7);weights.extend([w,w.astype(np.float32).astype(float)])
        for cache in (False,True):
            e=self.env(cache=cache)
            for w in weights:
                self.held(e,w);old=e.weights.copy();_,_,_,r=e.step(8)
                np.testing.assert_array_equal(e.weights,old);np.testing.assert_array_equal(r['target_weights'],old)
                self.assertEqual(r['turnover'],0);self.assertEqual(r['cost_dollars'],0)
                self.assertEqual(target_gap(old,r['target_weights'],r['executed_weights'])[2],0)
    def test_terminal_identical_all_nine_actions(self):
        results=[]
        for action in range(9):
            e=self.held(self.env(end=40));a=training_adapter(e,HoldConfig(0));_,r,done,info=a.step(action)
            self.assertTrue(done);self.assertTrue(info['terminal_order_cancelled']);self.assertEqual(a.shaping_rows[-1]['target_gap'],0)
            results.append((r,info['next_value'],info['turnover'],info['cost_dollars']))
        self.assertTrue(all(x==results[0] for x in results))
    def test_G0_uses_hold_stream_without_forcing_ensemble_hold(self):
        from training.v1.accounting import ledger_frame
        from training.v1.metagate import evaluate_gate
        ac=self.env(CausalPortfolioEnv);dqn=self.env()
        ac.reset();dqn.reset()
        while not ac.done:ac.step(1)
        while not dqn.done:dqn.step(8)
        streams=[]
        for e in (ac,dqn):
            log=ledger_frame(e.rows)
            for name in ('previous_weights','target_weights','executed_weights'):
                log[name]=log[name].map(lambda v:json.loads(v) if isinstance(v,str) else v)
            log['dataset_hash']='a'*64;log['expert_stage']='SYNTHETIC';log['transaction_cost']=.001
            log['expert_train_end']='2009-12-31';streams.append(log)
        context=pd.DataFrame(index=pd.DatetimeIndex(streams[0].decision_cutoff))
        result=evaluate_gate(self.env(CausalPortfolioEnv),*streams,context,variant='G0')
        self.assertTrue((result.bounded_alpha==.5).all());self.assertTrue((result.turnover>0).any())
        self.assertTrue((streams[1].turnover==0).all())

    def test_trade_after_hold_clears_action_resolution_flag(self):
        a=self.held(self.env(),(.25,.125,.125));b=self.held(self.env(CausalPortfolioEnv),(.25,.125,.125))
        for action in (8,1,8,0,8,7):
            target=b.weights.copy() if action==8 else action
            x,r,d,_=a.step(action);xx,rr,dd,_=b.step(target)
            np.testing.assert_array_equal(x,xx);self.assertEqual(r,rr)
            self.assertEqual(a.rows,b.rows)

    def test_checkpoint_incompatibility(self):
        old=DQNAgent((30,5),8);new=HoldDQNAgent((30,5))
        with self.assertRaises(RuntimeError):new.policy_net.load_state_dict(old.policy_net.state_dict())
        with self.assertRaises(RuntimeError):new.target_net.load_state_dict(old.target_net.state_dict())
        data=io.BytesIO();torch.save(new.policy_net.state_dict(),data);data.seek(0)
        clone=HoldDQNAgent((30,5));clone.policy_net.load_state_dict(torch.load(data,weights_only=True))
        for k,v in new.policy_net.state_dict().items():self.assertTrue(torch.equal(v,clone.policy_net.state_dict()[k]))
    def test_dry_run_never_steps_optimizer_or_loads_data(self):
        from scripts.run_gen3_hold_dqn import dry_run
        with patch.object(torch.optim.AdamW,'step',side_effect=AssertionError('No optimizer in dry run')),patch('pandas.read_parquet',side_effect=AssertionError('No research input')):
            r=dry_run()
        self.assertEqual(r['total_future_fits'],100);self.assertEqual(r['output_shape'],[1,9]);self.assertEqual(r['observation_shape'],[30,52])
        self.assertEqual(sum(x['mode']=='V3_PRIMARY' for x in r['plan']),50);self.assertEqual(sum(x['mode']=='V3_HOLD_ONLY' for x in r['plan']),50)
        self.assertEqual(len({(x['fold_id'],x['mode'],x['seed']) for x in r['plan']}),100)
    def test_account_observation_distinguishes_holdings(self):
        a=self.held(self.env(),(.1,.2,.3));b=self.held(self.env(),(.3,.1,.1))
        np.testing.assert_array_equal(a._get_obs()[:,:-4],b._get_obs()[:,:-4]);self.assertFalse(np.array_equal(a._get_obs()[:,-4:],b._get_obs()[:,-4:]))
        for e in (a,b):np.testing.assert_array_equal(e._get_obs()[0,-4:],np.r_[e.cash_weight,e.weights].astype(np.float32))


if __name__=='__main__':unittest.main()
