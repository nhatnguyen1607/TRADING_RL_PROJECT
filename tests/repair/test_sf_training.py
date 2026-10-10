import unittest
from unittest.mock import patch
import copy
import numpy as np
import torch
from training.repair import options_assumed as o
from training.repair.sf_training_env import environment
from training.repair.options_sf_e2e import rollout
from tests.repair.test_options_sf_e2e import fixture, agents


class TrainingLedgerTests(unittest.TestCase):
    def test_train_validation_and_rollout_same_private_book(self):
        f,t,fold=fixture()
        with patch('training.repair.options_evidence.agent_for',side_effect=AssertionError('Old checkpoint')):
            logs=rollout(f,t,fold,44,agents)
        for model in o.ALGORITHMS:
            env=environment(f,fold['start'],fold['end'],44,'test',model)
            log=o.core.evaluate(env,agents(model,env,44),o.ALGORITHMS[model])
            for c in ['next_value','cost_dollars','turnover','action_index']:
                np.testing.assert_array_equal(log[c],logs[model][c])
            for row in env.rows:
                self.assertAlmostEqual(row['cash_after']+np.dot(row['units_after'],row['execution_prices']),row['next_value'],9)
                self.assertAlmostEqual(row['cost_dollars'],.001*np.abs(row['trade_dollars']).sum(),10)
                dd=1-row['next_value']/max(10000,max(x['next_value'] for x in env.rows if x['date']<=row['date']))
                expected=np.clip(100*(np.log1p(row['net_return'])-.10*abs(min(row['net_return'],0))-.005*row['turnover']-.003*dd),-5,5)
                self.assertAlmostEqual(row['reward'],expected,12)

    def test_small_drifted_example_and_terminal(self):
        f,t,fold=fixture();env=environment(f,fold['start'],fold['end'],11,'numeric');env.reset()
        env.cash=30.;env.units=np.array([7.,0,0]);env.net_worth=100.;env.max_net_worth=107.
        env.weights=np.array([.7,0,0]);env.cash_weight=.3
        env._price_array[env.current_step]=[10,10,10];env._price_array[env.current_step+1]=[11,10,10]
        _,_,_,r=env.step(1)
        value=(107-.001*77)/(1-.001*.7)
        self.assertAlmostEqual(r['next_value'],value,8)
        self.assertAlmostEqual(r['cost_dollars'],.001*(77-.7*value),8)
        self.assertGreater(r['turnover'],0) # old target-difference accounting would charge zero
        self.assertAlmostEqual(r['pretrade_holdings'][0],77)
        env.current_step=env.end_index-1
        units=env.units.copy();cash=env.cash
        _,_,done,r=env.step(0)
        self.assertTrue(done);self.assertEqual(r['cost_dollars'],0)
        np.testing.assert_array_equal(env.units,units);self.assertEqual(env.cash,cash)

    def test_optimizer_replay_rng_resume(self):
        torch.set_num_threads(1);f,t,fold=fixture()
        for model in o.ALGORITHMS:
            o.seed_everything(11);env=environment(f,fold['start'],fold['end'],11,'resume',model)
            agent=o.core.make_agent(env,o.ALGORITHMS[model]);o.core.train_epoch(env,agent,o.ALGORITHMS[model])
            saved=o.core.snapshot(agent);attrs=copy.deepcopy({k:getattr(agent,k) for k in ['memory','epsilon','learn_step'] if hasattr(agent,k)});rng=o.rng_state()
            expected=o.core.train_epoch(env,agent,o.ALGORITHMS[model]);final=o.core.snapshot(agent)
            fresh=o.core.make_agent(env,o.ALGORITHMS[model]);o.core.restore(fresh,saved)
            for k,v in attrs.items():setattr(fresh,k,v)
            o.restore_rng(rng);actual=o.core.train_epoch(env,fresh,o.ALGORITHMS[model])
            self.assertEqual(expected,actual)
            for name,module in vars(fresh).items():
                if isinstance(module,torch.nn.Module):
                    for k,v in module.state_dict().items():torch.testing.assert_close(v,final[name][k],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
