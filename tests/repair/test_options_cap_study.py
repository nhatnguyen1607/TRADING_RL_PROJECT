import unittest
import numpy as np
import pandas as pd
from scripts.run_meta_ensemble import _adaptive_options_weight as beta
from training.repair.options_cap_study import select,coordinate,constraints
from training.repair import options_assumed as o
from tests.repair.test_options_assumed import frame

class CapStudyTests(unittest.TestCase):
    def records(self):
        return pd.DataFrame([dict(cap=c,sharpe=s,final_wealth=11000,max_drawdown=-.1,transaction_cost=100)
            for c,s in [(0.,.5),(.15,.6),(.3,.7),(.5,.7)]])

    def test_tie_lower_cap(self):self.assertEqual(select(self.records()),.3)

    def test_no_eligible_fallback(self):
        r=self.records();r.loc[r.cap>.15,'sharpe']=.59
        self.assertEqual(select(r),.15)

    def test_risk_cost_and_fixed_constraints(self):
        for key,value in [('max_drawdown',-.11),('transaction_cost',101),('final_wealth',10999),('sharpe',.49)]:
            r=self.records();r.loc[r.cap>.15,key]=value
            self.assertEqual(select(r),.15,key)

    def test_higher_sharpe_wins_if_feasible(self):
        r=self.records();r.loc[r.cap==.5,'sharpe']=.71
        self.assertEqual(select(r),.5)

    def test_beta_warmup_caps_prefix_and_current_exclusion(self):
        rng=np.random.default_rng(19)
        r=pd.DataFrame(rng.normal(0,.01,(60,2)),columns=['Baseline','Options'])
        t=r.abs()
        for cap in [.15,.30,.50]:
            for i in range(5):self.assertEqual(beta(r,t,i,20,1.,0.,cap),cap)
            before=beta(r,t,30,20,1.,0.,cap)
            changed=r.copy();changed.iloc[30:]=100
            changed_t=t.copy();changed_t.iloc[30:]=100
            self.assertEqual(before,beta(changed,changed_t,30,20,1.,0.,cap))
            self.assertEqual(before,beta(r.iloc[:30],t.iloc[:30],30,20,1.,0.,cap))
            self.assertTrue(0<=before<=cap)

    def test_coordination_incumbent_equivalence_and_seed_rejection(self):
        f=frame(70);f.attrs['core_features']=['signal']
        def env():return o.environment(f,f.index[30],f.index[-1],11,'test')
        def stream(action):
            e=env();e.reset()
            while not e.done:e.step(action)
            return o.ledger_frame(e.rows)
        a,b=stream(0),stream(3)
        old=o.overlay(env(),a,b);new=coordinate(env(),a,b,.15)
        np.testing.assert_array_equal(old.next_value,new.next_value)
        for cap in [.15,.3,.5]:constraints(coordinate(env(),a,b,cap))
        with self.assertRaises(ValueError):coordinate(env(),a,b.assign(seed=22),.3)
        with self.assertRaises(ValueError):coordinate(env(),a.iloc[:-1],b.iloc[:-1],.3)

if __name__=='__main__':unittest.main()
