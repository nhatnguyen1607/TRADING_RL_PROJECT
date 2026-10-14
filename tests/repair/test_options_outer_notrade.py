import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from training.repair import options_outer_notrade as n
from tests.repair.test_options_sf_e2e import fixture,agents

class NoTradeTests(unittest.TestCase):
    def test_numeric_hold_preserves_units_not_target_rebalance(self):
        b=n.e.Book();b.cash=60.;b.units=np.array([4.,0,0]);p0=np.array([10.,10,10]);p1=np.array([11.,10,10])
        proposal=dict(proposal_beta=.15,raw_proposal=[.4,0,0],target_weights=[.4,0,0],decision_weights=[.4,0,0],
                      hold_requested=True,warmup=False,predicted_gross_benefit=0.,predicted_fee=0.)
        row=n.fill(b,proposal,p0,p1,.1)
        self.assertEqual(row['next_value'],104.);self.assertEqual(row['cash_after'],60.)
        self.assertEqual(row['cost_dollars'],0.);self.assertEqual(row['beta'],.1)
        np.testing.assert_array_equal(row['units_after'],[4,0,0]);self.assertAlmostEqual(row['executed_weights'][0],44/104)
        _,_,rebalance=n.e.transition(60.,[4,0,0],p0,p1,[.4,0,0])
        # Selling solves v+.001*(44-.4*v)=104, not fee on old target difference zero.
        expected=(104-.044)/.9996
        self.assertAlmostEqual(rebalance['next_value'],expected);self.assertAlmostEqual(rebalance['cost_dollars'],104-expected)
        self.assertGreater(rebalance['cost_dollars'],0.)

    def test_break_even_deadband_and_warmup(self):
        b=n.e.Book();p=np.ones(3)*10;target=np.array([.05,0,0]);s={'beta_after_cap':.15}
        def hist(ret):return [dict(previous_prices=p.tolist(),execution_prices=(p*(1+ret)).tolist())]*5
        cold=n.plan(b,target,target,[],p,s);self.assertFalse(cold['hold_requested']);self.assertTrue(cold['warmup'])
        flat=n.plan(b,target,target,hist(0),p,s);self.assertTrue(flat['hold_requested'])
        negative=n.plan(b,target,target,hist(-.01),p,s);self.assertTrue(negative['hold_requested'])
        small=n.plan(b,target,target,hist(.0001),p,s);self.assertTrue(small['hold_requested'])
        large=n.plan(b,target,target,hist(.01),p,s);self.assertFalse(large['hold_requested'])
        self.assertAlmostEqual(large['predicted_gross_benefit'],.0005)
        self.assertAlmostEqual(large['predicted_fee'],.00005/1.00005)

    def test_fill_risk_override_and_terminal_exception(self):
        b=n.e.Book();b.cash=60.;b.units=np.array([4.,0,0]);p0=np.ones(3)*10;p1=np.array([20.,10,10])
        proposal=dict(proposal_beta=.15,target_weights=[.4,0,0],decision_weights=[.4,0,0],hold_requested=True,warmup=False)
        x=n.fill(b,proposal,p0,p1,0.)
        self.assertTrue(x['risk_override'])  # drift .571<.70 but movement .171>.05
        for p1 in [np.array([20.,10,10]),np.array([100.,10,10])]:
            b=n.e.Book();b.cash=30.;b.units=np.array([7.,0,0]);p0=np.ones(3)*10
            proposal=dict(proposal_beta=.15,target_weights=[.7,0,0],decision_weights=[.7,0,0],hold_requested=True,warmup=False)
            x=n.fill(b,proposal,p0,p1,0.)
            self.assertTrue(x['risk_override']);self.assertFalse(x['order_cancelled']);self.assertGreater(x['cost_dollars'],0)
            self.assertLessEqual(sum(x['executed_weights']),.7+1e-12);self.assertEqual(x['beta'],.15)
        b=n.e.Book();b.cash=30.;b.units=np.array([7.,0,0]);x=n.fill(b,proposal,p0,p1,.12,True)
        self.assertTrue(x['order_cancelled']);self.assertEqual(x['cost_dollars'],0.);self.assertEqual(x['beta'],.12)

    def test_hysteresis_memory_and_window(self):
        b=n.e.Book();p=np.ones(3)*10;h=[dict(previous_prices=p.tolist(),execution_prices=p.tolist())]*25
        x=n.plan(b,[.05,0,0],[0,0,.05],h,p,{'beta_after_cap':.15})
        h[0]=dict(previous_prices=p.tolist(),execution_prices=(p*100).tolist())
        self.assertEqual(n.plan(b,[.05,0,0],[0,0,.05],h,p,{'beta_after_cap':.15}),x)
        row=n.fill(b,x,p,p,.07);self.assertEqual(row['beta'],.07);self.assertEqual(row['cash_after'],10000.)
        with self.assertRaises(AssertionError):n.plan(b,[0,0,0],[0,0,0],h,p,{'beta_after_cap':.3})

    def test_full_causality_seed_and_availability(self):
        f,t,fold=fixture();streams=n.e.rollout(f,t,fold,44,agents)
        with patch('training.repair.options_sf_e2e_verify.load',side_effect=AssertionError('Old log input')):
            x=n.gate(streams['Fixed50_50'],streams['OptionsEnsemble']);y=n.gate(streams['Fixed50_50'],streams['OptionsEnsemble'])
        pd.testing.assert_frame_equal(x,y,check_exact=True);n.verify_log(x)
        b=streams['Fixed50_50'].copy(deep=True);o=streams['OptionsEnsemble'].copy(deep=True)
        for stream in [b,o]:
            stream.loc[40:,'net_return']=.9
            for i in range(40,len(stream)):
                stream.at[i,'target_weights']=[0,0,0];stream.at[i,'execution_prices']=(np.array(stream.at[i,'execution_prices'])*1.01).tolist()
                if i>40:stream.at[i,'previous_prices']=(np.array(stream.at[i,'previous_prices'])*1.01).tolist()
        z=n.gate(b,o);pd.testing.assert_frame_equal(x.iloc[:40],z.iloc[:40],check_exact=True)
        # Same day's completed outcome must not enter score or forecast.
        b=streams['Fixed50_50'].copy(deep=True);b.loc[20,'net_return']=10.
        z=n.gate(b,streams['OptionsEnsemble'])
        self.assertEqual(x.score_gap.iloc[20],z.score_gap.iloc[20]);self.assertNotEqual(x.score_gap.iloc[21],z.score_gap.iloc[21])
        b.at[20,'available_at_assumed']=str(pd.Timestamp(b.at[20,'decision_time'])+pd.Timedelta(seconds=1))
        with self.assertRaises(ValueError):n.gate(b,streams['OptionsEnsemble'])

    def test_cost_gate_adapter_identical_and_both_guards(self):
        rows=[]
        for fold in [0,1]:
            for m in [n.NAME,*n.BASES]:
                r=dict(model=m,fold=fold,seed=11,**{k:0. for k in n.METRICS})
                r.update(final_wealth=10100 if m==n.NAME else 10000,sharpe=1.,max_drawdown=-.1,transaction_cost=5 if m==n.NAME else 6.)
                rows.append(r)
        f=pd.DataFrame(rows);self.assertEqual(n.select(f)['status'],'DEVELOPMENT_CANDIDATE_ONLY')
        f.loc[f.model=='MetaCap0.15','transaction_cost']=4
        self.assertEqual(n.select(f)['status'],'NO_CANDIDATE')
        old=f.copy();old.loc[old.model==n.NAME,'model']=n.e.candidate.CONFIG['name']
        self.assertEqual(n.select(f),n.e.candidate.select(old))

if __name__=='__main__':unittest.main()
