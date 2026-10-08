import unittest
import numpy as np
from training.repair.self_financing import transition
from training.v1.accounting import transition as legacy

class SelfFinancingTests(unittest.TestCase):
    def test_initial_purchase_targets_post_fee_equity(self):
        cash,q,r=transition(100,[0],[10],[10],[.7])
        v=100/1.0007
        self.assertAlmostEqual(r['next_value'],v,11);self.assertAlmostEqual(q[0]*10,.7*v,11)
        self.assertAlmostEqual(cash,.3*v,11);self.assertAlmostEqual(r['cost_dollars'],.001*.7*v,11)
        self.assertAlmostEqual(r['turnover'],.7*v/100,12)

    def test_unchanged_target_still_sells_drifted_holdings(self):
        cash,q,r=transition(30,[7],[10],[11],[.7])
        v=(107-.001*77)/(1-.001*.7)
        self.assertEqual(r['pretrade_holdings'],[77.]);self.assertAlmostEqual(r['pretrade_weights'][0],77/107)
        self.assertAlmostEqual(r['previous_weights'][0],.7);self.assertAlmostEqual(r['next_value'],v,11)
        sale=77-.7*v;self.assertAlmostEqual(r['trade_dollars'][0],-sale,11)
        self.assertAlmostEqual(r['turnover'],sale/107,12);self.assertAlmostEqual(r['cost_dollars'],.001*sale,11)
        self.assertAlmostEqual(cash,30+sale*(1-.001),11)
        self.assertEqual(legacy(100,[.7],[.7],[.1],.001)['cost_dollars'],0.)
        self.assertLess(v,107)

    def test_buy_sell_legs_and_cash_conservation(self):
        cash,q,r=transition(30,[4,3],[10,10],[12,8],[.2,.5])
        v=(102-.001*24)/(1+.001*.3)
        self.assertAlmostEqual(r['next_value'],v,11)
        np.testing.assert_allclose(r['trade_dollars'],[.2*v-48,.5*v-24],atol=1e-11)
        self.assertAlmostEqual(cash+sum(r['trade_dollars'])+r['cost_dollars'],30,11)
        self.assertAlmostEqual(sum(r['posttrade_holdings'])+cash+r['cost_dollars'],102,11)

    def test_terminal_is_no_trade_not_costless_rebalance(self):
        cash,q,r=transition(30,[7],[10],[11],[.7],cancel=True)
        self.assertEqual(cash,30);np.testing.assert_array_equal(q,[7]);self.assertEqual(r['next_value'],107)
        self.assertEqual(r['turnover'],0);self.assertEqual(r['cost_dollars'],0)
        self.assertAlmostEqual(r['executed_weights'][0],77/107)

    def test_no_fee_and_zero_target_liquidation(self):
        cash,q,r=transition(30,[7],[10],[11],[0],fee=.001)
        self.assertEqual(q[0],0);self.assertAlmostEqual(cash,106.923);self.assertAlmostEqual(r['cost_dollars'],.077)
        cash,q,r=transition(30,[7],[10],[11],[.7],fee=0)
        self.assertAlmostEqual(r['next_value'],107);self.assertAlmostEqual(cash,32.1)

    def test_price_unit_scaling_and_future_prefix(self):
        _,_,a=transition(30,[7],[10],[11],[.7]);_,_,b=transition(30,[.7],[100],[110],[.7])
        for k in ['next_value','turnover','cost_dollars']:self.assertAlmostEqual(a[k],b[k],11)
        def path(prices):
            cash=100.;q=np.array([0.]);logs=[]
            for i in range(1,len(prices)):
                cash,q,r=transition(cash,q,[prices[i-1]],[prices[i]],[.7]);logs.append(r)
            return logs
        self.assertEqual(path([10,11,12,13])[:2],path([10,11,12,99])[:2])

    def test_conservation_over_many_rebalances(self):
        rng=np.random.default_rng(11);cash=10000.;q=np.zeros(3);p=np.full(3,100.)
        for _ in range(200):
            new=p*np.exp(rng.normal(0,.05,3));t=rng.dirichlet(np.ones(4))[:3]*.7
            cash,q,r=transition(cash,q,p,new,t)
            self.assertGreaterEqual(cash,0);self.assertLessEqual(abs(r['cashflow_residual']),1e-9)
            self.assertLessEqual(abs(r['equity_residual']),1e-9)
            np.testing.assert_allclose(r['executed_weights'],t,atol=1e-12)
            self.assertAlmostEqual(r['cost_fraction'],.001*r['turnover'],14);p=new

    def test_invalid_inputs(self):
        for target in [[-.1],[.8],[float('nan')]]:
            with self.assertRaises(ValueError):transition(100,[0],[10],[10],target)
        with self.assertRaises(ValueError):transition(100,[0],[10],[0],[.7])

    def test_frozen_trace_replay_prefix_and_no_terminal_rebalance(self):
        import pandas as pd
        from training.repair.options_self_financing import replay
        dates=pd.bdate_range('2020-01-01',periods=5)
        panel=pd.DataFrame(dict(Close_SPY=[10,11,12,13,14],Close_SH=[10]*5,Close_TLT=[10]*5),index=dates)
        rows=[];value=10000.;previous=np.zeros(3)
        for i in range(4):
            target=np.array([min((i+1)*.05,.15),0,0]);cancel=i==3
            r=legacy(value,previous,target,panel.iloc[i+1].to_numpy()/panel.iloc[i].to_numpy()-1,.001)
            r.update(date=str(dates[i+1]),decision_cutoff=str(dates[i]),execution_date=str(dates[i+1]),
                quote_session=str(dates[i]-pd.Timedelta(days=1)),available_at_assumed=str(dates[i].tz_localize('UTC')),
                decision_time=str(dates[i].tz_localize('UTC')+pd.Timedelta(hours=23)),quote_time_min='unused',quote_time_max='unused',
                seed=11,fold=0,previous_weights=previous.tolist(),executed_weights=target.tolist(),terminal_order_cancelled=cancel)
            rows.append(r);value=r['next_value'];previous=target
        source=pd.DataFrame(rows);a=replay(panel,source);changed=panel.copy();changed.iloc[-1,0]=100
        b=replay(changed,source);np.testing.assert_array_equal(a.next_value.iloc[:-1],b.next_value.iloc[:-1])
        self.assertEqual(a.cost_dollars.iloc[-1],0.)
        np.testing.assert_array_equal(a.units_before.iloc[-1],a.units_after.iloc[-1])
        self.assertNotEqual(a.executed_weights.iloc[-1],a.frozen_target_weights.iloc[-1])

if __name__=='__main__':unittest.main()
