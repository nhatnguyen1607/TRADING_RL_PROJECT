import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from training.v1.classical import ClassicalPolicy
from training.v1.relations import relation_context
from training.v1.environment import CausalPortfolioEnv
from training.v1.accounting import ledger_metrics
from .helpers import frame


class RelationTests(unittest.TestCase):
    def test_E_future_relation_perturbation(self):
        data=frame(150);prices=data[data.attrs['asset_cols']]
        other=prices.copy();other.iloc[90:]*=np.linspace(2,5,60)[:,None]
        pd.testing.assert_frame_equal(relation_context(prices).iloc[:90],relation_context(other).iloc[:90])
        self.assertEqual(len(relation_context(prices).columns),7)


class ClassicalTests(unittest.TestCase):
    def test_diagonal_risk_budget_and_minimum_variance(self):
        d=frame(120);e=CausalPortfolioEnv(d,score_start=d.index[80],score_end=d.index[90]);e.reset()
        with patch('training.v1.classical.regularized_covariance',return_value=np.diag([1.,4.,9.])):
            np.testing.assert_allclose(ClassicalPolicy('RiskParity')(e),.7*np.array([6,3,2])/11,atol=1e-5)
            np.testing.assert_allclose(ClassicalPolicy('MinVariance')(e),.7*np.array([36,9,4])/49,atol=1e-5)

    def test_matched_cost_causality_and_constraints(self):
        data=frame(120);other=data.copy();other.iloc[81:,0]*=4
        for name in ClassicalPolicy.NAMES:
            with self.subTest(name=name):
                a=CausalPortfolioEnv(data,score_start=data.index[80],score_end=data.index[90])
                b=CausalPortfolioEnv(other,score_start=data.index[80],score_end=data.index[90])
                a.reset();b.reset();pa,pb=ClassicalPolicy(name),ClassicalPolicy(name)
                np.testing.assert_allclose(pa(a),pb(b))
                while not a.done:a.step(pa(a))
                log=pd.DataFrame(a.rows)
                self.assertGreater(log.iloc[0].cost_fraction,0)
                self.assertGreater(ledger_metrics(log)['transaction_cost'],0)
                self.assertTrue(all(sum(w)<=.7000001 for w in log.executed_weights))
                np.testing.assert_allclose(log.net_return,log.next_value/log.previous_value-1,atol=1e-15)

    def test_warmup_fallback_and_known_covariance(self):
        d=frame();env=CausalPortfolioEnv(d,score_start=d.index[30],score_end=d.index[40]);env.reset()
        p=ClassicalPolicy('RiskParity',min_observations=50)
        np.testing.assert_allclose(p(env),np.full(3,.7/3))
        self.assertIn('INSUFFICIENT',p.diagnostics[-1]['status'])
        # Identical uncorrelated variances should yield equal allocations.
        rng=np.random.default_rng(2);returns=rng.normal(size=(300,3))*.01
        d=frame(300);d[d.attrs['asset_cols']]=100*np.exp(np.cumsum(returns,axis=0))
        env=CausalPortfolioEnv(d,score_start=d.index[280],score_end=d.index[290]);env.reset()
        for name in ['RiskParity','MinVariance']:
            p=ClassicalPolicy(name,lookback=200)
            self.assertAlmostEqual(p(env).sum(),.7)
            self.assertEqual(p.diagnostics[-1]['status'],'OK')
