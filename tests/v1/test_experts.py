import unittest
import numpy as np
import pandas as pd
from training.v1.ensemble import ac_weight,evaluate_ensemble
from training.v1.environment import CausalPortfolioEnv
from training.v1.experts import fit_expert,ExpertConfig
from training.v1.folds import walk_forward
from training.ensemble import _adaptive_ac_weight
from .helpers import frame


class EnsembleTests(unittest.TestCase):
    def test_I_current_future_return_excluded(self):
        rng=np.random.default_rng(4)
        r=pd.DataFrame(rng.normal(0,.01,(80,2)),columns=['AC_BASE','DQN_BASE'])
        t=abs(r);other=r.copy();other.iloc[40:]=100
        alpha=ac_weight(r,t,40,True)
        self.assertEqual(alpha,ac_weight(other,t,40,True))
        self.assertEqual(alpha,_adaptive_ac_weight(pd.Series(name=40,dtype=float),r,t))
        self.assertEqual(ac_weight(r,t,40),.5)
        self.assertTrue(.25<=alpha<=.75)

    def test_v1_ensemble_and_legacy_rejection(self):
        d=frame()
        def env():return CausalPortfolioEnv(d,score_start=d.index[40],score_end=d.index[80])
        logs=[]
        for target in [[.6,0,.1],[0,.3,.4]]:
            e=env();e.reset()
            while not e.done:e.step(target)
            log=pd.DataFrame(e.rows)
            log.attrs['expert_provenance']=dict(expert_fit_end=str(d.index[20]),selection_end=str(d.index[30]),
                transaction_cost=.001,max_total_allocation=.7,max_weight_delta=.08)
            logs.append(log)
        for adaptive in [False,True]:
            log=evaluate_ensemble(env(),*logs,adaptive=adaptive)
            self.assertEqual(len(log),41)
            self.assertTrue(log.ac_weight.between(.25,.75).all())
        bad=logs[0].copy();bad.protocol_version='legacy'
        with self.assertRaises(ValueError):evaluate_ensemble(env(),bad,logs[1])

    def test_expert_training_rejects_test_environment(self):
        d=frame(160);fold=walk_forward(d.index,80,40,40)[0]
        test=CausalPortfolioEnv(d,score_start=fold.test_start,score_end=fold.test_end)
        with self.assertRaises(ValueError):fit_expert(test,test,fold,'AC',ExpertConfig())
