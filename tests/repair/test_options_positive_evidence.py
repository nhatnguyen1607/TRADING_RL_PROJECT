import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from tests.repair import test_options_v2 as fixture
from training.repair.options_positive_evidence import choose,gate,select,CONFIG
from training.repair.options_cap_study import constraints
from training.v1.statistics import METRICS

class PositiveEvidenceTests(unittest.TestCase):
    def env(self):return fixture.V2Tests().env()
    def streams(self):return fixture.V2Tests().streams()
    def test_neutral_negative_warmup_and_cap(self):
        e=self.env();e.reset();a,b=self.streams()
        for gap in [-1.,0.,1.,100.]:
            with patch('training.repair.options_positive_evidence.d.score_details',return_value={'score_gap':gap}):
                aa=a.assign(gross_return=0.);bb=b.assign(gross_return=.1)
                beta,info=choose(e,[0,0,0],[0,0,.7],aa,bb,20)
                if gap<=0:self.assertEqual(beta,0.)
                else:self.assertGreater(beta,0.)
                self.assertLessEqual(beta,.15)
                self.assertEqual(choose(e,[0,0,0],[0,0,.7],aa,bb,4)[0],0.)

    def test_cost_filter_fraction_units_preview_no_mutation(self):
        e=self.env();e.weights=np.array([.7,0,0]);before=e.weights.copy();a,b=self.streams()
        with patch('training.repair.options_positive_evidence.d.score_details',return_value={'score_gap':2.}):
            a=a.assign(gross_return=.001);b=b.assign(gross_return=.001001)
            self.assertEqual(choose(e,[.7,0,0],[0,0,.7],a,b,20)[0],0.)
            e.transaction_cost=0.;self.assertGreater(choose(e,[.7,0,0],[0,0,.7],a,b,20)[0],0.)
            np.testing.assert_array_equal(e.weights,before)

    def test_current_future_mutation_excluded_and_twenty_window(self):
        e=self.env();a,b=self.streams();aa=a.copy();bb=b.copy()
        aa.loc[30:,'net_return']=-.9;bb.loc[30:,'net_return']=.9;bb.loc[30:,'gross_return']=99
        self.assertEqual(choose(e,[.7,0,0],[0,0,.7],a,b,30),choose(e,[.7,0,0],[0,0,.7],aa,bb,30))
        aa=a.copy();bb=b.copy();aa.loc[:9,'net_return']=99;bb.loc[:9,'gross_return']=99
        self.assertEqual(choose(e,[.7,0,0],[0,0,.7],a,b,30),choose(e,[.7,0,0],[0,0,.7],aa,bb,30))

    def test_gate_replay_constraints_and_seed(self):
        a,b=self.streams();x=gate(self.env(),a,b);y=gate(self.env(),a,b);constraints(x)
        np.testing.assert_array_equal(x.next_value,y.next_value);np.testing.assert_array_equal(x.cost_fraction,x.predicted_cost_fraction)
        self.assertTrue(x.beta.between(0,.15).all());self.assertTrue(x.beta.iloc[:5].eq(0).all());self.assertEqual(x.cost_fraction.iloc[-1],0.)
        with self.assertRaises(ValueError):gate(self.env(),a,b.assign(seed=22))

    def test_both_cost_guards_and_each_fold(self):
        rows=[]
        for fold in [0,1]:
            for model in ['Fixed50_50','MetaCap0.15',CONFIG['name']]:
                r=dict.fromkeys(METRICS,0.);r.update(model=model,fold=fold,final_wealth=10001 if model==CONFIG['name'] else 10000,sharpe=1.,max_drawdown=-.1,transaction_cost=8. if model=='MetaCap0.15' else 10.)
                rows.append(r)
        f=pd.DataFrame(rows);self.assertEqual(select(f)['status'],'NO_CANDIDATE')
        f.loc[f.model==CONFIG['name'],'transaction_cost']=7.;self.assertEqual(select(f)['status'],'DEVELOPMENT_CANDIDATE_ONLY')
        f.loc[(f.model==CONFIG['name'])&(f.fold==1),'sharpe']=.9;self.assertEqual(select(f)['status'],'NO_CANDIDATE')

if __name__=='__main__':unittest.main()
