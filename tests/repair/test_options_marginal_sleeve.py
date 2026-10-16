import copy
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from training.repair import options_marginal_sleeve as m
from tests.repair.test_options_sf_e2e import fixture, agents


def histories(z):
    fixed=[dict(date=str(d),seed=11,fold=0,net_return=.001) for d in pd.date_range('2020-01-01',periods=len(z))]
    constant=[dict(r,net_return=r['net_return']+v) for r,v in zip(fixed,z)]
    return fixed,constant


class MarginalSleeveTests(unittest.TestCase):
    def test_formula_warmup_zero_negative_and_cap(self):
        for z,want in [([],.15),([-.1]*4,.15),([0.]*5,0.),([-.1]*5,0.),([.1]*5,.15),([.01,.01,.01,-.01,-.01],.03)]:
            a,b=histories(z)
            self.assertAlmostEqual(m.evidence(a,b,'2020-03-01',11)['beta'],want,14)
        a,b=histories([1e-13]*5);self.assertEqual(m.evidence(a,b,'2020-03-01',11)['beta'],0.)

    def test_window_and_future_injection_even_warmup(self):
        a,b=histories([-1.]*10+[.01]*20)
        self.assertAlmostEqual(m.evidence(a,b,'2020-03-01',11)['beta'],.15)
        a,b=histories([.01]*6)
        with self.assertRaisesRegex(ValueError,'Future'):m.evidence(a,b,'2020-01-05',11)
        with self.assertRaisesRegex(ValueError,'Future'):m.evidence(a[:1],b[:1],'2019-12-31',11)
        with self.assertRaisesRegex(ValueError,'seed'):m.evidence(a,b,'2020-03-01',44)
        b[0]['date']='2020-02-01'
        with self.assertRaisesRegex(ValueError,'date'):m.evidence(a,b,'2020-03-01',11)

    def test_observed_fee_changes_only_next_decision(self):
        a,b=histories([.001]*5)
        now=m.evidence(a,b,'2020-01-05',11)['beta']
        next_a=dict(a[-1],date='2020-01-06');next_b=dict(next_a,net_return=-.8)
        with self.assertRaises(ValueError):m.evidence(a+[next_a],b+[next_b],'2020-01-05',11)
        self.assertEqual(m.evidence(a,b,'2020-01-05',11)['beta'],now)
        self.assertEqual(m.evidence(a+[next_a],b+[next_b],'2020-01-06',11)['beta'],0.)

    def test_gate_original_adapter_and_fold_veto(self):
        rows=[]
        for fold in [0,1]:
            for model in [m.NAME,*m.BASES]:
                row={k:0. for k in m.METRICS};row.update(model=model,fold=fold,final_wealth=10000.,sharpe=1.,max_drawdown=-.05,transaction_cost=10.)
                if model==m.NAME:row.update(final_wealth=10100,transaction_cost=9)
                rows.append(row)
        frame=pd.DataFrame(rows);self.assertEqual(m.select(frame)['status'],'DEVELOPMENT_CANDIDATE_ONLY')
        frame.loc[(frame.model==m.NAME)&(frame.fold==0),'sharpe']=.99
        frame.loc[(frame.model==m.NAME)&(frame.fold==1),'sharpe']=99
        self.assertEqual(m.select(frame)['status'],'NO_CANDIDATE')
        frame.loc[frame.model==m.NAME,'sharpe']=1
        frame.loc[frame.model=='MetaCap0.15','transaction_cost']=8
        self.assertFalse(m.select(frame)['cost_checks']['MetaCap0.15'])
        adapted=frame.replace({'model':{m.NAME:m.e.candidate.CONFIG['name']}})
        self.assertEqual(m.select(frame),m.e.candidate.select(adapted))

    def test_prefix_reproducibility_accounting_and_future_quote(self):
        f,t,fold=fixture();changed=f.copy();changed.attrs=f.attrs.copy()
        changed.loc[f.index[60]:,'Close_SPY']*=2
        changed.loc[f.index[60]:,'signal']=99
        with patch('training.repair.options_evidence.load_log',side_effect=AssertionError('Old trace input')):
            a=m.e.rollout(f,t,fold,44,agents);b=m.e.rollout(changed,t,fold,44,agents)
            def gate(result):return m.gate(result['Fixed50_50'],result['Constant15'],result['OptionsEnsemble'])
            x=gate(a);y=gate(b);again=gate(a)
        pd.testing.assert_frame_equal(x,again,check_exact=True)
        m.verify_book(x);m.verify_evidence(x,a['Fixed50_50'],a['Constant15'])
        np.testing.assert_array_equal(x.beta.iloc[:31],y.beta.iloc[:31])
        np.testing.assert_array_equal(np.stack(x.target_weights.iloc[:31]),np.stack(y.target_weights.iloc[:31]))
        np.testing.assert_array_equal(x.next_value.iloc[:30],y.next_value.iloc[:30])
        # Inject a realized future NET return into the *current* row: no effect until next decision.
        altered=copy.deepcopy(a);altered['Constant15'].loc[10,'net_return']=-999
        z=gate(altered)
        np.testing.assert_array_equal(x.beta.iloc[:11],z.beta.iloc[:11])
        self.assertNotEqual(float(x.beta.iloc[11]),float(z.beta.iloc[11]))
        bad=copy.deepcopy(a);bad['Fixed50_50'].loc[0,'quote_session']=bad['Fixed50_50'].loc[0,'decision_cutoff']
        with self.assertRaisesRegex(ValueError,'Unavailable'):gate(bad)
        bad=copy.deepcopy(a);bad['Constant15'].loc[0,'seed']=55
        with self.assertRaisesRegex(ValueError,'Misaligned'):gate(bad)


if __name__=='__main__':unittest.main()
