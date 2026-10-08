import unittest
import numpy as np
import pandas as pd
from training.repair.options_evidence import query_state,score_details,drift_diagnostic
from training.repair import options_assumed as o
from training.repair.shared_bootstrap import paired_many
from training.v1.statistics import paired_bootstrap
from training.v1.accounting import transition
from tests.repair.test_options_assumed import frame

class EvidenceTests(unittest.TestCase):
    def test_state_substitution_preserves_market_and_private_book(self):
        f=frame(85);f.attrs['core_features']=['signal'];e=o.environment(f,f.index[30],f.index[-1],11,'state')
        e.reset();e.step(1);own=e.weights.copy();a=query_state(e,np.array([0.,.3,.2]),False);b=query_state(e,np.array([0.,.3,.2]),True)
        np.testing.assert_array_equal(a[:,:-4],b[:,:-4]);np.testing.assert_array_equal(e.weights,own)
        np.testing.assert_allclose(b[:,-4:],np.tile([.5,0,.3,.2],(30,1)),atol=1e-8)
        self.assertFalse(np.array_equal(a[:,-4:],b[:,-4:]))
        # A state-sensitive policy exposes the contract difference even if a
        # particular fitted expert happens to choose the same action on a day.
        policy=lambda s:int(np.argmax(s[-1,-3:]))
        self.assertNotEqual(policy(a),policy(b))

    def test_cap_threshold_not_evidence_of_superiority(self):
        from scripts.run_meta_ensemble import _adaptive_options_weight
        from unittest.mock import patch
        empty=pd.DataFrame()
        for gap in [-1.7,-1.,0.,1.]:
            with patch('scripts.run_meta_ensemble._rolling_score',side_effect=[0.,gap]):
                self.assertEqual(_adaptive_options_weight(empty,empty,20,20,1.,0.,.15),.15)
        self.assertAlmostEqual(np.log(.15/.85),-1.7346010553881064)

    def test_score_lag_adversarial(self):
        n=80;r=np.tile([-.0001,.0001],40);a=pd.DataFrame(dict(net_return=.001+r,turnover=np.zeros(n)));b=pd.DataFrame(dict(net_return=-.001+r,turnover=np.zeros(n)))
        expected=score_details(a,b,30);aa=a.copy();bb=b.copy();aa.loc[30:,'net_return']=-.9;bb.loc[30:,'net_return']=.9
        self.assertEqual(expected,score_details(aa,bb,30));self.assertNotEqual(expected['score_gap'],score_details(aa,bb,31)['score_gap'])

    def test_previous_target_cost_is_not_drift_cost(self):
        row=transition(10000,np.array([.7,0,0]),np.array([.7,0,0]),np.array([.1,0,0]),.001)
        self.assertEqual(row['cost_dollars'],0.)
        drift=.7*1.1/1.07;self.assertGreater(abs(drift-.7)*.001,0)

    def test_vector_bootstrap_reference_parity_all_blocks(self):
        logs={};left={};right={};rng=np.random.default_rng(15)
        meta=dict(dataset_manifest_hash='test',protocol_version='v1_causal',cost_mode='test',test_start='2020',test_end='2020')
        for fold in [0,1]:
            for seed in [11,22]:
                for model in ['a','b']:
                    gross=rng.normal(.0005,.01,65);cost=rng.uniform(0,.0001,65);r=(1+gross)*(1-cost)-1;equity=10000*np.cumprod(1+r);prev=np.r_[10000,equity[:-1]]
                    f=pd.DataFrame(dict(date=pd.bdate_range('2020-01-02',periods=65).astype(str),previous_value=prev,next_value=equity,net_return=r,gross_return=gross,cost_fraction=cost,cost_dollars=prev*(1+gross)*cost,turnover=cost/.001))
                    logs[(fold,seed,model)]=f
                left[(fold,seed)]=(logs[(fold,seed,'a')],meta);right[(fold,seed)]=(logs[(fold,seed,'b')],meta)
        fast=paired_many(logs,[('a','b')],samples=25)
        for block in [10,20,40]:
            old=paired_bootstrap(left,right,block_length=block,samples=25,seed=11)
            new=fast[fast.block_length==block]
            np.testing.assert_allclose(new[['delta','ci_low','ci_high']],old[['delta','ci_low','ci_high']],rtol=1e-10,atol=1e-9)

if __name__=='__main__':unittest.main()
