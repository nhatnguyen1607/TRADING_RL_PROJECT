import copy
import json
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from training.repair import train_only_netgate as g
from tests.repair.test_options_sf_e2e import fixture,agents


def data():
    f,_,_=fixture();f.index=pd.bdate_range('2017-01-03',periods=len(f))
    for j,c in enumerate(g.m.e.d.o.OPTIONS):f[c]=np.sin(np.arange(len(f))/(j+3))
    t=pd.DataFrame(index=f.index);o=g.m.e.d.o
    t['decision_time']=o.wall(f.index,23,30);t['quote_session']=f.index-pd.Timedelta(days=1)
    t['quote_time_min']=o.wall(f.index-pd.Timedelta(days=1),16);t['quote_time_max']=t.quote_time_min
    t['available_at_assumed']=o.wall(f.index,0)
    fold=dict(fold=-2,start=str(f.index[30].date()),end=str(f.index[94].date()))
    return f,t,fold


class TrainNetGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f,cls.t,cls.fold=data()
        cls.ref=g.m.e.rollout(cls.f,cls.t,cls.fold,11,agents)
        cls.stream=g.make_stream(cls.ref,cls.f,cls.t);cls.scaler=g.scaler_fit(cls.stream)

    def test_small_bounded_formula_and_reproducible_init(self):
        sc=dict(features=g.FEATURES,mean=[0]*4,scale=[1]*4)
        self.assertEqual(g.beta(np.zeros(5),[0]*4,sc),.075)
        for bias in [-1e6,0,1e6]:self.assertTrue(0<=g.beta([0,0,0,0,bias],[0]*4,sc)<=.15)
        np.testing.assert_array_equal(g.initial(44),g.initial(44))
        self.assertFalse(np.array_equal(g.initial(11),g.initial(22)))

    def test_three_parameter_settings_cached_vs_full_and_original(self):
        # Synthetic formula/implementation tests, not market candidates or a grid.
        for theta in [np.zeros(5),g.initial(11),np.array([.2,-.3,.1,.15,-.4])]:
            cached=g.replay(self.stream,theta,self.scaler)
            with patch('training.repair.options_evidence.load_log',side_effect=AssertionError('Old trace')):
                joint=g.joint(self.f,self.f,self.t,self.fold,11,agents,theta,self.scaler)
            errors=g.parity(cached,joint,self.ref)
            self.assertTrue(all(v==0 for v in errors.values()))
            again=g.replay(self.stream,theta,self.scaler)
            pd.testing.assert_frame_equal(cached,again,check_exact=True)

    def test_future_quote_release_score_and_alignment_rejected(self):
        cut=self.f.index[40];clock=self.t.loc[cut].copy();a=g.m.e.Book();b=g.m.e.Book()
        clock['quote_session']=cut
        with self.assertRaises(ValueError):g.feature_row(self.f,clock,cut,a,b)
        clock=self.t.loc[cut].copy();clock['available_at_assumed']=pd.Timestamp(clock['decision_time'])+pd.Timedelta(seconds=1)
        with self.assertRaises(ValueError):g.feature_row(self.f,clock,cut,a,b)
        row=dict(date=str(cut+pd.Timedelta(days=1)),seed=11,fold=0,net_return=99.,turnover=.1,gross_return=99.)
        a.rows=[row];b.rows=[row.copy()]
        with self.assertRaisesRegex(ValueError,'Future score'):g.feature_row(self.f,self.t.loc[cut],cut,a,b)
        bad=copy.deepcopy(self.ref);bad['OptionsEnsemble'].loc[0,'seed']=44
        with self.assertRaisesRegex(ValueError,'alignment'):g.make_stream(bad,self.f,self.t)

    def test_scaler_train_only_and_future_feature_prefix(self):
        bad=copy.deepcopy(self.stream);bad[-1]['meta']['execution_date']='2020-01-02'
        with self.assertRaisesRegex(ValueError,'outside fit'):g.scaler_fit(bad)
        future=self.f.copy();future.attrs=self.f.attrs.copy();future.loc[self.f.index[60]:,g.m.e.d.o.OPTIONS]+=99
        r=g.m.e.rollout(future,self.t,self.fold,11,agents);s=g.make_stream(r,future,self.t)
        # A gate scaler is frozen from fit and never re-fit on this future mutation.
        a=g.replay(self.stream,g.initial(11),self.scaler);b=g.replay(s,g.initial(11),self.scaler)
        np.testing.assert_array_equal(a.beta.iloc[:31],b.beta.iloc[:31])
        np.testing.assert_array_equal(np.stack(a.target_weights.iloc[:31]),np.stack(b.target_weights.iloc[:31]))
        subset=copy.deepcopy(self.stream[:20]);before=g.scaler_fit(subset)
        changed=copy.deepcopy(self.stream);changed[30]['x']=[1e9]*4
        self.assertEqual(before,g.scaler_fit(changed[:20]))

    def test_net_objective_exact_and_future_outcome_not_current_input(self):
        theta=g.initial(11);log=g.replay(self.stream,theta,self.scaler)
        want=-252*np.log1p(log.net_return).mean()+g.CONFIG['l2']*(theta**2).sum()
        self.assertAlmostEqual(g.objective(self.stream,theta,self.scaler),want,12)
        gross=-252*np.log1p(log.gross_return).mean()+g.CONFIG['l2']*(theta**2).sum()
        self.assertGreater(want,gross)
        altered=copy.deepcopy(self.stream);altered[10]['p1'][0]*=1.001
        with self.assertRaisesRegex(ValueError,'Discontinuous'):g.replay(altered,theta,self.scaler)
        changed=g.replay(altered[:11],theta,self.scaler)
        np.testing.assert_array_equal(log.beta.iloc[:11],changed.beta.iloc[:11])
        np.testing.assert_array_equal(log.target_weights.iloc[10],changed.target_weights.iloc[10])
        self.assertNotEqual(log.next_value.iloc[10],changed.next_value.iloc[10])
        modified=copy.deepcopy(self.ref);modified['Fixed50_50'].loc[10,'net_return']=-.9
        after=g.make_stream(modified,self.f,self.t)
        np.testing.assert_array_equal(self.stream[10]['x'],after[10]['x'])
        self.assertNotEqual(self.stream[11]['x'][-1],after[11]['x'][-1])

    def test_numeric_gradient_and_fee_sizing(self):
        theta=g.initial(11);short=self.stream[:12];grad=g.gradient(short,theta,self.scaler)
        direction=np.ones(5)/np.sqrt(5);h=1e-5
        direct=(g.objective(short,theta+h*direction,self.scaler)-g.objective(short,theta-h*direction,self.scaler))/(2*h)
        self.assertAlmostEqual(float(grad@direction),direct,6)
        log=g.replay(self.stream,theta,self.scaler);g.m.verify_book(log)
        self.assertTrue(log.beta.between(0,.15).all());self.assertEqual(log.cost_dollars.iloc[-1],0.)

    def test_lossless_saved_stream_resume_types_and_policy(self):
        original=copy.deepcopy(self.stream)
        original[0]['meta']['seed']=np.int64(11)
        original[0]['meta']['terminal_order_cancelled']=np.bool_(False)
        saved=json.loads(json.dumps(g.native(original)))
        self.assertIs(saved[0]['meta']['terminal_order_cancelled'],False)
        self.assertIsInstance(saved[0]['meta']['seed'],int)
        self.assertEqual(saved,self.stream)
        a=g.replay(original,g.initial(11),self.scaler)
        b=g.replay(saved,g.initial(11),self.scaler)
        pd.testing.assert_frame_equal(a,b,check_exact=True)


if __name__=='__main__':unittest.main()
