import unittest
import numpy as np
import pandas as pd
from training.repair import options_assumed as o
from training.repair.options_cap_study import constraints
from training.repair.options_v2 import choose,gate,select,CONFIG
from tests.repair.test_options_assumed import frame

class V2Tests(unittest.TestCase):
    def env(self):
        f=frame(110);f.attrs['core_features']=['signal']
        return o.environment(f,f.index[30],f.index[-1],11,'v2_test')

    def streams(self):
        logs=[]
        for action in [0,3]:
            e=self.env();e.reset()
            while not e.done:e.step(action)
            logs.append(o.ledger_frame(e.rows))
        return logs

    def test_warmup_cost_preview_no_mutation(self):
        e=self.env();e.reset();before=e.weights.copy()
        beta,info=choose(e,[.7,0,0],[0,0,.7],np.zeros((19,2)),5,.5)
        self.assertEqual(beta,0);np.testing.assert_array_equal(e.weights,before)
        e.step([.7,0,0]);self.assertEqual(info['predicted_cost_fraction'],e.rows[-1]['cost_fraction'])

    def test_cost_affects_choice_and_uses_smoothed_fee(self):
        e=self.env();e.weights=np.array([.7,0,0])
        history=np.tile([.001,.001001],(60,1));a=[.7,0,0];b=[0,0,.7]
        costly,_=choose(e,a,b,history,5,0.)
        e.transaction_cost=0.;free,_=choose(e,a,b,history,5,0.)
        self.assertEqual(costly,0.);self.assertEqual(free,1.)

    def test_window_only_last_sixty(self):
        e=self.env();r=np.random.default_rng(1).normal(0,.01,(90,2));changed=r.copy();changed[:30]=99
        self.assertEqual(choose(e,[.7,0,0],[0,0,.7],r,5,0),choose(e,[.7,0,0],[0,0,.7],changed,5,0))

    def test_deterministic_caps_cost_and_terminal(self):
        a,b=self.streams()
        for h in CONFIG['horizons']:
            x=gate(self.env(),a,b,h);y=gate(self.env(),a,b,h)
            np.testing.assert_array_equal(x.beta,y.beta);constraints(x)
            np.testing.assert_array_equal(x.predicted_cost_fraction,x.cost_fraction)
            self.assertTrue(x.beta.between(0,1).all());self.assertTrue(x.beta.iloc[:20].eq(0).all())
            self.assertEqual(x.cost_fraction.iloc[-1],0.)
            with self.assertRaises(ValueError):gate(self.env(),a,b.assign(seed=22),h)

    def test_future_prices_features_do_not_change_past_gate(self):
        original=frame(110);original.attrs['core_features']=['signal'];changed=original.copy();changed.attrs=original.attrs.copy()
        changed.iloc[75:,changed.columns.get_loc('signal')]=999
        for col in ['Close_SPY','Close_SH','Close_TLT']:changed.iloc[75:,changed.columns.get_loc(col)]*=2
        results=[]
        for f in [original,changed]:
            def env():return o.environment(f,f.index[30],f.index[-1],11,'prefix')
            streams=[]
            for action in [0,3]:
                e=env();e.reset()
                while not e.done:e.step(action)
                streams.append(o.ledger_frame(e.rows))
            results.append(gate(env(),*streams,5))
        np.testing.assert_array_equal(results[0].beta.iloc[:46],results[1].beta.iloc[:46])
        np.testing.assert_array_equal(results[0].next_value.iloc[:45],results[1].next_value.iloc[:45])

    def test_selection_all_folds_guards_tie_and_no_candidate(self):
        rows=[]
        from training.v1.statistics import METRICS
        for f in [0,1]:
            for model in ['Fixed50_50','V2_H5','V2_H20']:
                row=dict.fromkeys(METRICS,0.);row.update(fold=f,model=model,final_wealth=10000 if model=='Fixed50_50' else 10001,
                    sharpe=1.,max_drawdown=-.1,transaction_cost=100.);rows.append(row)
        r=pd.DataFrame(rows);self.assertEqual(select(r)[0],5)
        r.loc[(r.fold==1)&(r.model!='Fixed50_50'),'sharpe']=.9;self.assertIsNone(select(r)[0])
        r=pd.DataFrame(rows);r.loc[r.model!='Fixed50_50','transaction_cost']=101;self.assertIsNone(select(r)[0])

if __name__=='__main__':unittest.main()
