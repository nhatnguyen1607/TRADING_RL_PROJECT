import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
from training.repair import options_assumed as o
from training.repair import experiment as core
from training.v1.seeds import seed_everything
from tests.v1.helpers import frame


def daily():
    dates=pd.bdate_range('2020-01-01',periods=80)
    d=pd.DataFrame(index=dates)
    for j,c in enumerate(['SPY_PutCallRatio','SPY_ATM_PutCallRatio','SPY_IVSkew']):d[c]=np.sin(np.arange(80)/(j+2))+np.arange(80)*.01
    d['quote_time_min']=o.wall(dates,16);d['quote_time_max']=o.wall(dates,16)
    return d,dates

class OptionsAssumedTests(unittest.TestCase):
    def test_legacy_normalization_exceeds_delta(self):
        from training.v1.environment import CausalPortfolioEnv
        f=frame();f.attrs['core_features']=['signal'];env=o.environment(f,f.index[30],f.index[-1],11,'legacy_defect')
        env.weights=np.array([.7,0,0])
        actual=CausalPortfolioEnv._smooth_target_weights(env,np.array([.2,.25,.25]))
        self.assertGreater(abs(actual-env.weights).max(),.09)
    def test_strict_delta_cap_property(self):
        f=frame();f.attrs['core_features']=['signal'];env=o.environment(f,f.index[30],f.index[-1],11,'strict')
        rng=np.random.default_rng(11)
        cases=[(np.array([.7,0,0]),np.array([.2,.25,.25]))]
        cases += [(rng.dirichlet(np.ones(3))*.7,rng.dirichlet(np.ones(3))*.7) for _ in range(1000)]
        for previous,target in cases:
            env.weights=previous;actual=env._smooth_target_weights(target)
            self.assertLessEqual(abs(actual-previous).max(),.05+1e-12)
            self.assertLessEqual(actual.sum(),.7+1e-12);self.assertTrue((actual>=0).all())
    def test_timeline_roundtrip_named_market_index(self):
        d,dates=daily();a,_=o.align_assumed(d,dates,dates)
        market=dates.rename('Date');a=a.loc[market]
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'timeline.csv';a.to_csv(p,index_label='session')
            result=pd.read_csv(p).set_index('session')
            self.assertTrue(pd.DatetimeIndex(result.index).equals(market))
    def test_previous_session_and_dst_clock(self):
        d,dates=daily();a,_=o.align_assumed(d,dates,dates)
        self.assertEqual(a.loc[dates[30],'quote_session'],dates[29])
        self.assertTrue((a.available_at_assumed.dropna()<=a.decision_time.dropna().iloc[1:]).all())
        clocks=o.wall(pd.to_datetime(['2020-03-08','2020-11-01']),23,30).tz_convert('America/New_York')
        self.assertEqual(list(clocks.hour),[23,23]);self.assertEqual(list(clocks.minute),[30,30])
    def test_extras_excluded_before_rolling(self):
        d,dates=daily();a,_=o.align_assumed(d,dates,dates)
        extra=pd.Timestamp('2020-02-08');changed=d.copy();changed.loc[extra]=d.iloc[0];changed.loc[extra,'SPY_IVSkew']=1e12
        b,receipt=o.align_assumed(changed.sort_index(),dates,dates)
        pd.testing.assert_frame_equal(a,b);self.assertIn('2020-02-08',receipt['extra'])
    def test_missing_stale_and_no_future_fill(self):
        d,dates=daily();d=d.drop(dates[30:39]);a,r=o.align_assumed(d,dates,dates)
        self.assertTrue(a.loc[dates[37],o.OPTIONS].isna().all())
        self.assertTrue(a.loc[dates[0],o.OPTIONS].isna().all())
        self.assertEqual(a.loc[dates[30],'quote_session'],dates[29]);self.assertEqual(len(r['missing']),9)
    def test_future_quote_mutation_prefix_features_actions(self):
        d,dates=daily();a,_=o.align_assumed(d,dates,dates)
        changed=d.copy();changed.loc[dates[60]:,['SPY_IVSkew','SPY_PutCallRatio']]*=999
        b,_=o.align_assumed(changed,dates,dates)
        pd.testing.assert_frame_equal(a.loc[:dates[60]],b.loc[:dates[60]])
        f=frame(80);f[o.OPTIONS]=a[o.OPTIONS].to_numpy();f.attrs['core_features']=['signal']
        g=f.copy();g[o.OPTIONS]=b[o.OPTIONS].to_numpy();g.attrs=dict(f.attrs)
        # Compare action trajectories on a finite prefix after rolling warmup.
        for model in ['OptionsDQN','OptionsPPO']:
            logs=[]
            for p in [f,g]:
                p=p.iloc[20:].copy();p.attrs=dict(f.attrs);seed_everything(11)
                e=o.environment(p,p.index[30],p.index[39],11,'probe',model)
                agent=core.make_agent(e,o.ALGORITHMS[model]);logs.append(core.evaluate(e,agent,o.ALGORITHMS[model]))
            np.testing.assert_array_equal(logs[0].action_index,logs[1].action_index)
    def test_resume_network_optimizer_rng_replay_parity(self):
        torch.set_num_threads(1)
        f=frame(170);f.attrs['core_features']=['signal']
        for model in ['DQN','AC_TD','AC_PPO','SAC']:
            seed_everything(11);e=o.environment(f,f.index[30],f.index[-1],11,'resume')
            a=core.make_agent(e,model);core.train_epoch(e,a,model)
            state=core.snapshot(a);attrs=copy.deepcopy({n:getattr(a,n) for n in ['memory','epsilon','learn_step'] if hasattr(a,n)});rng=o.rng_state()
            core.train_epoch(e,a,model);expected=core.evaluate(e,a,model)
            b=core.make_agent(e,model);core.restore(b,state)
            for n,v in attrs.items():setattr(b,n,v)
            o.restore_rng(rng);core.train_epoch(e,b,model);actual=core.evaluate(e,b,model)
            np.testing.assert_array_equal(expected.action_index,actual.action_index)
            for n,v in core.snapshot(a).items():
                if isinstance(v,dict) and n not in ['optimizer','actor_optimizer','q_optimizer']:
                    # Action/equity parity plus module tensors; optimizers tested through continuation.
                    for k,t in v.items():
                        if torch.is_tensor(t):self.assertTrue(torch.equal(t,core.snapshot(b)[n][k]))
    def test_overlay_same_seed_caps_and_prefix(self):
        f=frame(70);f.attrs['core_features']=['signal'];e=o.environment(f,f.index[30],f.index[-1],11,'overlay')
        def stream(action):
            e.reset()
            while not e.done:e.step(action)
            return core.ledger_frame(e.rows)
        a=stream(0);b=stream(3);env=o.environment(f,f.index[30],f.index[-1],11,'overlay')
        x=o.overlay(env,a,b);self.assertTrue(x.outer_beta.between(0,.15).all());self.assertEqual(x.outer_beta.iloc[0],.15)
        weights=np.stack(x.executed_weights);self.assertLessEqual(abs(np.diff(weights,axis=0)).max(),.050001)
        b2=b.copy();b2.loc[20:,'net_return']=.99
        y=o.overlay(env,a,b2);np.testing.assert_array_equal(x.outer_beta.iloc[:21],y.outer_beta.iloc[:21])
        with self.assertRaises(ValueError):o.overlay(env,a,b.assign(seed=22))
    def test_quote_after_completion_and_duplicates_rejected(self):
        d,dates=daily();bad=d.copy();bad.iloc[30,bad.columns.get_loc('quote_time_max')]=o.wall([dates[31]],1)[0]
        with self.assertRaises(ValueError):o.align_assumed(bad,dates,dates)
        with self.assertRaises(ValueError):o.align_assumed(pd.concat([d,d.iloc[:1]]),dates,dates)

if __name__=='__main__':unittest.main()
