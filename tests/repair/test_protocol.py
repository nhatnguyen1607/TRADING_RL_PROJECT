import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

from training.repair.data import align_events, build_options
from training.repair.experiment import make_agent, snapshot, restore, evaluate, train_epoch, options_beta, CONFIG, validate_protocol, evaluate_options_overlay
from training.v1.data import FoldScaler, technical_features, validate_index
from training.v1.environment import CausalPortfolioEnv
from training.v1.accounting import ledger_metrics
from training.v1.local_data import sha256
from tests.v1.helpers import frame


def quotes():
    dates=pd.bdate_range('2020-01-02',periods=25)
    rows=[]
    for i,date in enumerate(dates):
        for j in range(1+i%4):
            rows.append(dict(QUOTE_DATE=str(date.date()),
                QUOTE_UNIXTIME=(date.tz_localize('America/New_York')+pd.Timedelta(hours=16)).timestamp(),
                C_VOLUME=float(j+1),P_VOLUME=float(j+2),C_IV=.1+j*.07+i*.003,
                P_IV=np.nan if j==0 else .2+j*.13+i*.007,STRIKE_DISTANCE_PCT=j*.025))
    return pd.DataFrame(rows)


class RepairedDataTests(unittest.TestCase):
    def test_invalid_split_or_scaler_cannot_enter_training(self):
        split=dict(train_start='2015-01-01',train_end='2019-12-31',validation_start='2020-01-02',
                   validation_end='2021-07-27',test_start='2021-07-28',test_end='2022-12-29',train_n=10,validation_n=5,test_n=360)
        scaler=dict(fit_start=split['train_start'],fit_end=split['train_end'],fit_row_count=10,feature_names=['x'])
        cfg={**CONFIG,'features':['x']}
        validate_protocol(cfg,split,scaler)
        with self.assertRaises(ValueError):validate_protocol(cfg,{**split,'validation_start':'2019-01-01'},scaler)
        with self.assertRaises(ValueError):validate_protocol(cfg,split,{**scaler,'fit_end':split['validation_end']})
        with self.assertRaises(ValueError):validate_protocol(cfg,split,{**scaler,'feature_names':['y']})
    def test_train_only_scaler_future_mutation(self):
        f=frame(120)[['signal']]
        s=FoldScaler().fit(f,f.index[0],f.index[59],fold=0,run_id='test')
        changed=f.copy();changed.iloc[60:]+=10000
        t=FoldScaler().fit(changed,f.index[0],f.index[59],fold=0,run_id='test')
        self.assertEqual(s.snapshot(),t.snapshot())
        self.assertEqual(s.metadata['fit_row_count'],60)

    def test_no_backfill_and_feature_prefix(self):
        f=frame(140);c=f.Close_SPY
        bars=pd.DataFrame(dict(Open=c,High=c*1.01,Low=c*.99,Close=c,Volume=100.),index=f.index)
        before=technical_features(bars)
        changed=bars.copy();changed.iloc[90:]*=10
        pd.testing.assert_frame_equal(before.iloc[:90],technical_features(changed).iloc[:90])
        self.assertTrue(before.Volatility_20.iloc[:20].isna().all())
        broken=bars.copy();broken.iloc[80,0]=np.nan
        with self.assertRaises(ValueError):technical_features(broken)

    def test_asof_actual_availability_stale_and_missing(self):
        times=pd.date_range('2020-01-01',periods=8,tz='UTC')
        events=pd.DataFrame(dict(observation_time=[times[0],times[3]],available_at=[times[2],times[4]],value=[42,np.nan]))
        result=align_events(events,times,['value'],max_staleness='1D')
        self.assertTrue(result.value.iloc[:2].isna().all())
        self.assertEqual(result.value.iloc[2],42)
        self.assertEqual(result.value.iloc[3],42)
        self.assertTrue(result.value.iloc[4:].isna().all())
        changed=events.copy();changed.loc[1,'value']=1000
        pd.testing.assert_frame_equal(result.iloc[:4],align_events(changed,times,['value'],max_staleness='1D').iloc[:4])

    def test_unknown_timezone_and_ambiguous_release_fail(self):
        times=pd.date_range('2020-01-01',periods=3,tz='UTC')
        e=pd.DataFrame(dict(observation_time=[times[0]],available_at=[times[1]],v=[1]))
        for bad in [e.drop(columns='available_at'),pd.concat([e,e]),e.assign(available_at=[pd.NaT])]:
            with self.assertRaises(ValueError):align_events(bad,times,['v'])
        with self.assertRaises(ValueError):align_events(e,times.tz_localize(None),['v'])
        with self.assertRaises(ValueError):align_events(e.assign(available_at=[times[0]-pd.Timedelta(days=1)]),times,['v'])

    def test_duplicate_and_unordered_calendar(self):
        for x in [['2020-01-01','2020-01-01'],['2020-01-02','2020-01-01']]:
            with self.assertRaises(ValueError):validate_index(pd.DatetimeIndex(x))

    def test_builder_chunk_invariance_and_true_count_weighted_mean(self):
        raw=quotes()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'raw.csv';raw.to_csv(path,index=False)
            a=build_options(path,chunksize=1)
            for size in [2,7,500000]:
                b=build_options(path,chunksize=size)
                pd.testing.assert_frame_equal(a.drop(columns='built_at_utc'),b.drop(columns='built_at_utc'),atol=1e-12,rtol=1e-12)
            expected=raw.groupby('QUOTE_DATE').P_IV.mean().to_numpy()
            np.testing.assert_allclose(a.P_IV_mean,expected,equal_nan=True)
            self.assertFalse(a.trading_eligible.any());self.assertTrue(a.available_at.isna().all())
            self.assertTrue((a.quote_time_max==a.observation_time).all())
            # This fixture specifically kills the historical sum-of-chunk-means.
            wrong=raw.groupby('QUOTE_DATE').P_IV.sum(min_count=1).to_numpy()
            self.assertFalse(np.allclose(expected,wrong,equal_nan=True))

    def test_options_prefix_and_receipt_clock(self):
        raw=quotes()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.csv';q=Path(tmp)/'b.csv';raw.to_csv(p,index=False)
            cutoff=sorted(raw.QUOTE_DATE.unique())[20]
            changed=raw.copy();changed.loc[changed.QUOTE_DATE>=cutoff,'P_IV']*=100
            changed.to_csv(q,index=False)
            a=build_options(p,chunksize=7);b=build_options(q,chunksize=3)
            pd.testing.assert_frame_equal(a.loc[:cutoff].iloc[:-1].drop(columns='built_at_utc'),
                b.loc[:cutoff].iloc[:-1].drop(columns='built_at_utc'),atol=1e-12,rtol=1e-12)
            receipts=pd.DataFrame(dict(Date=a.index,available_at=a.quote_time_max+pd.Timedelta(hours=3)))
            known=build_options(p,receipts=receipts)
            self.assertFalse(known.trading_eligible.iloc[:19].any())
            self.assertTrue(known.available_at.iloc[19:].notna().all())
            self.assertFalse(known.trading_eligible[known.Options_SPY_IVSkew_Z20.isna()].any())
            receipts.available_at-=pd.Timedelta(days=1)
            with self.assertRaises(ValueError):build_options(p,receipts=receipts)

    def test_late_or_missing_dependency_blocks_rolling_panel(self):
        raw=quotes();raw['C_IV']=.1;raw['P_IV']=.2
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'quotes.csv';raw.to_csv(path,index=False)
            original=build_options(path)
            receipts=pd.DataFrame(dict(Date=original.index,available_at=original.quote_time_max+pd.Timedelta(hours=3)))
            late=receipts.available_at.iloc[-1]+pd.Timedelta(days=2)
            receipts.iloc[5,1]=late
            known=build_options(path,receipts=receipts)
            self.assertTrue((known.available_at.iloc[19:25]==late).all())
            self.assertTrue((known.source_available_at.iloc[19:25]<known.available_at.iloc[19:25]).all())
            self.assertFalse(known.trading_eligible.iloc[:19].any())
            missing=build_options(path,receipts=receipts.drop(receipts.index[5]))
            self.assertTrue(missing.available_at.iloc[19:25].isna().all())
            self.assertFalse(missing.trading_eligible.any())


class RepairedModelTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(11)
    def env(self):
        f=frame(80)
        return CausalPortfolioEnv(f,score_start=f.index[35],score_end=f.index[55],cache_arrays=True)

    def test_eight_template_indices_and_categorical_ac(self):
        env=self.env();expected=np.array([[0,0,0],[.7,0,0],[0,.7,0],[0,0,.7],[.45,0,.25],[.2,.25,.25],[0,.4,.3],[.3,.2,.2]])
        np.testing.assert_allclose(np.stack(env.portfolios),expected)
        for i in range(8):np.testing.assert_allclose(env._target_weights(i),expected[i])
        ac=make_agent(env,'AC_TD');action=ac.act(env.reset(),deterministic=True)[0]
        self.assertIsInstance(action,int)
        logits=ac.model(torch.tensor(env.reset()).unsqueeze(0))[0]
        self.assertEqual(action,int(logits.argmax()))

    def test_checkpoint_roundtrip_all_models_and_ppo_software_smoke(self):
        for model in ['DQN','AC_TD','SAC','AC_PPO']:
            env=self.env();agent=make_agent(env,model)
            if model in ['DQN','SAC']:agent.batch_size=8
            before=snapshot(agent);result=train_epoch(env,agent,model)
            self.assertEqual(result['steps'],21)
            after=snapshot(agent)
            networks=[k for k,v in vars(agent).items() if isinstance(v,torch.nn.Module)]
            self.assertTrue(any(not torch.equal(before[k][n],after[k][n]) for k in networks for n in before[k]))
            log=evaluate(env,agent,model)
            fresh=make_agent(env,model);restore(fresh,after)
            pd.testing.assert_frame_equal(log,evaluate(env,fresh,model))
            ledger_metrics(log)

    def test_beta_warmup_cap_and_future_mutation(self):
        rng=np.random.default_rng(4)
        r=pd.DataFrame(rng.normal(0,.01,(60,2)),columns=['Baseline','Options']);t=r.abs()
        for i in range(5):self.assertEqual(options_beta(r,t,i),.15)
        for i in range(60):self.assertTrue(0<=options_beta(r,t,i)<=.15)
        rr=r.copy();tt=t.copy();rr.iloc[30:]=1e6;tt.iloc[30:]=1e6
        self.assertEqual(options_beta(r,t,30),options_beta(rr,tt,30))
        self.assertEqual(CONFIG['outer_options']['max_weight_delta'],.05)

    def test_outer_overlay_requires_provenance_and_actual_delta(self):
        f=frame(80)
        def env():return CausalPortfolioEnv(f,score_start=f.index[35],score_end=f.index[55],max_weight_delta=.05)
        logs=[]
        for action in [1,2]:
            e=env();e.reset()
            while not e.done:e.step(action)
            logs.append(pd.DataFrame(e.rows))
        with self.assertRaises(ValueError):evaluate_options_overlay(env(),*logs,availability_receipt=None)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'release.csv'
            r=pd.DataFrame({'date':logs[1].date,'max_feature_available_at':pd.to_datetime(logs[1].decision_cutoff).dt.tz_localize('UTC')})
            r.to_csv(path,index=False)
            receipt=dict(status='VERIFIED_RELEASE_TIMESTAMPS',path=str(path),sha256=sha256(path))
            out=evaluate_options_overlay(env(),*logs,availability_receipt=receipt)
            self.assertTrue(out.outer_beta.between(0,.15).all())
            self.assertTrue((np.abs(np.diff(np.vstack([[0,0,0],*out.executed_weights]),axis=0))<=.0500001).all())
            bad=logs[1].copy();bad.seed=99
            with self.assertRaises(ValueError):evaluate_options_overlay(env(),logs[0],bad,availability_receipt=receipt)
            r.max_feature_available_at+=pd.Timedelta(days=3);r.to_csv(path,index=False)
            receipt['sha256']=sha256(path)
            with self.assertRaises(ValueError):evaluate_options_overlay(env(),*logs,availability_receipt=receipt)

    def test_no_extra_feature_shift_and_execution_order(self):
        env=self.env();state=env.reset();cutoff=env.current_step
        np.testing.assert_array_equal(state[-1,:-4],env.df[env.feature_cols].iloc[cutoff].to_numpy(dtype=np.float32))
        _,_,_,row=env.step(1)
        self.assertEqual(pd.Timestamp(row['execution_date']),env.dates[cutoff+1])
        self.assertEqual(row['gross_return'],0.)
        self.assertGreater(row['cost_dollars'],0.)
        self.assertEqual(row['decision_cutoff'],str(env.dates[cutoff]))


if __name__=='__main__':unittest.main()
