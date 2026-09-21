"""Synthetic execution safety, learner parity, estimator and resume regressions."""
import io,json,random,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from .helpers import frame
from training.v1 import gen3_registry as reg
from training.v1.gen3_execution import Observer,ObservedEnv,csv_sink,fit_hold,require_training
from training.v1.gen3_hold_dqn import HoldPortfolioEnv,HoldDQNAgent,HoldConfig
from training.v1.gen3_reporting import success_gate,verdict,mechanism
from training.v1.experts import ExpertConfig,evaluate_agent
from training.v1.registry import RunRegistry,canonical_json
from training.v1.seeds import seed_everything
from training.v1.statistics import METRICS


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def env(self,end=32):
        f=frame();f.index=pd.bdate_range('2010-01-01',periods=len(f))
        return HoldPortfolioEnv(f,score_start=f.index[30],score_end=f.index[end],seed=42,cache_arrays=True)
    def test_observation_does_not_change_fit(self):
        a=self.env();fold=SimpleNamespace(fold_id=0,train_start=a.dates[0],train_end=a.score_end)
        plain,h1=fit_hold(a,fold,ExpertConfig(episodes=100),HoldConfig(0));rng1=random.getstate();torch1=torch.get_rng_state()
        rows=[];traced,h2=fit_hold(self.env(),fold,ExpertConfig(episodes=100),HoldConfig(0),observer=Observer(rows.append))
        self.assertEqual(h1,h2);self.assertEqual(rng1,random.getstate());self.assertTrue(torch.equal(torch1,torch.get_rng_state()))
        for name,value in plain.policy_net.state_dict().items():self.assertTrue(torch.equal(value,traced.policy_net.state_dict()[name]))
        for name,value in plain.target_net.state_dict().items():self.assertTrue(torch.equal(value,traced.target_net.state_dict()[name]))
        self.assertEqual(len(rows),300);self.assertEqual(len(plain.memory),len(traced.memory))
        for left,right in zip(plain.memory,traced.memory):
            self.assertEqual(left[1],right[1]);self.assertEqual(left[2],right[2])
        self.assertTrue(all(len(r['q_values'])==9 for r in rows));self.assertEqual(rows[-1]['episode'],100)
        self.assertTrue(all(r['validation'] is None for r in h2))
    def test_observed_evaluation_identical_ledger_and_timing(self):
        env=self.env(40);seed_everything(42);agent=HoldDQNAgent(env.observation_space.shape)
        base=evaluate_agent(env,agent,'DQN');rows=[];obs=Observer(rows.append);obs.attach(agent)
        actual=evaluate_agent(ObservedEnv(self.env(40),obs,.001,False),agent,'DQN')
        pd.testing.assert_frame_equal(base,actual)
        h=io.StringIO();sink=csv_sink(h)
        for row in rows:sink(row)
        d=pd.read_csv(io.StringIO(h.getvalue()),float_precision='round_trip')
        active,summary,transitions,economic=mechanism(d,actual,'DQN_V3',0,42)
        self.assertEqual(summary['canonical_rows'],11);self.assertEqual(summary['mechanism_rows'],10)
        self.assertEqual(len(transitions),81)
        np.testing.assert_array_equal(active.next_period_net_return,actual.net_return.iloc[1:].to_numpy())
        self.assertTrue(all(r['base_reward']==r['replay_reward'] for r in rows))
    def test_fit_configuration_cannot_change(self):
        with self.assertRaises(ValueError):fit_hold(self.env(),None,ExpertConfig(episodes=1),HoldConfig(0))
    def test_no_evaluation_without100(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(reg,'ROOT',Path(tmp)),patch.object(reg,'MANIFEST',Path(tmp)/'manifest'):
            with self.assertRaises(FileNotFoundError):require_training()
            (Path(tmp)/'manifest').write_text('frozen')
            (Path(tmp)/'TRAINING_COMPLETE.json').write_text(canonical_json(dict(manifest_hash=reg.sha256(Path(tmp)/'manifest'),fits=[])))
            with self.assertRaises(ValueError):require_training()
    def fixture(self):
        return pd.DataFrame([dict(fold=k,seed=s,**{m:(-.1 if m=='max_drawdown' else 1.) for m in METRICS}) for k in range(5) for s in reg.SEEDS])
    def test_primary_paired_and_ensemble_marginal_are_distinct(self):
        b=self.fixture();a=b.copy();a['sharpe']+=.1
        for k in range(5):
            idx=a.index[a.fold==k];b.loc[idx,'turnover']=[1,2,100,1,2,100,1,2,100,1];a.loc[idx,'turnover']=[0,50,99,0,50,99,0,50,99,0]
        a['transaction_cost']-=.1
        primary=success_gate(a,b);ensemble=success_gate(a,b,ensemble=True)
        self.assertTrue(primary['criteria']['turnover']);self.assertFalse(ensemble['criteria']['turnover'])
    def test_hold_only_cannot_rescue_primary(self):
        bad=dict(passed=False,median_paired_sharpe=-1);good=dict(passed=True,median_paired_sharpe=10)
        self.assertEqual(verdict(bad,good,{'legacy':good},True)[0],'NO_GEN3_CANDIDATE')
    def test_risk_fold_veto_and_zero_gain(self):
        b=self.fixture();a=b.copy();a['sharpe']+=1;a['turnover']-=.1;a['transaction_cost']-=.1
        a.loc[a.fold==2,'max_drawdown']=-.121
        self.assertFalse(success_gate(a,b)['criteria']['per_fold_drawdown'])
        self.assertFalse(success_gate(b,b)['criteria']['paired_sharpe'])
        self.assertTrue(success_gate(b,b,legacy=True)['passed'])
    def test_lock_single_creator(self):
        with tempfile.TemporaryDirectory() as tmp:
            with reg.file_lock(Path(tmp)/'key'):
                with self.assertRaises(OSError):
                    with reg.file_lock(Path(tmp)/'key'):pass
            with reg.file_lock(Path(tmp)/'key'):pass
    def test_resume_dead_preserve_completed_reuse(self):
        fold=dict(fold_id=0,train_end='2018-12-31',validation_end='2019-12-31',test_start='2020-01-02',test_end='2020-12-31')
        cfg={'manifest_hash':'b'*64};m=dict(dataset_manifest_hash='a'*64,git_sha='c'*40)
        def fakegit(args,**kwargs):return ('c'*40+'\n') if args[1:]==['rev-parse','HEAD'] else ''
        with tempfile.TemporaryDirectory() as tmp,patch.object(reg,'ROOT',Path(tmp)),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit):
            found,old=reg.begin('test','V3_PRIMARY',cfg,fold,42,m);old.write_json('preserve.json',{'evidence':1});p=old.path
            with self.assertRaises(RuntimeError):reg.begin('test','V3_PRIMARY',cfg,fold,42,m)
            with patch.object(reg,'alive',return_value=False):found,new=reg.begin('test','V3_PRIMARY',cfg,fold,42,m)
            self.assertEqual(RunRegistry.verify(p)['status'],'FAILED');self.assertEqual(reg.read(p/'preserve.json'),{'evidence':1})
            self.assertTrue((new.path/'replacement.json').exists());new.complete()
            found,none=reg.begin('test','V3_PRIMARY',cfg,fold,42,m);self.assertEqual(found,new.path);self.assertIsNone(none)
            with self.assertRaises(ValueError):reg.begin('test','V3_PRIMARY',{'manifest_hash':'d'*64},fold,42,m)
    def test_performance_retry_rejected(self):
        fold=dict(fold_id=0,train_end='2018-12-31',validation_end='2019-12-31',test_start='2020-01-02',test_end='2020-12-31');cfg={'test':1};m=dict(dataset_manifest_hash='a'*64,git_sha='c'*40)
        def fakegit(args,**kw):return ('c'*40+'\n') if args[1:]==['rev-parse','HEAD'] else ''
        with tempfile.TemporaryDirectory() as tmp,patch.object(reg,'ROOT',Path(tmp)),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit):
            _,old=reg.begin('test','V3_PRIMARY',cfg,fold,42,m);old.write_json('failure.json',{'reason':'WEAK_PERFORMANCE'});old.complete('FAILED')
            with self.assertRaises(RuntimeError):reg.begin('test','V3_PRIMARY',cfg,fold,42,m)


    def test_synthetic_report_twice_byte_identical(self):
        from contextlib import ExitStack
        from training.v1 import gen3_reporting as reporting
        from training.v1.statistics import paired_bootstrap
        from training.v1.accounting import ledger_frame
        from training.v1.environment import CausalPortfolioEnv
        env=self.env(55);seed_everything(42);agent=HoldDQNAgent(env.observation_space.shape)
        rows=[];obs=Observer(rows.append);obs.attach(agent)
        new=evaluate_agent(ObservedEnv(env,obs,.001,False),agent,'DQN')
        f=env.df.copy();f.index=env.dates;f.attrs=dict(feature_cols=env.feature_cols,asset_cols=env.asset_cols);oldenv=CausalPortfolioEnv(f,score_start=env.score_start,score_end=env.score_end)
        oldenv.reset()
        while not oldenv.done:oldenv.step(0)
        old=ledger_frame(oldenv.rows)
        folds=[dict(fold_id=k,test_start=str(env.score_start.date()),test_end=str(env.score_end.date())) for k in range(5)]
        m=dict(folds=folds,dataset_manifest_hash='a'*64,interpretation='SYNTHETIC_ONLY',git_sha='b'*40,sources={})
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);(root/'manifest').write_text('synthetic')
            handles={};indices={};metas={}
            for k in range(5):
                index=[]
                for model in ('DQN_V1','DQN_V2','DQN_V3','DQN_V3_HOLD_ONLY','G0_V1','G0_V2','G0_V3',*reg.CLASSICAL):
                    for seed in (reg.SEEDS if model not in reg.CLASSICAL else [42]):
                        path=root/f'{k}_{model}_{seed}';path.mkdir();isnew=model in ('DQN_V3','DQN_V3_HOLD_ONLY')
                        handles[str(path)]=new if isnew else old
                        metas[str(path)]=dict(dataset_manifest_hash='a'*64,seed=seed,protocol_version='v1_causal',cost_mode='proportional_target_L1')
                        if isnew:
                            with (path/'decisions.csv').open('w',newline='') as h:
                                sink=csv_sink(h)
                                for r in rows:sink(r)
                        index.append(dict(model=model,fold=k,seed=seed,path=str(path)))
                indices[str(root/f'fold{k}_test_index.json')]=index
            original_read=reg.read
            patches=[patch.object(reg,'ROOT',root),patch.object(reg,'MANIFEST',root/'manifest'),patch.object(reg,'frozen',return_value=m),
                patch.object(reg,'training_complete',return_value={'fits':[]}),patch.object(reporting,'require_training'),
                patch.object(reg,'read',side_effect=lambda p:indices[str(p)] if str(p) in indices else original_read(p)),
                patch.object(reg,'verify_source',side_effect=lambda r:Path(r['path'])),patch.object(reg,'source_receipt',side_effect=lambda p:{'path':str(p)}),
                patch.object(RunRegistry,'verify',side_effect=lambda p:metas[str(p)]),patch.object(reporting,'load_log',side_effect=lambda p:handles[str(p)]),
                patch.object(reporting,'inputs',return_value=(f,folds,{})),
                patch.object(reporting,'paired_bootstrap',side_effect=lambda a,b,**kw:paired_bootstrap(a,b,block_length=20,samples=2,seed=42))]
            for item in patches:stack.enter_context(item)
            a=reporting.report(root/'first');b=reporting.report(root/'second')
            self.assertEqual(a,b);self.assertEqual(original_read(root/'first'/'REPORT_HASHES.json'),original_read(root/'second'/'REPORT_HASHES.json'))
            self.assertEqual(len(a['paired_statistics']),5);self.assertFalse(a['HOLD_ONLY_CANDIDATE_ELIGIBLE'])


    def test_synthetic_registry_fit_checkpoint_evaluation_and_reuse(self):
        from contextlib import ExitStack
        from training.v1 import gen3_execution as execution
        from dataclasses import asdict
        f=frame();f.index=pd.bdate_range('2010-01-01',periods=len(f))
        dates=lambda i:str(f.index[i].date())
        fold=dict(fold_id=0,train_start=dates(0),train_end=dates(32),validation_start=dates(33),validation_end=dates(39),test_start=dates(40),test_end=dates(65))
        def fakegit(args,**kw):return ('c'*40+'\n') if args[1:]==['rev-parse','HEAD'] else ''
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);manifest=root/'manifest';manifest.write_text('synthetic')
            stack.enter_context(patch.object(reg,'ROOT',root));stack.enter_context(patch.object(reg,'MANIFEST',manifest))
            stack.enter_context(patch('training.v1.registry.subprocess.check_output',side_effect=fakegit))
            source=RunRegistry(root/'source',model='DQN',config={'synthetic':True},dataset_manifest_hash='a'*64,fold=fold,seed=42)
            source.write_json('scaler.json',dict(feature_names=['signal'],mean=[0.],scale=[1.]));source.complete()
            m=dict(folds=[fold],dataset_manifest_hash='a'*64,git_sha='c'*40,features=['signal'],expert_config=asdict(ExpertConfig(episodes=100)),expert_sources={'0_DQN_42':reg.source_receipt(source.path)})
            stack.enter_context(patch.object(reg,'frozen',return_value=m));stack.enter_context(patch.object(execution,'inputs',return_value=(f,[fold],{})))
            result=execution.train(0,'V3_PRIMARY',42);self.assertFalse(result['reused'])
            self.assertEqual(RunRegistry.verify(result['path'])['status'],'COMPLETE')
            self.assertTrue(execution.train(0,'V3_PRIMARY',42)['reused'])
            stack.enter_context(patch.object(execution,'require_training'))
            path=execution.evaluate(0,'V3_PRIMARY',42);meta=RunRegistry.verify(path)
            self.assertEqual(meta['status'],'COMPLETE');self.assertEqual(meta['config']['action_count'],9)
            self.assertEqual(execution.evaluate(0,'V3_PRIMARY',42),path)
            self.assertEqual(len(pd.read_csv(Path(path)/'decisions.csv')),26)


if __name__=='__main__':unittest.main()
