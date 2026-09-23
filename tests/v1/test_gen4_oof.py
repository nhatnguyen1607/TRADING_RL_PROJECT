"""Synthetic safety tests for auxiliary-only Gen4 execution; no research outcomes."""
import copy
import csv
import inspect
import json
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from training.v1 import gen4_oof as o
from training.v1.registry import RunRegistry
from training.v1.gen3_hold_dqn import HoldDQNAgent, HoldConfig, greedy_decision
from training.v1.gen3_execution import fit_hold
from training.v1.experts import ExpertConfig
from training.v1.data import FoldScaler
from training.v1.seeds import seed_everything
from .helpers import frame


def fakegit(args,**kw):
    return 'c'*40+'\n' if args[1:]==['rev-parse','HEAD'] else ''


class OOFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows=o.matrix_rows()

    def altered_matrix(self,mutate):
        rows=copy.deepcopy(self.rows);mutate(rows)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'matrix.csv'
            with p.open('w',newline='') as handle:
                w=csv.DictWriter(handle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            return o.matrix_rows(p)

    def test_matrix_counts(self):
        self.assertEqual(len(self.rows),500)
        self.assertEqual(len({r['physical_fit_key'] for r in self.rows}),200)
        self.assertEqual(len({r['physical_fit_key'] for r in self.rows if r['expert']=='DQN_V3'}),130)

    def test_matrix_missing_row_stops(self):
        with self.assertRaises(ValueError):self.altered_matrix(lambda r:r.pop())

    def test_matrix_duplicate_logical_stops(self):
        with self.assertRaises(ValueError):self.altered_matrix(lambda r:r.__setitem__(1,r[0]))

    def test_matrix_cross_lambda_stops(self):
        def change(rows):next(r for r in rows if r['expert']=='DQN_V3')['lambda']='0.0005'
        with self.assertRaisesRegex(ValueError,'lambda'):self.altered_matrix(change)

    def test_physical_key_cannot_alias_another_seed(self):
        def change(rows):
            a=rows[0];b=next(r for r in rows if r['expert']==a['expert'] and r['seed']!=a['seed']);b['physical_fit_key']=a['physical_fit_key']
        with self.assertRaisesRegex(ValueError,'aliases'):self.altered_matrix(change)

    def test_exact_reuse_plan_and_no_ac_training(self):
        unique={r['physical_fit_key']:r for r in self.rows}
        self.assertEqual(sum(r['expert']=='AC' and r['coverage_status']=='REUSABLE' for r in unique.values()),70)
        for e in ('AC','DQN_V3'):
            m={'specs':{'x':{'expert':e,'source':{'path':'read-only'}}}}
            with patch.object(o,'frozen',return_value=m),self.assertRaises(ValueError):o.train('x')

    def test_hold_and_nine_action_identity(self):
        model=HoldDQNAgent((30,5))
        self.assertEqual(model.action_dim,9)
        self.assertEqual(greedy_decision(torch.zeros(9))['action'],8)
        self.assertEqual(HoldConfig(0).lambda_change,.001)
        self.assertEqual(HoldConfig(1).lambda_change,.0005)

    def test_deterministic_seed(self):
        seed_everything(42);a=HoldDQNAgent((30,5))
        seed_everything(42);b=HoldDQNAgent((30,5))
        for k,v in a.policy_net.state_dict().items():self.assertTrue(torch.equal(v,b.policy_net.state_dict()[k]))

    def fixture(self):
        f=frame(65);f.index=pd.bdate_range('2010-11-15',periods=65)
        prefix=f.loc[:'2010-12-31'];dates=f.index[f.index.year==2011]
        snap=FoldScaler().fit(prefix[['signal']],prefix.index[0],prefix.index[-1],fold=0,run_id='synthetic').snapshot()
        c=dict(outer_fold='0',outer_train_end=str(dates[-1].date()),oof_prediction_start=str(dates[0].date()),oof_prediction_end=str(dates[-2].date()),oof_execution_start=str(dates[1].date()),oof_execution_end=str(dates[-1].date()))
        s=dict(physical_fit_key='a'*64,expert='DQN_V3',seed=42,lambda_change=.001,prefix_start=str(prefix.index[0].date()),prefix_end=str(prefix.index[-1].date()),source=None,scaler=snap,consumers=[c])
        m=dict(specs={'a'*64:s},git_sha='c'*40,dataset_manifest_hash='b'*64,expert_config=asdict(ExpertConfig(episodes=100)),method={'synthetic':True},features=['signal'])
        return f,s,m

    def test_prefix_scaler_excludes_future(self):
        f,s,m=self.fixture();a=o.prefix_frame(f,s,['signal']);f.loc[f.index>s['prefix_end'],'signal']=1e9;b=o.prefix_frame(f,s,['signal'])
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(str(a.index[-1].date()),s['prefix_end'])

    def test_future_fit_scaler_rejected(self):
        f,s,m=self.fixture();s['scaler']=FoldScaler().fit(f[['signal']],f.index[0],f.index[-1],fold=0,run_id='bad').snapshot()
        with self.assertRaisesRegex(ValueError,'scaler'):o.prefix_frame(f,s,['signal'])

    def log(self):
        f,s,m=self.fixture();dates=f.index[f.index.year==2011]
        log=pd.DataFrame(dict(date=dates[1:],prediction_date=dates[:-1],decision_cutoff=dates[:-1],expert_train_end=s['prefix_end'],executed_weights=[[0.,0.,0.]]*(len(dates)-1),checkpoint_hash='d'*64,physical_fit_key=s['physical_fit_key'],seed=42,dataset_hash=o.PANEL_HASH,**{'lambda':.001}))
        return log,s,m

    def test_strict_oof_positive_gap(self):
        log,s,m=self.log();self.assertGreater(o.validate_predictions(log,s,m),0)

    def test_equal_training_prediction_date_rejected(self):
        log,s,m=self.log();log.loc[0,'prediction_date']=pd.Timestamp(s['prefix_end'])
        with self.assertRaisesRegex(ValueError,'In-sample'):o.validate_predictions(log,s,m)

    def test_missing_prediction_provenance_rejected(self):
        log,s,m=self.log()
        with self.assertRaisesRegex(ValueError,'provenance'):o.validate_predictions(log.drop(columns='checkpoint_hash'),s,m)

    def test_prediction_lambda_mismatch(self):
        log,s,m=self.log();log['lambda']=.0005
        with self.assertRaisesRegex(ValueError,'lambda'):o.validate_predictions(log,s,m)

    def test_prediction_2025_rejected(self):
        log,s,m=self.log();log['date']=pd.Timestamp('2025-01-02')
        with self.assertRaises(PermissionError):o.validate_predictions(log,s,m)

    def test_artifact_isolation(self):
        with self.assertRaises(ValueError):o.isolated('artifacts/upgrade_v1/gen3_hold_dqn/new')

    def test_final_hash_mutation_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'checkpoint.pt';p.write_bytes(b'original');records=[{'path':tmp,'checkpoint_hash':o.sha256(p)}];o.check_final(records);p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'mutated'):o.check_final(records)

    def test_no_gate_or_performance_api(self):
        from scripts import run_gen4_oof
        for module in (o,run_gen4_oof):
            source=inspect.getsource(module)
            for prohibited in ('ledger_metrics(', 'fit_gate(', 'evaluate_gate(', 'paired_bootstrap(', 'allow_lockbox=True'):
                self.assertNotIn(prohibited,source)
        with self.assertRaises(ValueError):run_gen4_oof.worker(('gate','x'))

    def registry_fixture(self,tmp):
        f,s,m=self.fixture();return s,m,o.fold_for(s),{'purpose':o.PURPOSE,'lambda_change':.001}

    def test_registry_reuse_and_config_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(o,'ROOT',Path(tmp)),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit):
            s,m,fold,cfg=self.registry_fixture(tmp);p=Path(tmp)/'fit'
            found,run=o.begin(p,'DQN_V3_PRIMARY',cfg,fold,42,m);run.complete()
            found,other=o.begin(p,'DQN_V3_PRIMARY',cfg,fold,42,m);self.assertEqual(found,run.path);self.assertIsNone(other)
            with self.assertRaises(ValueError):o.begin(p,'DQN_V3_PRIMARY',dict(cfg,lambda_change=.0005),fold,42,m)

    def test_dead_attempt_preserved_and_technical_retry(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(o,'ROOT',Path(tmp)),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit):
            s,m,fold,cfg=self.registry_fixture(tmp);p=Path(tmp)/'fit';_,old=o.begin(p,'DQN_V3_PRIMARY',cfg,fold,42,m);old.write_json('partial.json',{'epoch':2});h=o.sha256(old.path/'partial.json')
            with patch.object(o.prior,'alive',return_value=False):_,new=o.begin(p,'DQN_V3_PRIMARY',cfg,fold,42,m)
            self.assertNotEqual(old.path,new.path);self.assertEqual(o.sha256(old.path/'partial.json'),h)
            self.assertEqual(RunRegistry.verify(old.path)['status'],'FAILED');self.assertEqual(o.read(old.path/'failure.json')['RERUN_AUTHORIZED'],'YES')
            self.assertEqual(o.read(new.path/'replacement.json')['RETRAINS_DUE_TO_PERFORMANCE'],0)

    def test_live_owner_not_restarted(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(o,'ROOT',Path(tmp)),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit):
            s,m,fold,cfg=self.registry_fixture(tmp);p=Path(tmp)/'fit';o.begin(p,'DQN_V3_PRIMARY',cfg,fold,42,m)
            with self.assertRaisesRegex(RuntimeError,'alive'):o.begin(p,'DQN_V3_PRIMARY',cfg,fold,42,m)

    def test_duplicate_complete_rejected(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(o,'ROOT',Path(tmp)),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit):
            s,m,fold,cfg=self.registry_fixture(tmp);p=Path(tmp)/'fit'
            for _ in range(2):RunRegistry(p,model='DQN_V3_PRIMARY',config=cfg,fold=fold,seed=42,dataset_manifest_hash=m['dataset_manifest_hash']).complete()
            with self.assertRaisesRegex(ValueError,'Duplicate'):o.complete(p)

    def test_os_lock_prevents_second_creator(self):
        with tempfile.TemporaryDirectory() as tmp:
            with o.file_lock(Path(tmp)/'lock'):
                with self.assertRaises(OSError):
                    with o.file_lock(Path(tmp)/'lock'):pass

    def test_synthetic_fit_predict_resume_without_metrics(self):
        f,s,m=self.fixture();pk=s['physical_fit_key']
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);manifest=root/'manifest';manifest.write_text('synthetic')
            for p in (patch.object(o,'ROOT',root),patch.object(o,'MANIFEST',manifest),patch.object(o,'frozen',return_value=m),patch.object(o,'inputs',return_value=(f,[],{})),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit),patch('training.v1.experts.ledger_metrics',side_effect=AssertionError('Performance forbidden'))):stack.enter_context(p)
            path=Path(o.train(pk));self.assertEqual(RunRegistry.verify(path)['status'],'COMPLETE');h=o.sha256(path/'checkpoint.pt')
            self.assertEqual(o.train(pk),str(path));self.assertEqual(o.sha256(path/'checkpoint.pt'),h)
            prediction=Path(o.predict(pk));self.assertEqual(o.predict(pk),str(prediction));log=pd.read_csv(prediction/'predictions.csv')
            self.assertGreater(o.validate_predictions(log,s,m),0);self.assertFalse((prediction/'metrics.json').exists())
            self.assertEqual(o.read(path/'training.json')['provenance']['candidate_eligible'],False)


if __name__=='__main__':unittest.main()
