import random
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from training.v1.registry import RunRegistry
from training.v1.seeds import seed_everything,seed_list
from training.v1.statistics import aggregate_metrics,paired_bootstrap
from training.v1.environment import CausalPortfolioEnv
from training.v1.accounting import ledger_metrics
from .helpers import frame


class RegistryTests(unittest.TestCase):
    def test_L_provenance_and_immutability(self):
        with tempfile.TemporaryDirectory() as root, patch('training.v1.registry.subprocess.check_output',side_effect=lambda args,**kw:'a'*40 if args[1]=='rev-parse' else ''):
            kwargs=dict(model='Test',config={'fee':.001},dataset_manifest_hash='b'*64,
                        fold=dict(fold_id=0,train_end='2020-01-01',validation_end='2020-02-01',test_start='2020-02-02',test_end='2020-03-01'),seed=42,run_id='test')
            r=RunRegistry(root,**kwargs)
            r.write_json('metrics.json',{'value':1.2345678901234567});r.complete()
            meta=r.verify(r.path)
            self.assertEqual(meta['status'],'COMPLETE')
            for key in ['git_sha','config','config_hash','dataset_manifest_hash','fold','seed','protocol_version','cost_mode','result_paths']:
                self.assertIn(key,meta)
            with self.assertRaises(FileExistsError):r.write_json('new.json',{})
            with self.assertRaises(FileExistsError):RunRegistry(root,**kwargs)

    def test_seeds_repeat_environment_action_and_dataloader(self):
        d=frame();e=CausalPortfolioEnv(d,score_start=d.index[40],score_end=d.index[50])
        def draw():
            dl=seed_everything(42,e)
            batches=list(torch.utils.data.DataLoader(torch.arange(12),batch_size=3,shuffle=True,**dl))
            return random.random(),np.random.rand(),torch.rand(1).item(),e.action_space.sample(),torch.cat(batches).tolist()
        self.assertEqual(draw(),draw())
        self.assertEqual(seed_list([42,43]),[42,43])
        with self.assertRaises(ValueError):seed_list([42,42])


class StatisticsTests(unittest.TestCase):
    def test_paired_identity_mismatch_and_aggregate(self):
        d=frame();e=CausalPortfolioEnv(d,score_start=d.index[40],score_end=d.index[80]);e.reset()
        while not e.done:e.step([.3,.2,.2])
        log=pd.DataFrame(e.rows)
        meta=dict(dataset_manifest_hash='a'*64,protocol_version='v1_causal',cost_mode='L1',
                  test_start=log.date.iloc[0],test_end=log.date.iloc[-1])
        left={(0,42):(log,meta)}
        result=paired_bootstrap(left,left,samples=20,block_length=5)
        np.testing.assert_array_equal(result[['delta','ci_low','ci_high']],0)
        altered=log.copy();altered.loc[0,'date']='2000-01-01'
        with self.assertRaises(ValueError):paired_bootstrap(left,{(0,42):(altered,meta)},samples=20)
        records=pd.DataFrame([dict(model='A',fold=f,seed=s,**ledger_metrics(log)) for f in [0,1] for s in [42,43]])
        summary=aggregate_metrics(records,samples=20)
        self.assertEqual(len(summary),8)
        self.assertTrue(summary.ci_informative.all())
        with self.assertRaises(ValueError):aggregate_metrics(pd.concat([records,records]),samples=20)
