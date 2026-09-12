import unittest
import tempfile
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import pandas as pd
from scripts.run_v1_metagate import materialize_predictions
from training.v1.metagate_pipeline import prediction, completed
from training.v1.registry import RunRegistry


class PredictionMaterializationTests(unittest.TestCase):
    def test_materialize_then_concurrent_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def create(prefix,year,seed,model):
                key=root/'expert_streams'/f'{model}_prefix{prefix}_predict{year}_seed{seed}'
                fold=dict(fold_id=prefix,train_end='2019-12-31',validation_end='2019-12-31',test_start='2021-01-01',test_end='2021-12-31')
                with patch('training.v1.registry.subprocess.check_output',side_effect=['a'*40,'']):
                    run=RunRegistry(key,model=model,config={'fixture':True},dataset_manifest_hash='b'*64,fold=fold,seed=seed)
                run.write_csv('trades.csv',pd.DataFrame({'date':['2021-01-04'],'net_return':[0.0]}))
                run.complete()
                return None,str(run.path)
            fold={'train_end':'2019-12-31','test_start':'2021-01-04'}
            with patch('scripts.run_v1_metagate.SEEDS',[101]),patch('scripts.run_v1_metagate.prediction',side_effect=create) as creator:
                materialize_predictions(fold,'test')
                self.assertEqual(creator.call_count,2)
            barrier=threading.Barrier(2)
            def read():
                barrier.wait(timeout=10)
                return prediction(2019,2021,101,'DQN',root=root)
            with patch('training.v1.metagate_pipeline.prefix_expert',side_effect=AssertionError('Must not retrain')):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results=list(pool.map(lambda _:read(),range(2)))
                sequential=prediction(2019,2021,101,'DQN',root=root)
            self.assertEqual(results[0][1],results[1][1])
            self.assertEqual(results[0][1],sequential[1])
            pd.testing.assert_frame_equal(results[0][0],results[1][0])
            key=root/'expert_streams/DQN_prefix2019_predict2021_seed101'
            self.assertEqual(len(list(key.glob('*/completion.json'))),1)
            self.assertEqual(len(list(key.glob('*/run.json'))),1)
            self.assertEqual(str(completed(key)),sequential[1])
            self.assertEqual(RunRegistry.verify(results[0][1]),RunRegistry.verify(results[1][1]))

    def test_lockbox_rejected_before_prediction(self):
        with patch('scripts.run_v1_metagate.prediction') as call:
            with self.assertRaises(ValueError):
                materialize_predictions({'train_end':'2023-12-31','test_start':'2025-01-01'},'test')
            call.assert_not_called()
