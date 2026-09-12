import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from training.v1.metagate_reporting import read_statistics,report
from training.v1.local_data import write_once
from training.v1.statistics import paired_bootstrap
from training.v1.environment import CausalPortfolioEnv
from .helpers import frame

class ReportingReproducibilityTests(unittest.TestCase):
    def test_float_cache_round_trip_and_immutable_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);old=root/'old.csv';new=root/'v2/table.csv'
            table=pd.DataFrame(dict(metric=['sharpe','max_drawdown'],delta=[.014343752410941995,-.003043587469439988],ci_low=[-.07951024029322636,-.00846361112979224]))
            data=table.to_csv(index=False,lineterminator='\n');write_once(old,data)
            for _ in range(2):
                restored=read_statistics(old)
                self.assertEqual(list(restored.metric),list(table.metric))
                write_once(new,restored.to_csv(index=False,lineterminator='\n'))
                self.assertEqual(old.read_bytes(),new.read_bytes())
            with self.assertRaises(FileExistsError):write_once(old,'changed')
            self.assertEqual(old.read_bytes(),data.encode())

    def test_paired_seed_and_order_deterministic(self):
        d=frame();env=CausalPortfolioEnv(d,score_start=d.index[40],score_end=d.index[80]);env.reset()
        while not env.done:env.step([.3,.2,.2])
        a=pd.DataFrame(env.rows)
        env.reset()
        while not env.done:env.step([.2,.3,.1])
        b=pd.DataFrame(env.rows)
        meta=dict(dataset_manifest_hash='a'*64,protocol_version='v1_causal',cost_mode='L1',test_start=a.date.iloc[0],test_end=a.date.iloc[-1])
        left={(0,42):(a,meta),(0,7):(a,meta)};right={(0,42):(b,meta),(0,7):(b,meta)}
        one=paired_bootstrap(left,right,samples=12,block_length=5)
        two=paired_bootstrap(dict(reversed(list(left.items()))),dict(reversed(list(right.items()))),samples=12,block_length=5)
        self.assertEqual(one.to_csv(index=False),two.to_csv(index=False))
        self.assertTrue((one.seed==42).all())
        future=a.copy();future['date']=pd.date_range('2025-01-01',periods=len(a))
        with self.assertRaises(PermissionError):paired_bootstrap({(0,42):(future,meta)},{(0,42):(future,meta)},samples=2,block_length=5)

    def test_old_namespace_rejected(self):
        with patch('training.v1.metagate_reporting.registration',return_value={}),patch('training.v1.metagate_reporting.inputs',return_value=(None,[],None)):
            with self.assertRaises(ValueError):report(root=Path('old'),output_root=Path('old'))

