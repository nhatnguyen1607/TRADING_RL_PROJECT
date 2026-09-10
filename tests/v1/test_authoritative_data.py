import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
import hashlib
import json
import pandas as pd
import numpy as np
from training.v1.acquisition import request_spec,fetch
from training.v1.lockbox import guard_dates
from training.v1.data import FoldScaler
from training.v1.environment import CausalPortfolioEnv
from training.v1.accounting import ledger_metrics
from .helpers import frame
from training.v1.panels import adjusted_bars,construct_panel,parquet_bytes,save_panel,load_panel,load_active_panel,align_context,align_h10,year_folds


class AcquisitionTests(unittest.TestCase):
    def test_raw_bytes_receipt_and_no_overwrite(self):
        body=b'observation_date,DGS2\n2020-01-02,1.2\n'
        response=Mock(content=body,status_code=200,headers={'ETag':'fixture'},url='https://fred.stlouisfed.org/graph/fredgraph.csv',is_redirect=False)
        response.raise_for_status.return_value=None
        with tempfile.TemporaryDirectory() as root,patch('training.v1.acquisition.requests.get',return_value=response) as get:
            result=fetch('fred','DGS2','2020-01-01','2020-02-01',root)
            self.assertEqual(Path(result['raw_path']).read_bytes(),body)
            self.assertEqual(result['sha256'],hashlib.sha256(body).hexdigest())
            self.assertEqual(result['etag'],'fixture')
            with self.assertRaises(FileExistsError):fetch('fred','DGS2','2020-01-01','2020-02-01',root)
            self.assertEqual(get.call_count,1)

    def test_explicit_dates_and_allowlist(self):
        a=request_spec('yahoo','SPY','2015-01-01','2026-01-01')
        self.assertEqual(a,request_spec('yahoo','SPY','2015-01-01','2026-01-01'))
        self.assertEqual(a[1]['period2'],1767225600)
        with self.assertRaises(ValueError):request_spec('other','SPY','2015','2026')
        with self.assertRaises(ValueError):request_spec('fred','DXY','2015','2026')
        with self.assertRaises(ValueError):request_spec('yahoo','SPY','2026','2015')


class LockboxTests(unittest.TestCase):
    def test_guard_and_fitting(self):
        with self.assertRaises(PermissionError):guard_dates(['2025-01-02'])
        guard_dates(['2025-01-02'],allow_lockbox=True)
        with self.assertRaises(PermissionError):guard_dates(['2025-01-02'],allow_lockbox=True,fitting=True)
        with self.assertRaises(ValueError):guard_dates(['2026-01-02'],allow_lockbox=True)
        d=frame();d.index=pd.bdate_range('2025-01-02',periods=len(d))
        with self.assertRaises(PermissionError):CausalPortfolioEnv(d,score_start=d.index[40],score_end=d.index[50])
        with self.assertRaises(PermissionError):FoldScaler().fit(d[['signal']],d.index[0],d.index[50],fold=0,run_id='test')
        # Guard runs before any metric computation; no real lockbox values used.
        with self.assertRaises(PermissionError):ledger_metrics(pd.DataFrame({'date':['2025-01-02']}))


def source_fixture():
    dates=pd.bdate_range('2020-01-02',periods=170)
    rng=np.random.default_rng(17);frames={}
    for symbol in ['SPY','SH','TLT','HYG','LQD','EMB']:
        close=pd.Series(100*np.exp(np.cumsum(rng.normal(0,.01,len(dates)))),index=dates)
        frames[symbol]=pd.DataFrame(dict(Open=close*.999,High=close*1.01,Low=close*.99,Close=close,
            Volume=1000.,Dividends=0.,**{'Adj Close':close*.8,'Stock Splits':0.,'Capital Gains':0.}))
    frames['VIX']=pd.DataFrame({'CLOSE':20.},index=dates)
    for symbol in ['DGS2','DGS10','DTWEXBGS']:frames[symbol]=pd.DataFrame({symbol:2.},index=dates)
    return frames


class PanelTests(unittest.TestCase):
    def test_fold_boundaries_and_active_hash_guard(self):
        # Synthetic calendar tests boundaries; the frozen plan uses real SPY sessions.
        dates=pd.bdate_range('2015-03-31','2024-12-31')
        folds=year_folds(dates)
        self.assertEqual(len(folds),5)
        for row in folds.to_dict('records'):
            self.assertLess(pd.Timestamp(row['train_end']),pd.Timestamp(row['validation_start']))
            self.assertLess(pd.Timestamp(row['validation_end']),pd.Timestamp(row['test_start']))
            self.assertLess(pd.Timestamp(row['test_end']),pd.Timestamp('2025-01-01'))
        with self.assertRaises(PermissionError):year_folds(dates.append(pd.DatetimeIndex(['2025-01-02'])))
        with tempfile.TemporaryDirectory() as root:
            panel=Path(root)/'panel.parquet';panel.write_bytes(b'changed')
            pointer=Path(root)/'active.json'
            pointer.write_text(json.dumps(dict(panel_a_status='READY',panel_path=str(panel),panel_sha256='wrong')))
            with self.assertRaisesRegex(ValueError,'panel hash mismatch'):load_active_panel(manifest=pointer)

    def test_H10_publication_not_observation_lag(self):
        dates=pd.bdate_range('2024-01-02',periods=20)
        series=pd.Series([1.,2.],index=pd.to_datetime(['2024-01-05','2024-01-12']),name='DTWEXBGS')
        aligned=align_h10(series,dates)
        self.assertTrue(pd.isna(aligned.loc['2024-01-08','DTWEXBGS']))
        self.assertEqual(aligned.loc['2024-01-09','DTWEXBGS'],1.)
        # MLK Monday holiday -> Tuesday release -> Wednesday usable session.
        self.assertEqual(aligned.loc['2024-01-16','DTWEXBGS'],1.)
        self.assertEqual(aligned.loc['2024-01-17','DTWEXBGS'],2.)

    def test_adjustment_and_no_synthetic_prices(self):
        f=source_fixture()['SPY'];original=f.copy(deep=True)
        adjusted,factor=adjusted_bars(f)
        np.testing.assert_allclose(adjusted.Open,f.Open*.8)
        np.testing.assert_allclose(adjusted.Volume,f.Volume)
        pd.testing.assert_frame_equal(f,original)
        with self.assertRaises(ValueError):adjusted_bars(f.drop(columns='Open'))
        invalid=f.copy();invalid.iloc[0,0]=0
        with self.assertRaises(ValueError):adjusted_bars(invalid)

    def test_deterministic_build_and_future_invariance(self):
        frames=source_fixture();panel,_,_=construct_panel(frames)
        repeated,_,_=construct_panel(frames)
        self.assertEqual(parquet_bytes(panel),parquet_bytes(repeated))
        changed={k:v.copy() for k,v in frames.items()}
        for v in changed.values():v.iloc[140:]*=2
        future,_,_=construct_panel(changed)
        cutoff=frames['SPY'].index[139]
        pd.testing.assert_frame_equal(panel.loc[:cutoff],future.loc[:cutoff])
        self.assertFalse(panel.attrs['options_enabled'])
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'panel.parquet'
            digest=save_panel(panel,path);self.assertEqual(digest,save_panel(panel,path))
            with self.assertRaises(FileExistsError):save_panel(future,path)
            pd.testing.assert_frame_equal(load_panel(path),panel,check_freq=False)

    def test_availability_missing_and_lockbox_loader(self):
        dates=pd.bdate_range('2020-01-02',periods=20)
        series=pd.Series([np.nan,3.],index=dates[:2],name='DGS2')
        result=align_context(series,dates)
        self.assertTrue(result.DGS2.iloc[:2].isna().all())
        self.assertEqual(result.DGS2.iloc[2],3.)
        self.assertTrue(pd.isna(result.DGS2.iloc[-1]))
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'panel.parquet'
            save_panel(pd.DataFrame({'fixture':[1.,2.]},index=pd.to_datetime(['2024-12-31','2025-01-02'])),path)
            self.assertEqual(len(load_panel(path)),1)
            with self.assertRaises(PermissionError):load_panel(path,start='2025-01-02')
            self.assertEqual(len(load_panel(path,allow_lockbox=True)),2)
