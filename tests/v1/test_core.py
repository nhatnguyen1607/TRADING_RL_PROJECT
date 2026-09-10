import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from training.v1.data import FoldScaler, AvailabilityRule, align_available, technical_features
from training.v1.accounting import transition, ledger_metrics
from training.v1.environment import CausalPortfolioEnv, make_environment
from .helpers import frame


class UnitTests(unittest.TestCase):
    def test_artifact_idempotence_preserves_exact_newlines(self):
        from training.v1.local_data import write_once
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'manifest.md'
            write_once(path,'heading\nrow\r\n');write_once(path,'heading\nrow\r\n')
            self.assertEqual(path.read_bytes(),b'heading\nrow\r\n')
            with self.assertRaises(FileExistsError):write_once(path,'changed\n')

    def test_invalid_prices_and_targets(self):
        f = frame(); f.iloc[20,0] = np.nan
        with self.assertRaises(ValueError):
            CausalPortfolioEnv(f, score_start=f.index[30], score_end=f.index[50])
        with self.assertRaises(ValueError):
            transition(100, [0], [1.1], [0], .001)

    def test_explicit_legacy(self):
        self.assertEqual(type(make_environment(frame(), protocol_version="legacy")).__name__, "MultiAssetTradingEnv")


class AcceptanceTests(unittest.TestCase):
    def test_A_scaler_boundary(self):
        f=frame()[["signal"]]; s=FoldScaler().fit(f, f.index[0], f.index[59], fold=0, run_id="test")
        changed=f.copy(); changed.iloc[60:]=1e9
        other=FoldScaler().fit(changed, f.index[0], f.index[59], fold=0, run_id="test")
        np.testing.assert_array_equal(s.scaler.mean_, other.scaler.mean_)
        self.assertEqual(s.metadata["fit_row_count"],60)
        self.assertEqual(s.metadata["fit_end"],str(f.index[59]))

    def test_B_technical_and_state_perturbation(self):
        f=frame(120); close=f.Close_SPY
        bars=pd.DataFrame(dict(Open=close, High=close*1.01, Low=close*.99, Close=close, Volume=100.),index=f.index)
        changed=bars.copy(); changed.iloc[90:]*=2
        pd.testing.assert_frame_equal(technical_features(bars).iloc[:90],technical_features(changed).iloc[:90])
        e=CausalPortfolioEnv(f,score_start=f.index[40],score_end=f.index[90]); f2=f.copy();f2.iloc[80:]*=2
        e2=CausalPortfolioEnv(f2,score_start=f.index[40],score_end=f.index[90])
        np.testing.assert_array_equal(e.reset(),e2.reset())

    def test_C_future_options(self):
        dates=frame().index; events=pd.DataFrame(dict(observation_date=dates,value=np.arange(len(dates))))
        rule=AvailabilityRule(); first=align_available(events,dates,dates,rule,["value"])
        events.loc[50:,"value"]=999
        second=align_available(events,dates,dates,rule,["value"])
        pd.testing.assert_frame_equal(first.iloc[:50],second.iloc[:50])

    def test_B_future_macro_vix_availability_fixture(self):
        dates=frame().index
        for name in ['VIX','yield','DXY']:
            events=pd.DataFrame({'observation_date':dates,name:np.arange(len(dates),dtype=float)})
            earlier=align_available(events,dates,dates,AvailabilityRule(),[name])
            events.loc[50:,name]=-12345
            later=align_available(events,dates,dates,AvailabilityRule(),[name])
            pd.testing.assert_frame_equal(earlier.iloc[:50],later.iloc[:50])

    def test_D_no_backfill(self):
        dates=frame().index; e=pd.DataFrame(dict(observation_date=[dates[10]],value=[9]))
        result=align_available(e,dates,dates,AvailabilityRule(),["value"])
        self.assertTrue(result.value.iloc[:11].isna().all())
        self.assertEqual(result.value.iloc[11],9)
        self.assertTrue(pd.isna(result.value.iloc[-1]))

    def test_F_delayed_execution(self):
        f=frame(8)
        f["Close_SPY"]=[100,100,100,110,99,108.9,108.9,108.9]
        env=CausalPortfolioEnv(f,score_start=f.index[3],score_end=f.index[6],window_size=2,max_weight_delta=1)
        _,_,_,a=env.step([.7,0,0])
        self.assertEqual(a["gross_return"],0) # cash held over100->110
        _,_,_,b=env.step([0,0,0])
        self.assertAlmostEqual(b["gross_return"],-.07,places=7) # old target earns110->99
        self.assertEqual(b["execution_date"],str(f.index[4]))
        self.assertLess(pd.Timestamp(b["decision_cutoff"]),pd.Timestamp(b["return_end"]))

    def test_K_availability(self):
        d=frame().index; e=pd.DataFrame(dict(observation_date=[d[1]],available_at=[d[10]],value=[42]))
        aligned=align_available(e,d,d,AvailabilityRule(publication_verified=True),["value"])
        self.assertTrue(aligned.value.iloc[:10].isna().all())
        with self.assertRaises(ValueError):
            align_available(e,d,d,AvailabilityRule(publication_sensitive=True),["value"])


class AccountingTests(unittest.TestCase):
    def test_H_canonical(self):
        row=transition(100,[1],[0],[.1],.01)
        self.assertAlmostEqual(row["net_return"],.089)
        self.assertAlmostEqual(row["cost_dollars"],1.1)
        f=frame();env=CausalPortfolioEnv(f,score_start=f.index[30],score_end=f.index[50])
        while not env.done:env.step([.3,.2,.2])
        log=pd.DataFrame(env.rows); m=ledger_metrics(log)
        self.assertAlmostEqual(10000*np.prod(1+log.net_return),m["final_wealth"])
        self.assertGreater(log.cost_dollars.iloc[0],0)
        self.assertTrue(log.terminal_order_cancelled.iloc[-1])
        self.assertEqual(log.turnover.iloc[-1],0)
        invalid=log.copy();invalid.loc[0,'cost_dollars']+=1
        with self.assertRaises(ValueError):ledger_metrics(invalid)


if __name__ == "__main__": unittest.main()
