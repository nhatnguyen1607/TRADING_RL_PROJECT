import unittest
from pathlib import Path
import numpy as np
from docs.research.options_signal_audit_20261016.DIAGNOSE import labels
from docs.research.options_signal_audit_20261016.INVENTORY import closed,filesystem_path
from docs.research.options_notrade_closure_20261015.TEST_ANALYZE import fixture,AnalysisTests

class DiagnosticTests(unittest.TestCase):
    def test_regime_uses_only_completed_intervals(self):
        import pandas as pd
        x=fixture([[.5,0,0]]*3);x=pd.concat([x]*10,ignore_index=True)
        a=labels(x);y=x.copy(deep=True)
        for i in range(20,len(y)):y.at[i,'execution_prices']=[1.,1.,1.]
        b=labels(y);np.testing.assert_array_equal(a[:21],b[:21]);self.assertTrue((a[:20]=='WARMUP').all())
    def test_signal_outcome_is_after_execution(self):
        # Decision at d targets the next close; that target first earns the following interval.
        x=fixture([[.5,0,0]]*3)
        p0=np.stack(x.previous_prices);p1=np.stack(x.execution_prices)
        np.testing.assert_array_equal(p1[:-1],p0[1:])
        self.assertEqual((p1[1]/p0[1]-1)[0],.19999999999999996)
    def test_closed_payload_paths_and_extended_windows_path(self):
        self.assertTrue(closed(Path('artifacts/lockbox/results.csv')))
        self.assertTrue(closed(Path('artifacts/eval_2025/results.csv')))
        self.assertFalse(closed(Path('data/v1_external_raw/phase4_2015_2025_attempt2/yahoo/SPY/receipt.json')))
        self.assertTrue(str(filesystem_path(Path('test'))).endswith('test'))

if __name__=='__main__':unittest.main()
