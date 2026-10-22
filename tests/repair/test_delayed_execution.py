import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from tests.repair.test_options_sf_e2e import fixture,agents
from training.repair import delayed_execution as d


class DelayedTests(unittest.TestCase):
    def test_future_fill_price_changes_pnl_not_current_signal(self):
        f,t,fold=fixture();g=f.copy();g.attrs=f.attrs.copy();fill=f.index[45];g.loc[fill,'Close_SPY']*=1.15
        a,_=d.rollout(f,t,fold,11,agents);b,_=d.rollout(g,t,fold,11,agents)
        exposed=0
        for m in a:
            i=a[m].index[pd.to_datetime(a[m].fill_date)==fill][0]
            np.testing.assert_array_equal(a[m].target_weights.iloc[i],b[m].target_weights.iloc[i])
            self.assertNotEqual(a[m].execution_prices.iloc[i][0],b[m].execution_prices.iloc[i][0])
            if a[m].units_before.iloc[i][0]>0:
                exposed+=1
                self.assertNotEqual(a[m].next_value.iloc[i],b[m].next_value.iloc[i])
            self.assertEqual(a[m].signal_date.iloc[i],str(f.index[44]))
            self.assertEqual(a[m].fill_price_date.iloc[i],str(fill))
        self.assertGreaterEqual(exposed,2)

    def test_future_equity_and_options_features_do_not_change_signal(self):
        f,t,fold=fixture();g=f.copy();g.attrs=f.attrs.copy();g.loc[f.index[45]:,['signal',*d.t.e.d.o.OPTIONS]]=999.
        a,_=d.rollout(f,t,fold,11,agents);b,_=d.rollout(g,t,fold,11,agents)
        for m in a:
            i=a[m].index[pd.to_datetime(a[m].fill_date)==f.index[45]][0]
            np.testing.assert_array_equal(np.stack(a[m].target_weights.iloc[:i+1]),np.stack(b[m].target_weights.iloc[:i+1]))
            np.testing.assert_array_equal(a[m].next_value.iloc[:i+1],b[m].next_value.iloc[:i+1])
            if m in d.t.EXPERTS:self.assertEqual(a[m].state_sha256.iloc[i],b[m].state_sha256.iloc[i])

    def test_terminal_executable_order_fills_final_signal_stays_pending(self):
        f,t,fold=fixture();logs,pending=d.rollout(f,t,fold,44,agents)
        self.assertEqual(len(pending),7)
        for m,x in logs.items():
            d.verify(x,f);self.assertEqual(x.fill_date.iloc[-1],str(pd.Timestamp(fold['end'])))
            self.assertFalse(x.terminal_order_cancelled.iloc[-1])
        for r in pending:
            self.assertEqual(r['status'],'UNFILLED_NO_NEXT_SESSION_IN_FOLD');self.assertIsNone(r['fill_price_date']);self.assertEqual(r['fee'],0)

    def test_exact_repeat_and_no_old_log_input(self):
        f,t,fold=fixture()
        with patch('pandas.read_csv',side_effect=AssertionError('Old log read')):
            a,p=d.rollout(f,t,fold,22,agents);b,q=d.rollout(f,t,fold,22,agents)
        self.assertEqual(p,q)
        for m in a:pd.testing.assert_frame_equal(a[m],b[m],check_exact=True)

    def test_numeric_drifted_holdings(self):
        book=d.t.e.Book();book.cash=30.;book.units=np.array([7.,0.,0.])
        book.execute(np.array([.7,0.,0.]),np.array([10.,10.,10.]),np.array([11.,10.,10.]),{'terminal_order_cancelled':False})
        r=book.rows[-1];self.assertAlmostEqual(r['pretrade_equity'],107.)
        self.assertAlmostEqual(r['next_value']-100,7-r['cost_dollars'])
        self.assertAlmostEqual(r['cost_dollars'],.001*sum(abs(np.array(r['trade_dollars']))))


if __name__=='__main__':unittest.main()
