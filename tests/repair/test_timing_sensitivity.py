import unittest
import numpy as np
import pandas as pd
from training.repair import timing_sensitivity as t


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.calendar=pd.DatetimeIndex(['2020-11-25','2020-11-27','2020-11-30','2020-12-01'])
        self.clock=dict(quote_session='2020-11-25',quote_time_max=str(t.wall('2020-11-25',16)),
            available_at_assumed=str(t.wall('2020-11-27',0)),decision_time=str(t.wall('2020-11-27',23,30)))

    def test_next_observed_session_and_known_age(self):
        r=t.schedule(self.calendar,pd.Timestamp('2020-11-27'),self.clock,True)
        self.assertEqual(r['decision_time'],str(t.wall('2020-11-30',9,35)))
        self.assertEqual(r['quote_age_days'],5)

    def test_future_quote_rejected(self):
        c={**self.clock,'quote_session':'2020-11-30'}
        with self.assertRaises(ValueError):t.schedule(self.calendar,pd.Timestamp('2020-11-27'),c,True)

    def test_future_delivery_rejected(self):
        c={**self.clock,'available_at_assumed':str(t.wall('2020-12-01',9,30))}
        with self.assertRaises(ValueError):t.schedule(self.calendar,pd.Timestamp('2020-11-27'),c,True)

    def test_unknown_age_rejected(self):
        c={**self.clock,'quote_session':pd.NaT}
        with self.assertRaises(ValueError):t.schedule(self.calendar,pd.Timestamp('2020-11-27'),c,True)

    def test_stale_at_decision_rejected(self):
        c={**self.clock,'quote_session':'2020-11-20','quote_time_max':str(t.wall('2020-11-20',16))}
        with self.assertRaises(ValueError):t.schedule(self.calendar,pd.Timestamp('2020-11-27'),c,True)

    def test_prefix_values_ignore_future_mutation(self):
        p=pd.DataFrame({'x':np.arange(40.)},index=pd.bdate_range('2020-01-01',periods=40))
        expected=t.frozen_values(p,['x'],p.index[30]);p.iloc[31:,0]=1e20
        np.testing.assert_array_equal(expected,t.frozen_values(p,['x'],p.index[30]))
        self.assertEqual(expected[-1,0],30)

    def test_dst_keeps_wall_clock(self):
        self.assertEqual(t.wall('2020-03-09',9,35).hour,13)
        self.assertEqual(t.wall('2020-03-06',9,35).hour,14)

    def test_no_next_session_rejected(self):
        with self.assertRaises(ValueError):t.schedule(self.calendar,self.calendar[-1],self.clock,True)


if __name__=='__main__':unittest.main()
