import unittest
import numpy as np
import pandas as pd
from training.repair.self_financing import transition
from docs.research.options_notrade_closure_20261015.ANALYZE import marked,compare,spans

def fixture(targets):
    cash=10000.;units=np.zeros(3);rows=[];prices=[np.ones(3)*10,np.array([10.,10,10]),np.array([12.,10,10]),np.array([9.,10,10])]
    for i,target in enumerate(targets):
        cash,units,r=transition(cash,units,prices[i],prices[i+1],target)
        r['date']=str(pd.Timestamp('2020-01-02')+pd.Timedelta(days=i));rows.append(r)
    return pd.DataFrame(rows)

class AnalysisTests(unittest.TestCase):
    def test_compound_gross_is_not_terminal_plus_fees(self):
        x=fixture([[.5,0,0]]*3);z=marked(x)
        self.assertAlmostEqual(z['gross_wealth'],10000*1.1*.875,8)
        self.assertGreater(abs(z['gross_wealth']-(x.next_value.iloc[-1]+x.cost_dollars.sum())),.01)
    def test_exact_full_path_dollar_and_log_attribution(self):
        a=fixture([[.5,0,0]]*3);b=fixture([[.2,0,0]]*3);d,x,y=compare(a,b)
        self.assertAlmostEqual(d.daily_wealth_gap_increment.sum(),x['value'][-1]-y['value'][-1],8)
        self.assertAlmostEqual(d.net_log_gap.sum(),np.log(x['value'][-1]/y['value'][-1]),12)
        self.assertEqual(len(d),3)
    def test_fee_corruption_and_calendar_rejected(self):
        a=fixture([[.5,0,0]]*3);a.loc[1,'cost_dollars']=0
        with self.assertRaises(AssertionError):marked(a)
        a=fixture([[.5,0,0]]*3);b=a.copy();b.loc[0,'date']='2019-12-31'
        with self.assertRaises(ValueError):compare(a,b)
    def test_all_hold_runs_including_right_censor(self):
        self.assertEqual(spans([False,True,True,False,True]),[(1,2),(4,4)])
        self.assertEqual(spans([False,False]),[])

if __name__=='__main__':unittest.main()
