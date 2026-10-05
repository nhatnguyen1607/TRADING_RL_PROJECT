"""Adversarial score-timing checks; explicit sensitivity to an inclusive-index bug."""
import unittest
import numpy as np
import pandas as pd
from scripts.run_meta_ensemble import _adaptive_options_weight as beta

class ScoreTimingContract(unittest.TestCase):
    def fixture(self):
        oscillation=np.tile([-.0001,.0001],30)
        r=pd.DataFrame(dict(Baseline=.001+oscillation,Options=-.001+oscillation))
        return r,pd.DataFrame(0.,index=r.index,columns=r.columns)

    def test_current_future_exclusion_detects_inclusive_mutant(self):
        r,t=self.fixture();changed=r.copy();changed.loc[30:,'Baseline']=-.9;changed.loc[30:,'Options']=.9
        for cap in [.15,.30,.50]:
            expected=beta(r,t,30,20,1.,0.,cap)
            self.assertLess(expected,.001)  # not hidden by clipping saturation
            self.assertEqual(expected,beta(changed,t,30,20,1.,0.,cap))
            inclusive_mutant=beta(changed,t,31,20,1.,0.,cap)
            self.assertGreater(inclusive_mutant,.1)  # fixture actually detects lookahead

    def test_twenty_observation_window_excludes_older_history(self):
        r,t=self.fixture();changed=r.copy();changed.iloc[:10]=[.9,-.9]
        changed_t=t.copy();changed_t.iloc[:10]=[999.,0.]
        for cap in [.15,.30,.50]:self.assertEqual(beta(r,t,30,20,1.,0.,cap),beta(changed,changed_t,30,20,1.,0.,cap))

if __name__=='__main__':unittest.main()
