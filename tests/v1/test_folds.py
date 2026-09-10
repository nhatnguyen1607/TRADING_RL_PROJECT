import unittest
import pandas as pd
from training.v1.folds import walk_forward,prepare_fold,partition_context,assert_fit_isolation
from training.v1.data import select_features
from .helpers import frame


class FoldTests(unittest.TestCase):
    def test_G_order_and_scaling(self):
        f=frame(500);folds=walk_forward(f.index,200,100,100)
        self.assertEqual(len(folds),2)
        self.assertEqual(folds[1].train_start,folds[0].train_start)
        self.assertGreater(folds[1].train_n,folds[0].train_n)
        for fold in folds:
            self.assertLess(fold.train_end,fold.validation_start)
            self.assertLess(fold.validation_end,fold.test_start)
            transformed,scaler=prepare_fold(f[['signal']],fold,'test')
            self.assertLessEqual(pd.Timestamp(scaler.metadata['fit_end']),fold.train_end)
            context,start,end=partition_context(f,fold,'test',30)
            self.assertLess(context.index[0],start)
            self.assertEqual(context.index[-1],end)
        with self.assertRaises(ValueError):walk_forward(f.index,200,100,100,step_n=50)

    def test_J_gate_isolation_fixture(self):
        fold=walk_forward(frame(500).index,200,100,100)[0]
        good=pd.DataFrame(dict(expert_fit_end=[fold.train_start],decision_cutoff=[fold.train_start+pd.Timedelta('10D')],
                               reward_end=[fold.train_start+pd.Timedelta('12D')]))
        assert_fit_isolation(good,fold)
        good.loc[0,'reward_end']=fold.test_end
        with self.assertRaises(ValueError):assert_fit_isolation(good,fold)

    def test_unavailable_features_fail_explicitly(self):
        f=frame()[['signal']]
        with self.assertRaises(ValueError):select_features({'market':f},'F3')

