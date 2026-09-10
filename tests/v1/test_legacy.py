"""Read historical inputs; replay outputs go only into new ignored validation dirs."""
import json
from pathlib import Path
import unittest
import uuid
import numpy as np
import pandas as pd
from training.ensemble import run_offline_ensemble
from scripts.run_meta_ensemble import run_meta_ensemble


class LegacyRegressionTests(unittest.TestCase):
    def test_legacy_fixed_options_meta(self):
        root=Path('artifacts/upgrade_v1/validation')/('legacy_'+uuid.uuid4().hex)
        root.mkdir(parents=True,exist_ok=False)
        fixed,_=run_offline_ensemble(results_dir=str(root/'fixed'))
        options,_=run_offline_ensemble(results_dir=str(root/'options'),strategy='adaptive_blend',
            expert_paths={'DQN_BASE':'results/options_current/DQN_trade_log.csv',
                          'AC_BASE':'results/options_current/AC_trade_log.csv'},max_weight_delta=.05)
        # Historical Meta consumed rounded logged portfolios, not in-memory full precision.
        meta,_=run_meta_ensemble(str(root/'fixed/ENSEMBLE_trade_log.csv'),
             str(root/'options/ENSEMBLE_trade_log.csv'),str(root/'meta'),
             min_options_weight=0,max_options_weight=.15,max_weight_delta=.05)
        reference={'fixed':('results/ensemble_current/ENSEMBLE_trade_log.csv',fixed),
                   'options':('results/options_ensemble_current/ENSEMBLE_trade_log.csv',options),
                   'meta':('results/meta_ensemble_current/META_ENSEMBLE_trade_log.csv',meta)}
        errors={}
        for name,(path,new) in reference.items():
            old=pd.read_csv(path)
            self.assertEqual(list(old.Date),list(new.Date))
            errors[name]={}
            for col in ['Net_Worth','Portfolio_Return','Turnover']:
                error=float(np.max(np.abs(old[col]-new[col])))
                errors[name][col]=error
                self.assertLessEqual(error,1e-8 if col=='Net_Worth' else 1e-12)
        (root/'REGRESSION.json').write_text(json.dumps(dict(verdict='PASS',errors=errors),indent=2),encoding='utf-8')
