"""Historical source probes and future perturbations, with no research training."""
import ast
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from scripts.run_meta_ensemble import _adaptive_options_weight, _rolling_score
from training.data import train_test_scale
from training.v1.environment import CausalPortfolioEnv
from agents.dqn_agent import DQNAgent
from agents.ac_agent import ACAgent
from .helpers import frame


def extracted_function(path, name, namespace):
    """Load a pure source function without executing download/import side effects."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), namespace)
    return namespace[name]


class ManuscriptAuditTests(unittest.TestCase):
    def test_outer_beta_excludes_current_future_and_old_returns(self):
        rng = np.random.default_rng(11)
        r = pd.DataFrame(rng.normal(0, .01, (90, 2)), columns=['Baseline', 'Options'])
        t = pd.DataFrame(rng.uniform(0, .2, (90, 2)), columns=r.columns)
        changed_r, changed_t = r.copy(), t.copy()
        changed_r.iloc[50:] = 100
        changed_t.iloc[50:] = 100
        for i in range(51):
            args = (i, 20, 1., 0., .15)
            self.assertEqual(_adaptive_options_weight(r, t, *args),
                             _adaptive_options_weight(changed_r, changed_t, *args))
        changed_r, changed_t = r.copy(), t.copy()
        changed_r.iloc[:30] = -100
        changed_t.iloc[:30] = 100
        self.assertEqual(_rolling_score(r, t, 50, 'Options', 20),
                         _rolling_score(changed_r, changed_t, 50, 'Options', 20))

    def test_outer_beta_exact_formula_and_warmup(self):
        r = pd.DataFrame({'Baseline': [-.01, .02, -.03, .015, .008, -.001],
                          'Options': [.002, -.004, .001, -.008, -.001, .003]})
        t = pd.DataFrame(.1, index=r.index, columns=r.columns)
        for i in range(5):
            self.assertEqual(_rolling_score(r, t, i, 'Options', 20), 0.)
            self.assertEqual(_adaptive_options_weight(r, t, i, 20, 1., 0., .15), .15)
        scores = []
        for name in r:
            v = r[name].iloc[:5].to_numpy()
            equity = np.cumprod(1 + v)
            expected = np.sqrt(252)*v.mean()/(v.std()+1e-8)
            expected -= 1.5*abs(np.min(equity/np.maximum.accumulate(equity)-1)) + .35*.1
            self.assertAlmostEqual(_rolling_score(r, t, 5, name, 20), expected)
            scores.append(expected)
        probabilities = np.exp(scores-np.max(scores))
        self.assertAlmostEqual(_adaptive_options_weight(r, t, 5, 20, 1., 0., .15),
                               np.clip(probabilities[1]/probabilities.sum(), 0, .15))

    def test_historical_scaler_exposes_validation_contamination(self):
        f = pd.DataFrame({'x': np.arange(100, dtype=float)})
        f.attrs['feature_cols'] = ['x']
        a, _, scaler = train_test_scale(f, 80)
        changed = f.copy(); changed.iloc[68:80] = 999
        b, _, _ = train_test_scale(changed, 80)
        self.assertEqual(scaler.mean_[0], 39.5)
        self.assertFalse(np.array_equal(a.iloc[:68].to_numpy(), b.iloc[:68].to_numpy()))

    def test_historical_backfill_has_future_dependency(self):
        fn = extracted_function('utils/data_loader.py', '_vix_or_realized_proxy', {'np': np})
        x = pd.DataFrame({'Close': 100 + np.arange(100, dtype=float)})
        a = fn(pd.DataFrame(), x)
        x.loc[20, 'Close'] *= 2
        b = fn(pd.DataFrame(), x)
        self.assertNotEqual(a.iloc[0], b.iloc[0])

    def test_historical_technical_features_are_prefix_invariant(self):
        fn = extracted_function('utils/data_loader.py', 'calculate_technical_indicators',
                                {'np': np, 'pd': pd})
        rng = np.random.default_rng(11)
        close = 100*np.exp(np.cumsum(rng.normal(0, .01, 150)))
        bars = pd.DataFrame(dict(Open=close*.99, High=close*1.02, Low=close*.98,
                                 Close=close, Volume=1000., VIX=20.))
        changed = bars.copy(); changed.iloc[100:] *= 3
        pd.testing.assert_frame_equal(fn(bars).iloc[:100], fn(changed).iloc[:100])

    def test_neural_actions_and_account_state_are_prefix_invariant(self):
        # Fixed random weights isolate inference causality, not training quality.
        original = frame(140)
        changed = original.copy(); changed.iloc[100:] *= 2
        for model in ['DQN', 'AC']:
            torch.manual_seed(11)
            def env(data):
                return CausalPortfolioEnv(data, score_start=data.index[40], score_end=data.index[120])
            a, b = env(original), env(changed)
            kwargs = dict(state_dim=a.observation_space.shape, action_dim=a.action_space.n)
            agent = DQNAgent(**kwargs) if model == 'DQN' else ACAgent(**kwargs)
            agent.epsilon = 0
            s1, s2 = a.reset(), b.reset()
            while a.current_step < 99:
                np.testing.assert_array_equal(s1, s2)
                with torch.no_grad():
                    x = agent.act(s1) if model == 'DQN' else agent.act(s1, deterministic=True)[0]
                    y = agent.act(s2) if model == 'DQN' else agent.act(s2, deterministic=True)[0]
                self.assertEqual(x, y)
                s1, _, _, _ = a.step(x)
                s2, _, _, _ = b.step(y)
                np.testing.assert_array_equal(a.weights, b.weights)


if __name__ == '__main__':
    unittest.main()
