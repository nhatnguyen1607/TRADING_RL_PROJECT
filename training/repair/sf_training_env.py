"""Fresh training adapter: same causal state/reward, self-financing execution."""
import numpy as np
import pandas as pd
from training.repair import options_assumed as o
from training.repair.self_financing import transition


class SelfFinancingEnv(o.StrictDeltaEnv):
    protocol_version = 'self_financing_train_v1'

    def reset(self, *, seed=None, options=None):
        self.cash = float(self.initial_balance)
        self.units = np.zeros(self.n_assets)
        return super().reset(seed=seed, options=options)

    def _get_obs(self):
        # Match the inference Book.account arithmetic, including float rounding.
        if hasattr(self, 'units'):
            prices = (self.df[self.asset_cols].iloc[self.current_step].to_numpy(float)
                      if self._price_array is None else self._price_array[self.current_step])
            holdings = self.units * prices
            value = float(self.cash + holdings.sum())
            self.weights = holdings/value
            self.cash_weight = self.cash/value
        return super()._get_obs()

    def step(self, action):
        if self.done:
            raise RuntimeError('Episode already completed')
        cutoff, execution = self.current_step, self.current_step + 1
        proposed = self._target_weights(action)
        # Decision uses current close account, never the next execution close.
        target = self._smooth_target_weights(proposed).astype(float)
        cancelled = execution == self.end_index
        prices = self._price_array[[cutoff, execution]]
        self.cash, self.units, row = transition(self.cash, self.units, prices[0], prices[1], target,
                                               fee=self.transaction_cost, cancel=cancelled)
        self.net_worth = row['next_value']
        self.weights = np.asarray(row['executed_weights'])
        self.cash_weight = self.cash / self.net_worth
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        dd = 1 - self.net_worth / self.max_net_worth
        reward = float(np.clip(100*(np.log1p(row['net_return'])-.10*abs(min(row['net_return'], 0))
                                   -.005*row['turnover']-.003*dd), -5, 5))
        self.return_history.append(row['net_return'])
        self.current_step = execution
        self.done = cancelled
        self.trade_count += int(row['turnover'] > .01)
        row.update(date=str(self.dates[execution]), decision_cutoff=str(self.dates[cutoff]),
                   execution_date=str(self.dates[execution]), return_start=str(self.dates[cutoff]),
                   return_end=str(self.dates[execution]), proposed_weights=proposed.tolist(),
                   reward=reward, protocol_version=self.protocol_version, run_id=self.run_id,
                   fold=self.fold, seed=self.seed_value)
        self.rows.append(row)
        return self._get_obs(), reward, self.done, dict(row, net_worth=self.net_worth)


def environment(panel, start, end, seed, run_id, model='DQN'):
    f = panel.iloc[max(0, panel.index.get_loc(pd.Timestamp(start))-30):panel.index.get_loc(pd.Timestamp(end))+1].copy()
    f.attrs = dict(feature_cols=panel.attrs['core_features']+(o.OPTIONS if model.startswith('Options') else []),
                   asset_cols=['Close_SPY', 'Close_SH', 'Close_TLT'])
    return SelfFinancingEnv(f, score_start=start, score_end=end, seed=seed, fold=0, run_id=run_id,
                           **o.ENV)
