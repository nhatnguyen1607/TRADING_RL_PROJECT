"""Next-session-close adapter reusing legacy templates and smoothing, not its clock."""
import numpy as np
import pandas as pd
from envs.trading_env import MultiAssetTradingEnv
from .accounting import transition
from .data import validate_index
from .lockbox import guard_dates


class CausalPortfolioEnv(MultiAssetTradingEnv):
    protocol_version = "v1_causal"

    def __init__(self, frame, *, score_start, score_end, window_size=30, seed=42,
                 max_total_allocation=.70, max_weight_delta=.08, transaction_cost=.001,
                 run_id="unregistered", fold=0, allow_lockbox=False, cache_arrays=False):
        self._feature_array = None
        self._price_array = None
        self.dates = validate_index(frame.index)
        guard_dates(self.dates,allow_lockbox=allow_lockbox)
        self.allow_lockbox=allow_lockbox
        self.score_start, self.score_end = pd.Timestamp(score_start), pd.Timestamp(score_end)
        if self.score_start not in self.dates or self.score_end not in self.dates or self.score_start > self.score_end:
            raise ValueError("Score boundaries must be observed dates")
        self.start_cutoff = self.dates.get_loc(self.score_start)-1
        self.end_index = self.dates.get_loc(self.score_end)
        if self.start_cutoff < window_size-1:
            raise ValueError("Insufficient past-only observation context")
        if not 0 < max_total_allocation <= 1 or not 0 < max_weight_delta <= 1:
            raise ValueError("Invalid allocation constraint")
        if len(frame.attrs.get("asset_cols", [])) != 3:
            raise ValueError("V1 preserves the three-asset SPY/SH/TLT template universe")
        feature_cols = frame.attrs.get("feature_cols", [])
        price_cols = frame.attrs["asset_cols"]
        if not feature_cols or not np.isfinite(frame[feature_cols+price_cols].to_numpy(float)).all():
            raise ValueError("Nonfinite state/execution data")
        if (frame[price_cols] <= 0).any().any():
            raise ValueError("Nonpositive execution price")
        self.run_id, self.fold, self.seed_value = run_id, fold, seed
        super().__init__(frame, window_size=window_size, max_total_allocation=max_total_allocation,
                         max_weight_delta=max_weight_delta, transaction_cost=transaction_cost,
                         is_discrete=True)
        self.action_space.seed(seed)
        if cache_arrays:
            self._feature_array=self.df[self.feature_cols].to_numpy(float).copy()
            self._price_array=self.df[self.asset_cols].to_numpy(float).copy()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.seed_value = seed
            self.action_space.seed(seed)
        self.current_step = self.start_cutoff
        self.net_worth = self.initial_balance
        self.max_net_worth = self.initial_balance
        self.weights = np.zeros(self.n_assets, dtype=np.float64)
        self.cash_weight = 1.0
        self.done = False
        self.trade_count = 0
        self.return_history, self.rows = [], []
        return self._get_obs()

    def _get_obs(self):
        end = self.current_step+1
        values = (self.df[self.feature_cols].iloc[end-self.window_size:end].to_numpy(float)
                  if self._feature_array is None else self._feature_array[end-self.window_size:end])
        account = np.tile(np.r_[self.cash_weight, self.weights], (self.window_size, 1))
        return np.hstack([values, account]).astype(np.float32)

    def _target_weights(self, action):
        # Deliberately bypass legacy same-row macro/price helpers.
        if np.isscalar(action):
            if int(action) != action or not 0 <= int(action) < len(self.portfolios):
                raise ValueError("Invalid template action")
            target = self.portfolios[int(action)].astype(float)
        else:
            target = np.asarray(action, dtype=float)
        if target.shape != self.weights.shape or not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Invalid target")
        if target.sum() > self.max_total_allocation+1e-7:
            raise ValueError("Target exceeds allocation cap")
        return target

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode already completed")
        cutoff, execution = self.current_step, self.current_step+1
        proposed = self._target_weights(action)
        # No new exposure with no future scored price interval; retain old holdings.
        cancelled = execution == self.end_index
        target = self.weights.copy() if cancelled else self._smooth_target_weights(proposed).astype(float)
        old = self.weights.copy()
        price = (self.df[self.asset_cols].iloc[[cutoff, execution]].to_numpy(float)
                 if self._price_array is None else self._price_array[[cutoff, execution]])
        row = transition(self.net_worth, old, target, price[1]/price[0]-1, self.transaction_cost)
        self.net_worth = row["next_value"]
        self.weights = target
        self.cash_weight = 1-float(target.sum())
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        dd = 1-self.net_worth/self.max_net_worth
        reward = float(np.clip(100*(np.log1p(row["net_return"])-.10*abs(min(row["net_return"], 0))
                                  -.005*row["turnover"]-.003*dd), -5, 5))
        self.return_history.append(row["net_return"])
        self.current_step = execution
        self.done = execution == self.end_index
        self.trade_count += int(row["turnover"] > .01)
        row.update(date=str(self.dates[execution]), decision_cutoff=str(self.dates[cutoff]),
                   execution_date=str(self.dates[execution]), return_start=str(self.dates[cutoff]),
                   return_end=str(self.dates[execution]), previous_weights=old.tolist(),
                   target_weights=proposed.tolist(), executed_weights=target.tolist(),
                   terminal_order_cancelled=cancelled, reward=reward, protocol_version=self.protocol_version,
                   run_id=self.run_id, fold=self.fold, seed=self.seed_value)
        self.rows.append(row)
        info = dict(row, net_worth=self.net_worth, portfolio_return=row["net_return"],
                    weights=target.copy(), allocation=float(target.sum()), cash_weight=self.cash_weight,
                    target_allocation=float(target.sum()), trade_count=self.trade_count)
        return self._get_obs(), reward, self.done, info


def make_environment(frame, *, protocol_version="v1_causal", **kwargs):
    if protocol_version == "v1_causal":
        return CausalPortfolioEnv(frame, **kwargs)
    if protocol_version == "legacy":
        return MultiAssetTradingEnv(frame, **kwargs)
    raise ValueError("Unknown protocol version")
