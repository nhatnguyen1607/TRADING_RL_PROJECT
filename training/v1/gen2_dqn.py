"""Preregistered DQN-only replay reward adapter; no research runner or lockbox opt-in."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from .lockbox import guard_dates
from .registry import RunRegistry
from .experts import fit_expert

ROOT = Path(__file__).resolve().parents[2] / 'artifacts/upgrade_v1/gen2_dqn/generation2_dqn_gap_v1'
LAMBDAS = (0.0, 0.0005, 0.001)
REGULARIZER = 'max(0,L1(raw_target-held)-L1(smoothed_target-held));terminal=0'


def validate_lambda(value):
    if value not in LAMBDAS or not np.isfinite(value):
        raise ValueError('Outside preregistered lambda set')
    return float(value)


def target_gap(held, proposed, executed, *, cancelled=False):
    arrays = [np.asarray(v, dtype=np.float64) for v in (held, proposed, executed)]
    if any(v.shape != (3,) or not np.isfinite(v).all() or (v < 0).any()
           or v.sum() > .7000001 for v in arrays):
        raise ValueError('Invalid three-asset allocation')
    w, q, u = arrays
    distance = float(np.abs(q-w).sum())
    turnover = float(np.abs(u-w).sum())
    if cancelled and not np.array_equal(w, u):
        raise ValueError('Cancelled order changed holdings')
    penalty = 0.0 if cancelled else max(0.0, distance-turnover)
    return distance, turnover, penalty


def replay_reward(base_reward, penalty, lambda_change, *, training=True):
    coefficient = validate_lambda(lambda_change)
    if not np.isfinite(base_reward) or not np.isfinite(penalty) or penalty < 0:
        raise ValueError('Invalid reward/penalty')
    # Preserve original arithmetic exactly at zero and during inference.
    if not training or coefficient == 0:
        return base_reward
    return float(base_reward - 100*coefficient*penalty)


class DQNTrainingAdapter:
    """Delegate execution unchanged; only returned replay reward is shaped.

    Canonical rows/info retain the base reward and real costs. Separate traces
    are diagnostics, not ledger cash flows. Inference uses inference_environment.
    """
    def __init__(self, env, lambda_change, *, training=True):
        if env.protocol_version != 'v1_causal' or env.allow_lockbox:
            raise ValueError('Development-only canonical environment required')
        guard_dates(env.dates, fitting=training)
        self.env = env
        self.lambda_change = validate_lambda(lambda_change)
        self.training = bool(training)
        self.shaping_rows = []
        self.episode = -1

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, **kwargs):
        self.episode += 1
        return self.env.reset(**kwargs)

    @property
    def inference_environment(self):
        return self.env

    def step(self, action):
        state, base, done, info = self.env.step(action)
        guard_dates([info['decision_cutoff'], info['date']], fitting=self.training)
        distance, turnover, penalty = target_gap(info['previous_weights'], info['target_weights'],
            info['executed_weights'], cancelled=info['terminal_order_cancelled'])
        if not np.isclose(turnover, info['turnover'], rtol=0, atol=1e-15):
            raise ValueError('Turnover accounting mismatch')
        reward = replay_reward(base, penalty, self.lambda_change, training=self.training)
        self.shaping_rows.append(dict(episode=self.episode, date=info['date'],
            desired_distance=distance, realized_turnover=turnover, target_gap=penalty,
            lambda_change=self.lambda_change, base_reward=base, replay_reward=reward,
            terminal_order_cancelled=info['terminal_order_cancelled']))
        return state, reward, done, info


def fit_dqn(train_env, fold, expert_config, lambda_change, *, progress=None):
    """Future explicit caller only; preserve the existing fixed-final-epoch learner."""
    if (expert_config.episodes, expert_config.dqn_batch_size, expert_config.dqn_train_every) != (100, 64, 4):
        raise ValueError('Research fit requires preregistered 100 epochs/batch64/update4')
    wrapped = DQNTrainingAdapter(train_env, lambda_change)
    agent, history = fit_expert(wrapped, None, fold, 'DQN', expert_config,
                               fixed_prefix=True, progress=progress)
    agent.v1_provenance.update(gen2_lambda=wrapped.lambda_change, regularizer=REGULARIZER)
    return agent, history, wrapped.shaping_rows


def create_run(key, *, fold, seed, lambda_change, dataset_manifest_hash, config):
    """Gen2-only destination and mandatory provenance; Phase5 paths are rejected."""
    coefficient = validate_lambda(lambda_change)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', key):
        raise ValueError('Unsafe Gen2 experiment key')
    bounds = [fold[k] for k in ('train_start','train_end','validation_start',
                               'validation_end','test_start','test_end')]
    guard_dates(bounds, fitting=True)
    dates = list(map(pd.Timestamp, bounds))
    if not (dates[0] <= dates[1] < dates[2] <= dates[3] < dates[4] <= dates[5]):
        raise ValueError('Invalid chronological fold')
    for name in ('dataset_hash','scaler_hash','preregistration_hash','design_hash'):
        if not re.fullmatch('[a-f0-9]{64}', config.get(name, '')):
            raise ValueError('Missing provenance: '+name)
    version = {0.0:'DQN_V1', .0005:'DQN_V2_A', .001:'DQN_V2_B'}[coefficient]
    config = dict(config, model_version=version, lambda_change=coefficient,
                  regularizer=REGULARIZER, reward_scale=100, reward_placement='AFTER_BASE_CLIP',
                  inference_penalty=False, accounting_version='v1_causal')
    destination = ROOT / key
    if not destination.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Destination escapes Gen2 namespace')
    return RunRegistry(destination, model=version, config=config,
                       dataset_manifest_hash=dataset_manifest_hash, fold=fold, seed=seed)
