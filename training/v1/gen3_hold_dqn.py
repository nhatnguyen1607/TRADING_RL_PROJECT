"""Gen3-only HOLD semantics and synthetic planning; no research fit entrypoint."""
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import random
import re
import numpy as np
import pandas as pd
import torch
from agents.dqn_agent import DQNAgent
from .environment import CausalPortfolioEnv
from .gen2_dqn import DQNTrainingAdapter, REGULARIZER
from .lockbox import guard_dates
from .registry import RunRegistry

HOLD_ACTION_INDEX = 8
ACTION_COUNT = 9
INHERITED_LAMBDAS = MappingProxyType({0:.001, 1:.0005, 2:.001, 3:.001, 4:.0005})
SEEDS = (42,7,13,21,37,61,73,89,101,137)
ROOT = Path(__file__).resolve().parents[2]/'artifacts/upgrade_v1/gen3_hold_dqn'


@dataclass(frozen=True)
class HoldConfig:
    fold: int
    mode: str = 'V3_PRIMARY'

    def __post_init__(self):
        if type(self.fold) is not int or self.fold not in INHERITED_LAMBDAS:
            raise ValueError('Only five inherited folds are allowed')
        if self.mode not in ('V3_PRIMARY','V3_HOLD_ONLY'):
            raise ValueError('Unregistered Gen3 mode')

    @property
    def lambda_change(self):
        return INHERITED_LAMBDAS[self.fold] if self.mode=='V3_PRIMARY' else 0.

    def identity(self):
        return dict(mode=self.mode,fold_id=self.fold,lambda_change=self.lambda_change,
            inherited_lambda=INHERITED_LAMBDAS[self.fold],action_count=ACTION_COUNT,
            hold_action_index=HOLD_ACTION_INDEX,advantage_threshold=0,
            candidate_eligible=self.mode=='V3_PRIMARY',greedy_tie='HOLD',
            lambda_selection='INHERITED_GEN2_NO_GEN3_SELECTION',episodes=100,
            regularizer=REGULARIZER,reward_placement='AFTER_BASE_CLIP',reward_scale=100,
            inference_penalty=False,accounting_version='v1_causal')


class HoldPortfolioEnv(CausalPortfolioEnv):
    """Reuse the entire V1 step/ledger; override only action resolution/smoothing."""
    def __init__(self,*args,**kwargs):
        if kwargs.get('allow_lockbox',False):
            raise PermissionError('Gen3 is development-only; no lockbox opt-in')
        self._hold_requested=False
        super().__init__(*args,**kwargs)
        if len(self.portfolios)!=HOLD_ACTION_INDEX:
            raise ValueError('Original eight templates required')
        self.action_space=type(self.action_space)(ACTION_COUNT)
        self.action_space.seed(self.seed_value)

    def reset(self,**kwargs):
        self._hold_requested=False
        self.action_rows=[]
        return super().reset(**kwargs)

    def step(self,action):
        result=super().step(action)
        info=result[3]
        # Separate action diagnostics: do not change the canonical V1 ledger.
        self.action_rows.append(dict(action_index=int(action) if np.isscalar(action) else None,
            action_count=ACTION_COUNT,hold_action_index=HOLD_ACTION_INDEX,
            hold_selected=self._hold_requested,decision_cutoff=info['decision_cutoff'],
            execution_date=info['execution_date'],terminal_order_cancelled=info['terminal_order_cancelled']))
        return result

    def _target_weights(self,action):
        self._hold_requested=bool(np.isscalar(action) and action==HOLD_ACTION_INDEX)
        if self._hold_requested:
            return self.weights.copy()
        return super()._target_weights(action)

    def _smooth_target_weights(self,target_weights):
        if self._hold_requested:
            # Preserve exact internal weights, including cap-edge roundoff. The
            # inherited step still executes market PnL, fees, reward and clock.
            return self.weights.copy()
        return super()._smooth_target_weights(target_weights)


def greedy_decision(q_values):
    q=torch.as_tensor(q_values).detach()
    if q.shape!=(ACTION_COUNT,) or not bool(torch.isfinite(q).all()):
        raise ValueError('Exactly nine finite Q values required')
    best=int(q[:HOLD_ACTION_INDEX].argmax().item())
    advantage=(q[best]-q[HOLD_ACTION_INDEX]).item()
    return dict(action=best if advantage>0 else HOLD_ACTION_INDEX,best_trade=best,
                advantage=advantage,q_hold=q[HOLD_ACTION_INDEX].item(),q_values=q.cpu().tolist())


class HoldDQNAgent(DQNAgent):
    """Unchanged learner/network defaults, nine outputs and explicit behavior ties."""
    def __init__(self,state_dim):
        super().__init__(state_dim=state_dim,action_dim=ACTION_COUNT,encoder_type='gru')

    def act(self,state):
        if random.random()<self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            q=self.policy_net(torch.as_tensor(state,dtype=torch.float32).unsqueeze(0))[0]
        return greedy_decision(q)['action']

    def store_transition(self,state,action,reward,next_state,done):
        if not np.isscalar(action) or not np.isfinite(action) or int(action)!=action or not 0<=int(action)<ACTION_COUNT:
            raise ValueError('Invalid Gen3 replay action')
        return super().store_transition(state,int(action),reward,next_state,done)


def training_adapter(env,config):
    if not isinstance(env,HoldPortfolioEnv) or env.action_space.n!=ACTION_COUNT:
        raise ValueError('Gen3 HOLD environment required')
    if not isinstance(config,HoldConfig):raise ValueError('Frozen HoldConfig required')
    return DQNTrainingAdapter(env,config.lambda_change)


def future_plan():
    """Pure identity enumeration; no dataset, metrics, model selection or fitting."""
    return [dict(HoldConfig(k,mode).identity(),seed=seed)
            for k in INHERITED_LAMBDAS for mode in ('V3_PRIMARY','V3_HOLD_ONLY') for seed in SEEDS]


def create_run(key,*,fold,seed,mode,dataset_manifest_hash,config):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',key):raise ValueError('Unsafe Gen3 key')
    cfg=HoldConfig(fold['fold_id'],mode)
    if seed not in SEEDS:raise ValueError('Unregistered seed')
    bounds=[fold[k] for k in ('train_start','train_end','validation_start','validation_end','test_start','test_end')]
    guard_dates(bounds,fitting=True)
    dates=list(map(pd.Timestamp,bounds))
    if not dates[0]<=dates[1]<dates[2]<=dates[3]<dates[4]<=dates[5]:raise ValueError('Invalid fold chronology')
    for name in ('dataset_hash','scaler_hash','preregistration_hash','design_hash','inherited_selection_hash'):
        if not re.fullmatch('[a-f0-9]{64}',config.get(name,'')):raise ValueError('Missing provenance: '+name)
    identity=cfg.identity()
    for name,value in identity.items():
        if name in config and config[name]!=value:raise ValueError('Frozen Gen3 identity override: '+name)
    destination=ROOT/key
    if destination.resolve().parent!=ROOT.resolve():raise ValueError('Gen3 namespace escape')
    if list(destination.glob('*/run.json')):raise FileExistsError('Existing semantic key requires verified reuse or explicit failure audit')
    return RunRegistry(destination,model=mode,config=dict(config,**identity),fold=fold,seed=seed,
                       dataset_manifest_hash=dataset_manifest_hash)
