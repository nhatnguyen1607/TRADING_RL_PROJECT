"""Existing GRU DQN / online TD Actor-Critic with V1 partition and ledger adapters."""
import copy
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from agents.dqn_agent import DQNAgent
from agents.ac_agent import ACAgent
from .accounting import ledger_frame,ledger_metrics
from .seeds import seed_everything


@dataclass(frozen=True)
class ExpertConfig:
    episodes: int=1
    dqn_batch_size: int=64
    dqn_train_every: int=4
    ac_update_every: int=4
    validation_metric: str='sharpe'


def evaluate_agent(env,agent,model):
    if model not in {'DQN','AC'}:raise ValueError('Unknown expert')
    net=agent.policy_net if model=='DQN' else agent.model
    previous_mode=net.training
    previous_epsilon=getattr(agent,'epsilon',None)
    net.eval()
    if previous_epsilon is not None:agent.epsilon=0.
    try:
        state=env.reset()
        while not env.done:
            with torch.no_grad():
                action=agent.act(state) if model=='DQN' else agent.act(state,deterministic=True)[0]
            state,_,_,_=env.step(action)
        return ledger_frame(env.rows)
    finally:
        net.train(previous_mode)
        if previous_epsilon is not None:agent.epsilon=previous_epsilon


def fit_expert(train_env,validation_env,fold,model,config,*,fixed_prefix=False,progress=None):
    from .lockbox import guard_dates
    guard_dates([train_env.score_start,train_env.score_end],fitting=True)
    if not fixed_prefix:guard_dates([validation_env.score_start,validation_env.score_end],fitting=True)
    if model not in {'DQN','AC'} or config.episodes<1 or min(config.dqn_batch_size,config.dqn_train_every,config.ac_update_every)<1:
        raise ValueError('Invalid expert configuration')
    if config.validation_metric not in {'sharpe','total_return'}:raise ValueError('Unsupported selection criterion')
    if train_env.protocol_version!='v1_causal' or (not fixed_prefix and validation_env.protocol_version!='v1_causal'):raise ValueError('Wrong protocol')
    if not (fold.train_start<=train_env.score_start<=train_env.score_end<=fold.train_end):
        raise ValueError('Training environment breaches prefix')
    if fixed_prefix and validation_env is not None:raise ValueError('Fixed prefix training cannot access validation')
    if not fixed_prefix and not (fold.train_end < validation_env.score_start <= validation_env.score_end<=fold.validation_end):
        raise ValueError('Training/selection environment breaches fold bounds')
    if not fixed_prefix and train_env.seed_value!=validation_env.seed_value:raise ValueError('Seed mismatch')
    seed_everything(train_env.seed_value,train_env)
    kwargs=dict(state_dim=train_env.observation_space.shape,action_dim=train_env.action_space.n,encoder_type='gru')
    agent=DQNAgent(**kwargs,batch_size=config.dqn_batch_size,train_every=config.dqn_train_every) if model=='DQN' else ACAgent(**kwargs,critic_target_mode='td')
    net=agent.policy_net if model=='DQN' else agent.model
    best_score=-np.inf;best=None;history=[]
    for episode in range(config.episodes):
        state=train_env.reset();losses=[];step=0
        while not train_env.done:
            if model=='DQN':action=agent.act(state)
            else:action,log_prob,dist=agent.act(state)
            next_state,reward,done,_=train_env.step(action)
            if model=='DQN':
                agent.store_transition(state,action,reward,next_state,done)
                losses.append(agent.train_step())
            elif step%config.ac_update_every==0 or done:
                losses.append(agent.train_step(state,log_prob,dist,reward,next_state,done))
            state=next_state;step+=1
        if model=='DQN':agent.decay_epsilon()
        # Validation metrics have the same ledger source as final evaluation.
        validation=None if fixed_prefix else ledger_metrics(evaluate_agent(validation_env,agent,model))
        score=float(episode) if fixed_prefix else validation[config.validation_metric]
        if not np.isfinite(score) or not np.isfinite(losses).all():raise ValueError('Nonfinite training/validation')
        if score>best_score:best_score=score;best=copy.deepcopy(net.state_dict());best_episode=episode
        history.append(dict(episode=episode,steps=step,loss=float(np.mean(losses)),validation=validation))
        if progress is not None:progress(episode+1,step)
    net.load_state_dict(best)
    agent.v1_provenance=dict(protocol_version='v1_causal',expert_fit_end=str(train_env.score_end),
        selection_end=str(train_env.score_end if fixed_prefix else validation_env.score_end),fold=fold.fold_id,seed=train_env.seed_value,
        validation_metric=config.validation_metric,best_episode=best_episode,
        architecture='EXISTING_GRU_64',algorithm='DOUBLE_DQN' if model=='DQN' else 'ONLINE_TD_ACTOR_CRITIC',
        teacher_pretraining=False,online_teacher=False,fixed_prefix=fixed_prefix)
    return agent,history


def evaluate_test_expert(env,agent,model,fold):
    p=getattr(agent,'v1_provenance',{})
    if p.get('protocol_version')!='v1_causal' or p.get('fold')!=fold.fold_id or p.get('seed')!=env.seed_value:
        raise ValueError('Missing/mismatched fold-trained expert provenance')
    if pd.Timestamp(p['expert_fit_end'])>fold.train_end or pd.Timestamp(p['selection_end'])>fold.validation_end:
        raise ValueError('Expert learned/selected on future data')
    if env.score_start!=fold.test_start or env.score_end!=fold.test_end:raise ValueError('Unmatched test dates')
    log=evaluate_agent(env,agent,model)
    log.attrs['expert_provenance']=dict(p,transaction_cost=env.transaction_cost,
        max_total_allocation=env.max_total_allocation,max_weight_delta=env.max_weight_delta)
    return log
