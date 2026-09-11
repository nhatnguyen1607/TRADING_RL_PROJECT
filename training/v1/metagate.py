"""Small sequential expert gate; canonical next-close portfolio training objective."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
import torch
from torch import nn
from .data import FoldScaler, validate_index
from .lockbox import guard_dates
from .ensemble import ac_weight
from .accounting import ledger_frame, ledger_metrics

EXPERT_FEATURES = [f'{e}_{s}' for e in ('AC','DQN')
                   for s in ('return20','sharpe20','drawdown20','turnover20')]
MARKET_FEATURES = ['SPY_Volatility_20','SPY_Momentum_20','CBOE_VIX','VIX_change20',
                   'DGS10_minus_DGS2','credit_return20','USD_change20']
RELATION_FEATURES = ['corr_SPY_TLT','corr_SPY_SH','downside_corr_SPY_TLT','beta_TLT_SPY',
                     'hedge_effectiveness_TLT','vol_ratio_TLT_SPY','corr_SPY_TLT_change']


def feature_names(variant):
    if variant not in ('G2','G3','G4','G5'): raise ValueError('Not a trainable core variant')
    return EXPERT_FEATURES + (MARKET_FEATURES if variant in ('G4','G5') else []) + (RELATION_FEATURES if variant=='G5' else [])


def market_context(panel):
    guard_dates(panel.index)
    out=panel[[c for c in MARKET_FEATURES if c in panel]+RELATION_FEATURES].copy()
    out['VIX_change20']=panel.CBOE_VIX.pct_change(20,fill_method=None)
    out['USD_change20']=panel.DTWEXBGS.pct_change(20,fill_method=None)
    out['credit_return20']=panel[['HYG_credit_return','LQD_credit_return','EMB_credit_return']].mean(axis=1).rolling(20,min_periods=20).mean()
    return out


def paired_streams(ac,dqn):
    for log in (ac,dqn):
        ledger_metrics(log)
        if log.date.duplicated().any(): raise ValueError('Duplicate stream date')
        if not (pd.to_datetime(log.decision_cutoff)<pd.to_datetime(log.date)).all(): raise ValueError('Decision after execution')
    if not ac.date.equals(dqn.date) or not ac.decision_cutoff.equals(dqn.decision_cutoff): raise ValueError('Unpaired expert dates')
    for field in ('dataset_hash','expert_stage','seed','transaction_cost'):
        if field not in ac or field not in dqn or not ac[field].equals(dqn[field]): raise ValueError('Unpaired provenance: '+field)


def context_rows(ac,dqn,market):
    paired_streams(ac,dqn)
    index=pd.DatetimeIndex(ac.decision_cutoff)
    out=pd.DataFrame(index=index)
    for name,log in [('AC',ac),('DQN',dqn)]:
        r=pd.Series(log.net_return.to_numpy(),index=index).shift(1)
        turnover=pd.Series(log.turnover.to_numpy(),index=index).shift(1)
        out[name+'_return20']=r.rolling(20,min_periods=20).mean()
        std=r.rolling(20,min_periods=20).std(ddof=0)
        out[name+'_sharpe20']=np.sqrt(252)*out[name+'_return20']/std.clip(lower=1e-8)
        def drawdown(values):
            equity=np.r_[1.,np.cumprod(1+values)]
            return float(-(equity/np.maximum.accumulate(equity)-1).min())
        out[name+'_drawdown20']=r.rolling(20,min_periods=20).apply(drawdown,raw=True)
        out[name+'_turnover20']=turnover.rolling(20,min_periods=20).mean()
    # Latest completed expert outcome is at/before cutoff, never execution date.
    if len(ac)>1 and not (pd.to_datetime(ac.date.iloc[:-1]).to_numpy()<=index[1:].to_numpy()).all():
        raise ValueError('Unrealized expert context')
    return out.join(market.reindex(index))


def assert_oof(log,outer_train_end):
    required=['expert_train_start','expert_train_end','prediction_date','decision_cutoff','date',
              'inner_block','checkpoint_hash','scaler_hash','dataset_hash','seed']
    if log.empty or not set(required)<=set(log): raise ValueError('Missing OOF provenance')
    guard_dates(log.date,fitting=True)
    train=pd.to_datetime(log.expert_train_end);decision=pd.to_datetime(log.decision_cutoff)
    if not ((train<decision)&(decision==pd.to_datetime(log.prediction_date))&
            (decision<pd.to_datetime(log.date))&(pd.to_datetime(log.date)<=pd.Timestamp(outer_train_end))).all():
        raise ValueError('In-sample or future OOF prediction')
    for field in ('checkpoint_hash','scaler_hash','dataset_hash'):
        if not log[field].str.fullmatch('[a-f0-9]{64}').all(): raise ValueError('Invalid OOF hash')


@dataclass(frozen=True)
class GateConfig:
    variant: str='G2'
    architecture: str='M0'
    max_alpha_delta: float=.02
    lambda_down: float=1.
    lambda_turn: float=.001
    lambda_switch: float=0.
    epochs: int=20
    learning_rate: float=.01
    alpha_min: float=.25
    alpha_max: float=.75


class MetaGate(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config;self.features=feature_names(config.variant)
        if config.architecture not in ('M0','M1') or (config.alpha_min,config.alpha_max)!=(.25,.75):
            raise ValueError('Outside primary architecture/bounds')
        if min(config.lambda_down,config.lambda_turn,config.lambda_switch)<0 or not 0<config.max_alpha_delta<=.5:
            raise ValueError('Invalid objective/switching control')
        n=len(self.features)
        self.net=nn.Linear(n,1) if config.architecture=='M0' else nn.Sequential(nn.Linear(n,16),nn.Tanh(),nn.Linear(16,1))
        output=self.net if config.architecture=='M0' else self.net[-1]
        nn.init.zeros_(output.weight);nn.init.zeros_(output.bias)
        self.double()

    def alpha_step(self,x,previous):
        z=self.net(x).squeeze(-1)
        raw=.25+.5*torch.sigmoid(z) if self.config.variant=='G2' else previous+self.config.max_alpha_delta*torch.tanh(z)
        return raw.clamp(.25,.75),z,raw


def sequential_rollout(model,x,ready,ac,dqn,price_returns,fee=.001):
    """Float32 executed target matches legacy smoothing; float64 wealth math.

    Full chronological gradients through alpha and holdings, reset once per block.
    A new target pays at the next close and earns only the following interval.
    """
    held=x.new_zeros(3);alpha=x.new_tensor(.5);rows=[]
    for t in range(len(x)):
        previous=alpha
        alpha,z,raw=model.alpha_step(x[t],alpha)
        if not bool(ready[t]):alpha=x.new_tensor(.5)
        proposed=alpha*ac[t]+(1-alpha)*dqn[t]
        target=(held+(proposed-held).clamp(-.08,.08)).clamp(0.,1.)
        target=target*torch.minimum(x.new_tensor(1.),.70/target.sum().clamp(min=1e-12))
        target=target.float().double()
        if t==len(x)-1:target=held
        gross=(held*price_returns[t]).sum()
        turnover=(target-held).abs().sum()
        net=(1+gross)*(1-fee*turnover)-1
        rows.append(torch.stack([net,turnover,(alpha-previous).abs(),alpha,z,raw]))
        held=target
    out=torch.stack(rows)
    if not torch.isfinite(out).all() or (out[:,0]<=-1).any():raise ValueError('Invalid canonical gate rollout')
    return out


def portfolio_loss(rollout,config):
    net,turn,switch=rollout[:,:3].unbind(1)
    terms=torch.stack([-torch.log1p(net).mean(),net.clamp(max=0).square().mean(),turn.mean(),switch.mean()])
    weights=terms.new_tensor([1.,config.lambda_down,config.lambda_turn,config.lambda_switch])
    return (terms*weights).sum(),terms


def fit_gate(config,blocks,seed,fold):
    """blocks: context + paired OOF streams + realized asset returns, train only."""
    from .seeds import seed_everything
    seed_everything(seed);model=MetaGate(config)
    contexts=[]
    for context,ac,dqn,returns in blocks:
        assert_oof(ac,fold['train_end']);assert_oof(dqn,fold['train_end'])
        contexts.append(context[model.features].dropna())
    fitting=pd.concat(contexts).sort_index()
    validate_index(fitting.index)
    scaler=FoldScaler().fit(fitting,fitting.index.min(),fitting.index.max(),fold=fold['fold_id'],run_id=f'gate_{config.variant}_{seed}')
    tensors=[]
    for context,ac,dqn,returns in blocks:
        selected=context[model.features];ready=selected.notna().all(axis=1)
        x=np.zeros((len(context),len(model.features)))
        x[ready]=scaler.transform(selected.loc[ready]).to_numpy()
        tensors.append((torch.tensor(x,dtype=torch.float64),torch.tensor(ready.to_numpy()),
            torch.tensor(np.stack(ac.executed_weights),dtype=torch.float64),
            torch.tensor(np.stack(dqn.executed_weights),dtype=torch.float64),torch.tensor(returns,dtype=torch.float64)))
    optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate)
    history=[]
    for epoch in range(config.epochs):
        optimizer.zero_grad();losses=[];terms=[]
        for tensors_block in tensors:
            loss,parts=portfolio_loss(sequential_rollout(model,*tensors_block),config)
            (loss/len(tensors)).backward();losses.append(float(loss.detach()));terms.append(parts.detach().tolist())
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite gradient')
        optimizer.step();history.append(dict(epoch=epoch,loss=float(np.mean(losses)),terms=np.mean(terms,axis=0).tolist()))
    return model,scaler,history


def evaluate_gate(env,ac,dqn,context,model=None,scaler=None,variant='G0'):
    paired_streams(ac,dqn)
    expected=env.dates[env.start_cutoff+1:env.end_index+1]
    if not pd.DatetimeIndex(ac.date).equals(expected):raise ValueError('Unmatched score dates')
    if not context.index.equals(pd.DatetimeIndex(ac.decision_cutoff)):raise ValueError('Misaligned gate context')
    for stream in (ac,dqn):
        if not (stream.seed==env.seed_value).all():raise ValueError('Unmatched expert seed')
        if not np.allclose(stream.transaction_cost,env.transaction_cost,atol=0,rtol=0):raise ValueError('Unmatched expert fee')
        if not np.allclose(stream.cost_fraction,env.transaction_cost*stream.turnover,atol=1e-15,rtol=0):raise ValueError('Nonmatching expert cost ledger')
        if not (pd.to_datetime(stream.expert_train_end)<=pd.to_datetime(stream.decision_cutoff)).all():raise ValueError('Future expert')
    if variant not in ('G0','G1') and (model is None or model.config.variant!=variant):raise ValueError('Wrong gate variant')
    returns=pd.DataFrame({'AC_BASE':ac.net_return,'DQN_BASE':dqn.net_return})
    turns=pd.DataFrame({'AC_BASE':ac.turnover,'DQN_BASE':dqn.turnover})
    if model is not None:
        selected=context[model.features];ready=selected.notna().all(axis=1)
        x=np.zeros((len(context),len(model.features)));x[ready]=scaler.transform(selected.loc[ready]).to_numpy()
    alpha=.5;executed_alpha=.5;env.reset()
    for i in range(len(ac)):
        previous=alpha;z=0.;raw=.5
        if variant in ('G0','G1'):alpha=ac_weight(returns,turns,i,variant=='G1');raw=alpha
        elif ready.iloc[i]:
            with torch.no_grad():a,zv,rv=model.alpha_step(torch.tensor(x[i]),torch.tensor(alpha,dtype=torch.float64))
            alpha,z,raw=float(a),float(zv),float(rv)
        else:alpha=.5
        aw=np.asarray(ac.executed_weights.iloc[i]);dw=np.asarray(dqn.executed_weights.iloc[i])
        env.step(alpha*aw+(1-alpha)*dw)
        if not env.rows[-1]['terminal_order_cancelled']:executed_alpha=alpha
        # executed_alpha is the blend coefficient of the arriving order; asset
        # smoothing can mean executed_weights are not an exact two-expert mixture.
        env.rows[-1].update(variant=variant,gate_architecture='NONE' if model is None else model.config.architecture,
            alpha_prev=previous,raw_gate_output=z,raw_alpha=raw,delta_alpha=alpha-previous,
            bounded_alpha=alpha,executed_alpha=executed_alpha,ac_target_weights=aw.tolist(),dqn_target_weights=dw.tolist(),
            gate_context_row=i,alpha_warmup=bool(model is not None and not ready.iloc[i]))
    return ledger_frame(env.rows)


def bounded_options_overlay(base,options,beta,*,provenance_approved=False,fixture=False):
    if not provenance_approved and not fixture:raise PermissionError('BLOCKED_BY_OPTIONS_PROVENANCE')
    base=np.asarray(base,float);options=np.asarray(options,float)
    if not 0<=beta<=.15 or base.shape!=(3,) or options.shape!=(3,):raise ValueError('Invalid bounded overlay')
    if not np.isfinite([*base,*options]).all() or min(base.min(),options.min())<0 or max(base.sum(),options.sum())>.7000001:
        raise ValueError('Invalid option/base allocation')
    return (1-beta)*base+beta*options
