"""Transparent trailing raw-return statistics, independent of learned graph policies."""
import numpy as np
import pandas as pd
from .data import validate_index


def trailing_returns(prices, cutoff, lookback=60):
    validate_index(prices.index)
    if lookback < 2 or not np.isfinite(prices.to_numpy(float)).all() or (prices <= 0).any().any():
        raise ValueError('Invalid raw price window')
    return prices.loc[:cutoff].tail(lookback+1).pct_change(fill_method=None).dropna()


def regularized_covariance(returns, shrinkage=.1, ridge=1e-6):
    """Sample covariance mechanics also used by legacy volatility targeting.

    The raw signed-statistic interface is new: legacy normalized graph adjacency
    and stress overrides cannot safely substitute for raw causal correlations.
    Shared here by relation diagnostics and classical optimizers.
    """
    if not 0 <= shrinkage <= 1 or ridge <= 0 or len(returns) < 2:
        raise ValueError('Invalid covariance configuration')
    cov=returns.cov().to_numpy(float)
    scale=max(float(np.trace(cov)/len(cov)),1e-12)
    return (1-shrinkage)*cov+shrinkage*np.diag(np.diag(cov))+ridge*scale*np.eye(len(cov))


def relation_context(prices, lookback=60, min_observations=20, change_lag=20):
    """All windows end at cutoff close; no normalization using future samples."""
    validate_index(prices.index)
    if not 2 <= min_observations <= lookback or change_lag < 1:
        raise ValueError('Invalid relation window')
    columns=['corr_SPY_TLT','corr_SPY_SH','downside_corr_SPY_TLT',
             'beta_TLT_SPY','hedge_effectiveness_TLT','vol_ratio_TLT_SPY']
    rows=[]
    for cutoff in prices.index:
        r=trailing_returns(prices[['Close_SPY','Close_SH','Close_TLT']],cutoff,lookback)
        row=dict.fromkeys(columns,np.nan)
        if len(r)>=min_observations:
            spy,sh,tlt=(r[c] for c in ['Close_SPY','Close_SH','Close_TLT'])
            covariance=regularized_covariance(r,shrinkage=0,ridge=1e-12)
            corr=spy.corr(tlt)
            downside=r.loc[spy<0]
            row.update(corr_SPY_TLT=corr,corr_SPY_SH=spy.corr(sh),
                downside_corr_SPY_TLT=downside.Close_SPY.corr(downside.Close_TLT) if len(downside)>=5 else np.nan,
                beta_TLT_SPY=covariance[0,2]/covariance[0,0],
                # Fraction of SPY sample variance removed by an unconstrained
                # minimum-variance TLT hedge; diagnostic only, never an action.
                hedge_effectiveness_TLT=corr*corr,
                vol_ratio_TLT_SPY=np.sqrt(covariance[2,2]/covariance[0,0]))
        rows.append(row)
    out=pd.DataFrame(rows,index=prices.index)
    out['corr_SPY_TLT_change']=out.corr_SPY_TLT-out.corr_SPY_TLT.shift(change_lag)
    return out.replace([np.inf,-np.inf],np.nan)
