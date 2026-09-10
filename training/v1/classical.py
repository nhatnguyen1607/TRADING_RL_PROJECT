"""Cost-matched target-weight benchmarks; all execute through CausalPortfolioEnv."""
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize
from envs.trading_env import MultiAssetTradingEnv
from .relations import trailing_returns, regularized_covariance


class ClassicalPolicy:
    NAMES=('EqualWeight','RiskParity','MinVariance','VolTarget','BuyHold')

    def __init__(self, name, lookback=60, min_observations=20, shrinkage=.1,
                 ridge=1e-6, target_daily_vol=.01):
        if name not in self.NAMES or not 2<=min_observations<=lookback:
            raise ValueError('Unknown benchmark or invalid window')
        if not 0<=shrinkage<=1 or ridge<=0 or target_daily_vol<=0:
            raise ValueError('Invalid risk configuration')
        self.name,self.lookback,self.min_observations=name,lookback,min_observations
        self.shrinkage,self.ridge,self.target_daily_vol=shrinkage,ridge,target_daily_vol
        self.diagnostics=[]

    def __call__(self, env):
        cap=env.max_total_allocation
        base=np.full(3,cap/3)
        cutoff=env.dates[env.current_step]
        prices=env.df[env.asset_cols].copy()
        prices.index=env.dates
        status='OK'
        if self.name=='BuyHold':
            # Deliberately matched legacy target-weight convention, not fixed shares:
            # maintain SPY cap, ramped by common smoothing; L1 target transition cost.
            result=np.array([cap,0.,0.])
        elif self.name=='EqualWeight':result=base
        elif self.name=='VolTarget':
            history=prices.loc[:cutoff]
            adapter=SimpleNamespace(df=history,asset_cols=env.asset_cols,current_step=len(history),
                                    vol_window=self.lookback,target_portfolio_vol=self.target_daily_vol)
            result=MultiAssetTradingEnv._apply_portfolio_vol_target(adapter,base)
            if len(history)<10:status='INSUFFICIENT_WARMUP_UNSCALED_EQUAL_WEIGHT'
        else:
            r=trailing_returns(prices,cutoff,self.lookback)
            if len(r)<self.min_observations:
                result=base;status='INSUFFICIENT_WARMUP_EQUAL_WEIGHT'
            else:
                cov=regularized_covariance(r,self.shrinkage,self.ridge)
                cov=cov/(np.trace(cov)/3)  # Objective conditioning, not return scaling.
                if self.name=='MinVariance':
                    objective=lambda w:float(w@cov@w)
                else:
                    def objective(w):
                        contribution=w*(cov@w)
                        fraction=contribution/max(float(contribution.sum()),1e-15)
                        return float(np.sum((fraction-1/3)**2))
                fit=minimize(objective,np.full(3,1/3),method='SLSQP',bounds=[(0,1)]*3,
                             constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],
                             options={'ftol':1e-12,'maxiter':300})
                valid=fit.success and np.isfinite(fit.x).all() and abs(fit.x.sum()-1)<1e-6
                result=cap*np.maximum(fit.x,0)/np.maximum(fit.x,0).sum() if valid else base
                if not valid:status='OPTIMIZER_FAILURE_EQUAL_WEIGHT: '+str(fit.message)
        self.diagnostics.append(dict(cutoff=str(cutoff),policy=self.name,status=status,
                                     target_weights=result.tolist()))
        return result
