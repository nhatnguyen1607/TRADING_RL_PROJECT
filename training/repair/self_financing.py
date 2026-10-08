"""Long-only cash/adjusted-price-unit ledger with exact post-fee target sizing."""
import numpy as np

def transition(cash, units, previous_prices, prices, target, fee=.001, cancel=False):
    units, previous_prices, prices, target = [np.asarray(x,dtype=float) for x in (units,previous_prices,prices,target)]
    if units.ndim!=1 or not (units.shape==previous_prices.shape==prices.shape==target.shape):raise ValueError('Shape mismatch')
    if not all(np.isfinite(x).all() for x in [units,previous_prices,prices,target]) or not np.isfinite(cash+fee):raise ValueError('Nonfinite input')
    if cash<0 or (units<0).any() or (previous_prices<=0).any() or (prices<=0).any() or not 0<=fee<1:raise ValueError('Invalid holdings/price/fee')
    if (target<0).any() or target.sum()>.70+1e-12:raise ValueError('Invalid long-only target cap')
    previous_value=float(cash+units@previous_prices);held=units*prices;pretrade=float(cash+held.sum())
    if previous_value<=0 or pretrade<=0:raise ValueError('Nonpositive equity')
    if cancel:
        after=held.copy();trade=np.zeros_like(held);cost=0.;post=pretrade;new_units=units.copy()
    else:
        # F(v)=v+fee*sum|target*v-held|-pretrade is strictly increasing
        # since fee*sum(target)<1. Its unique root lies in [0,pretrade].
        lo,hi=0.,pretrade
        for _ in range(80):
            mid=(lo+hi)/2
            if mid+fee*np.abs(target*mid-held).sum()>pretrade:hi=mid
            else:lo=mid
        post=(lo+hi)/2;after=target*post;trade=after-held;cost=float(fee*np.abs(trade).sum());new_units=after/prices
    new_cash=float(cash-trade.sum()-cost);actual=float(new_cash+new_units@prices)
    if new_cash< -1e-10 or not np.isclose(actual,post,atol=1e-9,rtol=1e-12):raise AssertionError('Self financing failure')
    turnover=float(np.abs(trade).sum()/pretrade)
    row=dict(previous_value=previous_value,pretrade_equity=pretrade,next_value=actual,
        gross_return=pretrade/previous_value-1,net_return=actual/previous_value-1,
        cost_fraction=cost/pretrade,cost_dollars=cost,turnover=turnover,
        cash_before=float(cash),cash_after=new_cash,previous_weights=(units*previous_prices/previous_value).tolist(),
        pretrade_holdings=held.tolist(),pretrade_weights=(held/pretrade).tolist(),target_weights=target.tolist(),
        executed_weights=(new_units*prices/actual).tolist(),units_before=units.tolist(),units_after=new_units.tolist(),
        trade_dollars=trade.tolist(),posttrade_holdings=(new_units*prices).tolist(),
        previous_prices=previous_prices.tolist(),execution_prices=prices.tolist(),terminal_order_cancelled=bool(cancel),
        cashflow_residual=float(new_cash+trade.sum()+cost-cash),equity_residual=float(actual+cost-pretrade))
    return new_cash,new_units,row
