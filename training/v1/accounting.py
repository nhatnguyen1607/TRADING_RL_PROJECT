"""One net-return/equity definition for every V1 consumer."""
import numpy as np
import pandas as pd
from training.metrics import calculate_sharpe_ratio, calculate_sortino_ratio


def transition(value, held, target, price_returns, fee):
    held, target, price_returns = (np.asarray(x, dtype=np.float64) for x in (held, target, price_returns))
    if held.shape != target.shape or held.shape != price_returns.shape or held.ndim != 1:
        raise ValueError("Invalid portfolio shapes")
    if not all(np.isfinite(x).all() for x in (held, target, price_returns)) or fee < 0 or not np.isfinite(fee):
        raise ValueError("Nonfinite inputs/negative fee")
    if value <= 0 or not np.isfinite(value) or (held < 0).any() or (target < 0).any():
        raise ValueError("Invalid equity/long-only weights")
    if held.sum() > 1 + 1e-7 or target.sum() > 1 + 1e-7 or (price_returns <= -1).any():
        raise ValueError("Leverage or invalid prices")
    gross = float(held @ price_returns)
    turnover = float(np.abs(target - held).sum())
    cost = fee * turnover
    if cost >= 1 or gross <= -1:
        raise ValueError("Bankrupt/invalid cost scenario")
    next_value = float(value * (1 + gross) * (1 - cost))
    return dict(previous_value=float(value), gross_return=gross, cost_fraction=cost,
                cost_dollars=float(value * (1 + gross) * cost), net_return=next_value/value-1,
                next_value=next_value, turnover=turnover)


def ledger_metrics(ledger,*,allow_lockbox=False):
    if ledger.empty:
        raise ValueError("Empty ledger")
    from .lockbox import guard_dates
    if 'date' in ledger:guard_dates(ledger.date,allow_lockbox=allow_lockbox)
    prev = ledger.previous_value.to_numpy(float)
    nxt = ledger.next_value.to_numpy(float)
    numeric=ledger[['previous_value','next_value','net_return','gross_return','cost_fraction','cost_dollars','turnover']].to_numpy(float)
    if not np.isfinite(numeric).all() or (prev<=0).any() or (nxt<=0).any():
        raise ValueError('Invalid ledger numbers')
    if (ledger.cost_fraction<0).any() or (ledger.cost_fraction>=1).any() or (ledger.turnover<0).any():
        raise ValueError('Invalid ledger costs/turnover')
    if not np.allclose(nxt,prev*(1+ledger.gross_return)*(1-ledger.cost_fraction),atol=1e-9,rtol=1e-12):
        raise ValueError('Noncanonical equity accounting')
    if not np.allclose(ledger.cost_dollars,prev*(1+ledger.gross_return)*ledger.cost_fraction,atol=1e-9,rtol=1e-12):
        raise ValueError('Noncanonical dollar costs')
    returns = nxt / prev - 1
    if not np.allclose(returns, ledger.net_return, atol=1e-12, rtol=1e-10):
        raise ValueError("Ledger return mismatch")
    if not np.allclose(prev[1:], nxt[:-1], atol=1e-9, rtol=1e-12):
        raise ValueError("Discontinuous equity ledger")
    equity = np.r_[prev[0], nxt]
    return dict(final_wealth=float(nxt[-1]), total_return=float(nxt[-1]/prev[0]-1),
                annualized_return=float((nxt[-1]/prev[0])**(252/len(nxt))-1),
                sharpe=float(calculate_sharpe_ratio(returns)), sortino=float(calculate_sortino_ratio(returns)),
                max_drawdown=float(np.min(equity/np.maximum.accumulate(equity)-1)),
                turnover=float(ledger.turnover.mean()), transaction_cost=float(ledger.cost_dollars.sum()),
                observations=len(ledger))


def ledger_frame(rows):
    result = pd.DataFrame(rows)
    ledger_metrics(result)  # all summaries use and verify the same stored source
    return result
