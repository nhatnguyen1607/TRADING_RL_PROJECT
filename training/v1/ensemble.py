"""Fixed and unchanged historical score algorithms on new canonical V1 streams."""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from training.ensemble import _adaptive_ac_weight
from .accounting import ledger_frame,ledger_metrics


def ac_weight(returns,turnovers,idx,adaptive=False):
    if not adaptive:return .5
    return _adaptive_ac_weight(pd.Series(name=idx,dtype=float),returns,turnovers,
                               window=20,temperature=1.,min_weight=.25,max_weight=.75)


def evaluate_ensemble(env,ac_log,dqn_log,*,adaptive=False):
    """Inputs are full-precision causal decision streams, not archived rounded logs.

    Expert executed targets are known at their recorded decision cutoff. Expert
    returns at index idx are excluded from the gate until the next decision.
    """
    for log in [ac_log,dqn_log]:
        ledger_metrics(log)
        provenance=log.attrs.get('expert_provenance',{})
        if not provenance:raise ValueError('Missing fold-trained expert provenance')
        if max(pd.Timestamp(provenance['expert_fit_end']),pd.Timestamp(provenance['selection_end']))>env.dates[env.start_cutoff]:
            raise ValueError('Expert fit/selection sees future evaluation rows')
        for name in ['transaction_cost','max_total_allocation','max_weight_delta']:
            if provenance.get(name)!=getattr(env,name):raise ValueError('Unmatched expert accounting constraints')
        if not np.allclose(log.cost_fraction,env.transaction_cost*log.turnover,atol=1e-15):
            raise ValueError('Unmatched expert cost model')
        if not (log.protocol_version=='v1_causal').all():raise ValueError('Legacy expert log rejected')
        if not (log.fold==env.fold).all() or not (log.seed==env.seed_value).all():raise ValueError('Expert fold/seed mismatch')
        if not (pd.to_datetime(log.decision_cutoff)<pd.to_datetime(log.date)).all():raise ValueError('Invalid decision timing')
    if not ac_log.date.equals(dqn_log.date) or not ac_log.decision_cutoff.equals(dqn_log.decision_cutoff):
        raise ValueError('Expert streams are not time matched')
    expected=env.dates[env.start_cutoff+1:env.end_index+1]
    if not pd.DatetimeIndex(ac_log.date).equals(expected):raise ValueError('Unmatched environment dates')
    returns=pd.DataFrame({'AC_BASE':ac_log.net_return.to_numpy(),'DQN_BASE':dqn_log.net_return.to_numpy()})
    turnovers=pd.DataFrame({'AC_BASE':ac_log.turnover.to_numpy(),'DQN_BASE':dqn_log.turnover.to_numpy()})
    env.reset()
    for idx in range(len(ac_log)):
        alpha=ac_weight(returns,turnovers,idx,adaptive)
        target=alpha*np.asarray(ac_log.iloc[idx].executed_weights)+(1-alpha)*np.asarray(dqn_log.iloc[idx].executed_weights)
        env.step(target)
        env.rows[-1].update(ac_weight=alpha,score_history_end=str(ac_log.date.iloc[idx-1]) if idx else None,
                            baseline='HistoricalAdaptive_V1Causal' if adaptive else 'Fixed50_50_V1Causal',
                            ac_run_id=str(ac_log.run_id.iloc[0]),dqn_run_id=str(dqn_log.run_id.iloc[0]))
    return ledger_frame(env.rows)


def load_expert_run(path):
    """Reload only verified completed V1 expert runs; rounded legacy CSVs rejected."""
    from .registry import RunRegistry
    path=Path(path);metadata=RunRegistry.verify(path)
    if metadata['status']!='COMPLETE' or metadata['model'] not in {'AC','DQN'}:
        raise ValueError('A completed causal expert run is required')
    log=pd.read_csv(path/'trades.csv',float_precision='round_trip')
    for field in ['previous_weights','target_weights','executed_weights']:
        log[field]=log[field].map(json.loads)
    provenance=json.loads((path/'training.json').read_text())['provenance']
    log.attrs['expert_provenance']=dict(provenance,**{k:metadata['config']['environment'][k] for k in
        ['transaction_cost','max_total_allocation','max_weight_delta']})
    log.attrs['dataset_manifest_hash']=metadata['dataset_manifest_hash']
    return log,metadata
