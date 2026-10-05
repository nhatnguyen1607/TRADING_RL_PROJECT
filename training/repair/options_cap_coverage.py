"""Supplement 2023 decision-day QA with exact execution-window/context QA."""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import options_assumed as o
from training.repair.data import adjusted_bars,technical_features
from training.repair.options_cap_study import write,csv
from training.v1.local_data import sha256

def audit(root):
    started=time.perf_counter();assets=[];calendar=None
    for symbol in ['SPY','SH','TLT']:
        path=o.RAW/'yahoo'/symbol/'response.json'
        raw=o.parse_raw('yahoo',symbol,path.read_bytes()).loc['2015-01-01':'2023-12-29']
        if calendar is None:calendar=raw.index
        assert raw.index.equals(calendar)
        bars,_=adjusted_bars(raw);assets.append(technical_features(bars).add_prefix(symbol+'_'))
    price_features=pd.concat(assets,axis=1)
    execution=calendar[calendar.year==2023];positions=calendar.get_indexer(execution)
    decision=calendar[positions-1]
    # Include 30 historical state rows before the first decision, not just
    # calendar-year decisions. This is data QA, never policy evaluation.
    context=calendar[positions[0]-31:positions[-1]]
    daily=o.build_options(Path('data/external/spy_eod_total.csv'),end='2023-12-29')
    aligned,_=o.align_assumed(daily,calendar,context)
    assert np.isfinite(price_features.loc[context]).all().all()
    assert np.isfinite(aligned[o.OPTIONS]).all().all()
    selected=aligned.loc[decision].copy();selected['execution_session']=execution
    assert (selected.index<selected.execution_session).all()
    csv(root/'2023_EXECUTION_AVAILABILITY_QA.csv',selected.reset_index())
    write(root/'2023_EXECUTION_QA.json',dict(status='DATA_READY_UNDER_ASSUMPTION_NOT_INDEPENDENT',finished_at=o.now(),seconds=time.perf_counter()-started,
        execution_start=str(execution[0]),execution_end=str(execution[-1]),execution_sessions=len(execution),
        decision_start=str(decision[0]),decision_end=str(decision[-1]),state_context_start=str(context[0]),
        all_51_features_finite_in_state_context=True,maximum_quote_age_days=int((selected.index.to_series()-selected.quote_session).dt.days.max()),
        timeline_sha256=sha256(root/'2023_EXECUTION_AVAILABILITY_QA.csv'),strategy_evaluations=0,lockbox_2025='CLOSED'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);audit(p.parse_args().output)
