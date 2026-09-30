"""Causal prospective inputs and quote-preserving options aggregation."""
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
from training.v1.acquisition import parse_raw
from training.v1.panels import adjusted_bars
from training.v1.data import technical_features, validate_index
from training.v1.local_data import sha256

RAW = Path('data/v1_external_raw/phase4_2015_2025_attempt2')


def utc(values):
    result = pd.DatetimeIndex(values)
    if result.tz is None or result.hasnans:
        raise ValueError('Explicit timezone-aware, nonmissing timestamps required')
    return result.tz_convert('UTC')


def align_events(events, decisions, columns, *, max_staleness='7D', max_observation_age='10D'):
    """Known availability only. A NaN release invalidates a value; never backfill."""
    decisions = utc(decisions)
    validate_index(decisions)
    if events.empty or 'available_at' not in events or not set(columns)<=set(events):
        raise ValueError('UNKNOWN_AVAILABILITY_OR_EMPTY_SOURCE')
    e = events.copy()
    e['available_at'] = utc(e.available_at)
    e['observation_time'] = utc(e.observation_time)
    if (e.available_at<e.observation_time).any() or e.available_at.duplicated().any():
        raise ValueError('Invalid/ambiguous availability')
    result = pd.merge_asof(pd.DataFrame({'decision_time':decisions}),
        e[['available_at','observation_time',*columns]].sort_values('available_at'),
        left_on='decision_time',right_on='available_at',direction='backward',
        tolerance=pd.Timedelta(max_staleness))
    stale = result.decision_time-result.observation_time>pd.Timedelta(max_observation_age)
    result.loc[stale,columns] = np.nan
    result.index = decisions
    if (result.available_at>result.decision_time).any():
        raise AssertionError('Future release selected')
    return result


def core_panel():
    """Recompute 48 technical features from authentic raw snapshots, never V1 results."""
    assets=[]; names=[]; sources=[]; calendar=None
    for ticker in ['SPY','SH','TLT']:
        receipt_path=RAW/'yahoo'/ticker/'receipt.json'
        receipt=json.loads(receipt_path.read_text())
        path=Path(receipt['raw_path'])
        if receipt['status']!='DOWNLOADED' or sha256(path)!=receipt['sha256']:
            raise ValueError('Unverified authentic raw source')
        raw=parse_raw('yahoo',ticker,path.read_bytes()).loc['2015-01-01':'2022-12-29']
        validate_index(raw.index)
        if (raw.index.dayofweek>=5).any():raise ValueError('Weekend market session')
        if calendar is None:calendar=raw.index
        if not raw.index.equals(calendar):raise ValueError('Missing/mismatched asset sessions; no price fill')
        bars,factor=adjusted_bars(raw)
        features=technical_features(bars).add_prefix(ticker+'_')
        names.extend(features.columns)
        features['Close_'+ticker]=bars.Close
        assets.append(features)
        sources.append(dict(symbol=ticker,status='INCLUDED_WITH_MODELED_AVAILABILITY',path=str(path),
            sha256=sha256(path),receipt=str(receipt_path),receipt_sha256=sha256(receipt_path),
            start=str(raw.index[0]),end=str(raw.index[-1]),timezone='America/New_York',
            adjustment='OHLC * AdjClose/Close; raw volume; retrieval vintage not historical revisions',
            observation_time='session close; exact historical intraday time UNKNOWN',
            available_at='ASSUMED session date 23:00 America/New_York, NOT vendor receipt',
            decision_time='session date 23:30 America/New_York',
            execution_time='following observed session CLOSE event; exact wall-clock UNKNOWN',
            retrieval_utc=receipt['retrieval_utc'],missing_price_fill='FORBIDDEN'))
    panel=pd.concat(assets,axis=1)
    good=np.isfinite(panel[names].to_numpy()).all(axis=1)
    if not good.any():raise ValueError('No finite feature rows')
    first=np.flatnonzero(good)[0]
    if not good[first:].all():raise ValueError('Internal feature gap after warmup')
    panel=panel.iloc[first:].copy()
    panel.attrs=dict(feature_cols=names,asset_cols=['Close_SPY','Close_SH','Close_TLT'])
    if len(names)!=48:raise ValueError('Feature contract changed')
    # Explicitly inventory excluded sources, without inferring availability from dates.
    for receipt_path in sorted(RAW.glob('*/*/receipt.json')):
        receipt=json.loads(receipt_path.read_text())
        symbol=receipt.get('symbol')
        if symbol in ['SPY','SH','TLT']:continue
        path=Path(receipt['raw_path']) if receipt.get('raw_path') else None
        sources.append(dict(symbol=symbol,status='EXCLUDED_CORE48_SCOPE',path=str(path),
            sha256=sha256(path) if path and path.exists() else 'UNKNOWN',
            start=receipt.get('actual_start'),end=receipt.get('actual_end'),
            timezone='UNKNOWN_OR_SOURCE_SPECIFIC',adjustment='N/A',
            observation_time='source date',available_at='UNKNOWN actual historical receipt',
            decision_time='NOT_USED',execution_time='NOT_USED'))
    for path in sorted(Path('data/external').glob('*')):
        if path.is_file() and path.suffix.lower() in ['.csv','.parquet']:
            sources.append(dict(symbol=path.stem,status='EXCLUDED_UNVERIFIED_PROVENANCE',path=str(path),
                sha256=sha256(path),start='see historical source inventory',end='see historical source inventory',
                timezone='UNKNOWN; SPY quote clock separately verified America/New_York',
                adjustment='UNKNOWN',observation_time='quote/reference date; not publication',
                available_at='UNKNOWN',decision_time='NOT_USED',execution_time='NOT_USED'))
    return panel,sources


def build_options(path, *, chunksize=500000, start='2015-01-01', end='2022-12-29', receipts=None):
    """Chunk-invariant sums/counts; raw quote clocks retained; no synthetic prices.

    receipts: optional daily Date, available_at with genuine timezone-aware delivery
    evidence. Without it, available_at remains NaT and trading eligibility is false.
    built_at is the CURRENT computation time, never historical panel availability.
    source_available_at retains the supplied daily receipt. Derived available_at is
    the maximum of all 20 receipts needed by the rolling panel; a missing receipt
    invalidates availability. Warmup/nonfinite rows cannot be eligible. This is an
    earliest-computable timestamp under negligible processing latency, not proof of
    actual historical panel completion or authentication of supplied vendor evidence.
    """
    if chunksize<1:raise ValueError('Invalid chunk size')
    header=pd.read_csv(path,nrows=0)
    rename={c:c.strip('[] ') for c in header}
    required={'QUOTE_DATE','QUOTE_UNIXTIME','C_VOLUME','P_VOLUME','C_IV','P_IV','STRIKE_DISTANCE_PCT'}
    if not required<=set(rename.values()):raise ValueError('Missing quote schema/clock')
    parts=[]
    for chunk in pd.read_csv(path,usecols=[c for c in header if rename[c] in required],chunksize=chunksize):
        chunk=chunk.rename(columns=rename)
        chunk['Date']=pd.to_datetime(chunk.QUOTE_DATE,errors='raise')
        chunk=chunk.loc[chunk.Date.between(start,end)].copy()
        if chunk.empty:continue
        chunk['quote_time']=pd.to_datetime(chunk.QUOTE_UNIXTIME,unit='s',utc=True,errors='raise')
        local_date=chunk.quote_time.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()
        if not local_date.equals(chunk.Date):raise ValueError('Quote date/UTC timezone mismatch')
        for col in ['C_VOLUME','P_VOLUME','C_IV','P_IV','STRIKE_DISTANCE_PCT']:
            chunk[col]=pd.to_numeric(chunk[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
        atm=chunk.STRIKE_DISTANCE_PCT.abs()<=.05
        chunk['ATM_P']=chunk.P_VOLUME.where(atm)
        chunk['ATM_C']=chunk.C_VOLUME.where(atm)
        g=chunk.groupby('Date',sort=True)
        output=pd.DataFrame(index=g.size().index)
        output['quote_count']=g.size()
        output['quote_time_min']=g.quote_time.min();output['quote_time_max']=g.quote_time.max()
        for col in ['C_VOLUME','P_VOLUME','C_IV','P_IV','ATM_P','ATM_C']:
            output[col+'_sum']=g[col].sum(min_count=1)
            output[col+'_count']=g[col].count()
        parts.append(output)
    if not parts:raise ValueError('No options quotes in requested interval')
    joined=pd.concat(parts)
    sums=[c for c in joined if c.endswith(('_sum','_count')) or c=='quote_count']
    daily=joined.groupby(level=0)[sums].sum(min_count=1)
    daily['quote_time_min']=joined.groupby(level=0).quote_time_min.min()
    daily['quote_time_max']=joined.groupby(level=0).quote_time_max.max()
    for col in ['C_IV','P_IV']:
        daily[col+'_mean']=daily[col+'_sum']/daily[col+'_count'].replace(0,np.nan)
    for label,numerator,denominator in [('SPY_PutCallRatio','P_VOLUME','C_VOLUME'),('SPY_ATM_PutCallRatio','ATM_P','ATM_C')]:
        daily[label]=daily[numerator+'_sum']/daily[denominator+'_sum'].replace(0,np.nan)
    daily['SPY_IVSkew']=daily.P_IV_mean-daily.C_IV_mean
    for col in ['SPY_PutCallRatio','SPY_ATM_PutCallRatio','SPY_IVSkew']:
        x=daily[col]
        daily['Options_'+col+'_Z20']=(x-x.rolling(20).mean())/(x.rolling(20).std()+1e-8)
    daily['observation_time']=daily.quote_time_max
    daily['available_at']=pd.Series(pd.NaT,index=daily.index,dtype='datetime64[ns, UTC]')
    if receipts is not None:
        r=receipts.copy();r['Date']=pd.to_datetime(r.Date)
        if r.Date.duplicated().any():raise ValueError('Duplicate daily receipt')
        r['available_at']=utc(r.available_at)
        daily['available_at']=r.set_index('Date').available_at.reindex(daily.index)
        if (daily.available_at<daily.quote_time_max).any():raise ValueError('Delivery before last quote')
    # A trailing statistic cannot be known until EVERY contributing release is known.
    # Keep the vendor receipt distinct from the panel's derived availability.
    daily['source_available_at']=daily.available_at.copy()
    dependency_times=[]
    for i in range(len(daily)):
        window=daily.source_available_at.iloc[max(0,i-19):i+1]
        dependency_times.append(window.max() if len(window)==20 and window.notna().all() else pd.NaT)
    daily['available_at']=pd.to_datetime(dependency_times,utc=True)
    daily['availability_status']=np.where(daily.available_at.notna(),'SUPPLIED_RECEIPTS_REQUIRES_PROVENANCE','UNKNOWN_OR_WARMUP')
    daily['built_at_utc']=datetime.now(timezone.utc).isoformat()
    required_features=['Options_'+col+'_Z20' for col in ['SPY_PutCallRatio','SPY_ATM_PutCallRatio','SPY_IVSkew']]
    daily['trading_eligible']=daily.available_at.notna() & np.isfinite(daily[required_features]).all(axis=1)
    return daily
