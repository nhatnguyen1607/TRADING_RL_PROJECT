"""Deterministic authoritative-source panel construction; no strategy calculations."""
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .acquisition import SYMBOLS,parse_raw
from .data import validate_index,technical_features,AvailabilityRule,align_available
from .relations import relation_context
from .local_data import sha256,write_once
from .registry import canonical_json
from .folds import Fold,fold_table
from .lockbox import guard_dates,development_dates


def adjusted_bars(frame):
    required=['Open','High','Low','Close','Adj Close','Volume']
    if not set(required)<=set(frame):raise ValueError('Authentic provider OHLCV and adjusted close required')
    raw=frame[required].astype(float)
    if not np.isfinite(raw.to_numpy()).all() or (raw[required[:-1]]<=0).any().any() or (raw.Volume<0).any():
        raise ValueError('Invalid/missing provider prices or volume; never synthesize or fill')
    tolerance=1e-6*raw.Close
    if (raw.High+tolerance<raw[['Open','Close']].max(axis=1)).any() or (raw.Low-tolerance>raw[['Open','Close']].min(axis=1)).any():
        raise ValueError('Provider OHLC inequality violated')
    factor=raw['Adj Close']/raw.Close
    if not np.isfinite(factor).all() or (factor<=0).any():raise ValueError('Impossible adjustment factor')
    out=raw[['Open','High','Low','Close','Volume']].copy()
    for col in ['Open','High','Low','Close']:out[col]=raw[col]*factor
    return out,factor


def source_quality(frame,source,symbol):
    validate_index(frame.index)
    numeric=frame.apply(pd.to_numeric,errors='coerce')
    if (numeric.isna() & frame.notna()).any().any():raise ValueError('Nonnumeric source values')
    missing=numeric.isna()
    longest={c:int(missing[c].groupby((~missing[c]).cumsum()).sum().max()) for c in numeric}
    result=dict(symbol=symbol,first=str(frame.index.min().date()),last=str(frame.index.max().date()),
        rows=len(frame),columns=list(frame),missing_count=missing.sum().to_dict(),
        missing_percentage=(missing.mean()*100).to_dict(),longest_missing_run=longest,verdict='PASS')
    if source=='yahoo':
        _,factor=adjusted_bars(frame)
        result.update(dividends=int((frame.Dividends>0).sum()),splits=int((frame['Stock Splits']>0).sum()),
            adjustment_factor_min=float(factor.min()),adjustment_factor_max=float(factor.max()),
            actions=frame.loc[(frame.Dividends>0)|(frame['Stock Splits']>0),['Dividends','Stock Splits']].reset_index().astype({'Date':str}).to_dict('records'))
        # Discontinuity diagnostics are development-only and are NOT strategy metrics.
        development=frame.loc[frame.index<'2025-01-01']
        jumps=development['Adj Close'].pct_change(fill_method=None).abs()>.25
        result['development_adjusted_price_jumps_gt_25pct']=list(development.index[jumps].astype(str))
    else:
        if np.isinf(numeric.to_numpy(float)).any():raise ValueError('Infinite context')
        if source=='cboe' and (numeric['CLOSE'].dropna()<=0).any():raise ValueError('Invalid VIX')
        if symbol=='DTWEXBGS' and (numeric[symbol].dropna()<=0).any():raise ValueError('Invalid broad dollar index')
    return result


def load_sources(raw_root,start='2015-01-01',end='2026-01-01'):
    frames={};receipts=[];quality={}
    for source in ['yahoo','cboe','fred']:
        symbols=SYMBOLS[source]
        for symbol in symbols:
            root=Path(raw_root)/source/symbol
            receipt=json.loads((root/'receipt.json').read_text())
            if receipt['status']!='DOWNLOADED':raise ValueError('Approved source incomplete: '+symbol)
            path=Path(receipt['raw_path'])
            if sha256(path)!=receipt['sha256']:raise ValueError('Raw snapshot hash mismatch')
            frame=parse_raw(source,symbol,path.read_bytes())
            frame=frame.loc[(frame.index>=start)&(frame.index<end)]
            quality[symbol]=source_quality(frame,source,symbol)
            frames[symbol]=frame;receipts.append(receipt)
    return frames,receipts,quality


def align_context(series,calendar,staleness='7D'):
    # FRED '.' means no observation/release, not a zero-valued release.
    valid=series.dropna()
    # A non-SPY-session reference is conservatively released after the next
    # session plus one lag. Latest reference wins when modeled releases coincide.
    positions=calendar.searchsorted(valid.index,side='left')+1
    events=pd.DataFrame({'observation_date':valid.index,'available_at':
        [calendar[i] if i<len(calendar) else pd.NaT for i in positions],series.name:valid.to_numpy()})
    events=events.dropna(subset=['available_at']).sort_values('observation_date').drop_duplicates('available_at',keep='last')
    out=align_available(events,calendar,calendar,AvailabilityRule(publication_verified=True,max_staleness=staleness),[series.name])
    # Explicit modeled provenance overrides the low-level supplied-timestamp marker.
    out['availability_provenance']='MODELED_NEXT_SPY_SESSION_NOT_VERIFIED_PUBLICATION'
    return out


def align_h10(series,calendar):
    """H10: previous week's observations released Monday16:15 ET (federal
    holiday -> following business day). Add one SPY session after that release.
    This is a documented schedule model, not a historical release-vintage archive.
    """
    from pandas.tseries.holiday import USFederalHolidayCalendar
    valid=series.dropna()
    holidays=set(USFederalHolidayCalendar().holidays(valid.index.min(),calendar.max()+pd.Timedelta(days=14)))
    release_days=[]
    for day in valid.index:
        release=day.normalize()+pd.Timedelta(days=7-day.weekday())
        while release.weekday()>=5 or release in holidays:release+=pd.Timedelta(days=1)
        release_days.append(release)
    positions=calendar.searchsorted(pd.DatetimeIndex(release_days),side='right')
    events=pd.DataFrame({'observation_date':valid.index,'available_at':
        [calendar[i] if i<len(calendar) else pd.NaT for i in positions],series.name:valid.to_numpy()})
    events=events.dropna(subset=['available_at']).sort_values('observation_date').drop_duplicates('available_at',keep='last')
    out=align_available(events,calendar,calendar,AvailabilityRule(publication_verified=True,max_staleness='7D'),[series.name])
    out['availability_provenance']='MODELED_H10_WEEKLY_RELEASE_PLUS_ONE_SPY_SESSION'
    return out


def construct_panel(frames):
    calendar=validate_index(frames['SPY'].index)
    out={};contracts=[];features=[]
    def register(name,source,transformation,lag=0,fill='NONE',stale='NONE',group='MARKET'):
        contracts.append(dict(column=name,raw_source=source,transformation=transformation,lag_sessions=lag,fill_policy=fill,max_staleness=stale,group=group))
    adjusted={}
    for symbol in SYMBOLS['yahoo']:
        frame=frames[symbol]
        if not calendar.equals(frame.index):raise ValueError('ETF missing/different SPY sessions: '+symbol)
        bars,factor=adjusted_bars(frame);adjusted[symbol]=bars
        for col in frame:
            name=f'{symbol}_raw_{col.replace(" ","_")}'
            out[name]=frame[col];register(name,symbol,'PROVIDER_RETURNED_UNMODIFIED',group='RAW_AUDIT')
        out[symbol+'_adjustment_factor']=factor
        register(symbol+'_adjustment_factor',symbol,'Adj Close / Close',group='RAW_AUDIT')
        for col in bars:
            name=f'{symbol}_adjusted_{col}'
            out[name]=bars[col];register(name,symbol,'Raw OHLC * AdjClose/Close; provider Volume unchanged')
        if symbol in ['SPY','SH','TLT']:
            out['Close_'+symbol]=bars.Close;register('Close_'+symbol,symbol,'ADJUSTED_CLOSE_EXECUTION_TOTAL_RETURN_APPROXIMATION')
            tech=technical_features(bars)
            for col in tech:
                name=symbol+'_'+col;out[name]=tech[col];features.append(name)
                register(name,symbol,'LEGACY_TECHNICAL_FORMULA_ON_ADJUSTED_OHLCV',group='TECHNICAL')
        else:
            series=bars.Close.pct_change(fill_method=None).rename(symbol+'_credit_return')
            aligned=align_context(series,calendar)
            out[series.name]=aligned[series.name];features.append(series.name)
            out[symbol+'_available_at']=aligned.available_at
            register(series.name,symbol,'ADJUSTED_CLOSE_RETURN_THEN_AVAILABILITY_ALIGNMENT',1,'BACKWARD_ASOF_VALID_RELEASE','7D','CREDIT')
            register(symbol+'_available_at',symbol,'MODELED_NEXT_SESSION_TIMESTAMP',1,group='AVAILABILITY_AUDIT')
    for symbol in ['VIX','DGS2','DGS10','DTWEXBGS']:
        name='CBOE_VIX' if symbol=='VIX' else symbol
        series=frames[symbol]['CLOSE' if symbol=='VIX' else symbol].rename(name)
        aligned=align_h10(series,calendar) if symbol=='DTWEXBGS' else align_context(series,calendar)
        out[name]=aligned[name];features.append(name)
        out[name+'_available_at']=aligned.available_at
        group='VOLATILITY' if symbol=='VIX' else 'USD' if symbol=='DTWEXBGS' else 'RATES'
        lag='1_SPY_SESSION_AFTER_H10_WEEKLY_PUBLICATION' if symbol=='DTWEXBGS' else 1
        register(name,symbol,'LEVEL_BACKWARD_ASOF_ON_MODELED_AVAILABILITY',lag,'BACKWARD_ASOF_VALID_RELEASE','7D',group)
        register(name+'_available_at',symbol,'MODELED_H10_WEEKLY_PUBLICATION' if symbol=='DTWEXBGS' else 'MODELED_NEXT_SESSION_TIMESTAMP',lag,group='AVAILABILITY_AUDIT')
    out=pd.DataFrame(out,index=calendar)
    out['DGS10_minus_DGS2']=out.DGS10-out.DGS2;features.append('DGS10_minus_DGS2')
    register('DGS10_minus_DGS2','DGS10,DGS2','ALIGNED_DGS10_MINUS_ALIGNED_DGS2_PERCENTAGE_POINTS',1,'AS_COMPONENTS','7D','RATES')
    rel=relation_context(out[['Close_SPY','Close_SH','Close_TLT']])
    for col in rel:
        out[col]=rel[col];features.append(col)
        register(col,'SPY,SH,TLT','TRAILING60_MIN20_CHANGE20_DOWNSIDE_MIN5',group='RELATIONS')
    eligible=pd.Series(np.isfinite(out[features].to_numpy(float)).all(axis=1),index=out.index)
    if not eligible.any():raise ValueError('No eligible common feature rows')
    first=int(np.flatnonzero(eligible)[0])
    if not eligible.iloc[first:].all():raise ValueError('Internal missing feature sessions require an explicit revised panel policy')
    panel=out.iloc[first:].copy()
    panel['partition']=np.where(panel.index.year==2025,'FINAL_LOCKBOX_2025','DEVELOPMENT')
    register('partition','SPY_CALENDAR','2025_LOCKBOX_OTHER_DEVELOPMENT',group='GOVERNANCE')
    panel.attrs=dict(asset_cols=['Close_SPY','Close_SH','Close_TLT'],feature_cols=features,options_enabled=False,
                     adjustment_policy='YAHOO_ADJCLOSE_RATIO',lockbox='FINAL_LOCKBOX_2025')
    return panel,pd.DataFrame(contracts),out.index[:first]


def year_folds(index,first_test_year=2020,last_test_year=2024):
    index=validate_index(index);guard_dates(index)
    folds=[]
    for year in range(first_test_year,last_test_year+1):
        train=index[index.year<year-1];val=index[index.year==year-1];test=index[index.year==year]
        if len(train)<700 or len(val)<200 or len(test)<200:continue
        folds.append(Fold(len(folds),train[0],train[-1],val[0],val[-1],test[0],test[-1],len(train),len(val),len(test)))
    if not folds:raise ValueError('Insufficient authenticated development coverage')
    return fold_table(folds)


def parquet_bytes(panel):
    buffer=io.BytesIO();panel.to_parquet(buffer,engine='pyarrow',compression=None,index=True)
    return buffer.getvalue()


def save_panel(panel,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=parquet_bytes(panel)
    if path.exists():
        if path.read_bytes()!=payload:raise FileExistsError('Processed panel differs; choose a new snapshot version')
    else:
        with path.open('xb') as f:f.write(payload)
    return sha256(path)


def load_panel(path,*,start=None,end=None,allow_lockbox=False):
    if Path(str(path)+'.superseded.json').exists():raise ValueError('Superseded research panel; use ACTIVE_DATASET.json')
    if start is not None:guard_dates([start],allow_lockbox=allow_lockbox)
    if end is not None:guard_dates([end],allow_lockbox=allow_lockbox)
    panel=pd.read_parquet(path)
    if not allow_lockbox:panel=panel.loc[panel.index<'2025-01-01']
    panel=panel.loc[start:end]
    guard_dates(panel.index,allow_lockbox=allow_lockbox)
    return panel


def load_active_panel(*,manifest='artifacts/upgrade_v1/data_manifest/ACTIVE_DATASET.json',
                      start=None,end=None,allow_lockbox=False):
    active=json.loads(Path(manifest).read_text())
    if active['panel_a_status']!='READY':raise ValueError('Primary data gate is not ready')
    if sha256(active['panel_path'])!=active['panel_sha256']:raise ValueError('Frozen panel hash mismatch')
    if sha256(active['manifest_path'])!=active['manifest_sha256']:raise ValueError('Frozen manifest hash mismatch')
    return load_panel(active['panel_path'],start=start,end=end,allow_lockbox=allow_lockbox)
