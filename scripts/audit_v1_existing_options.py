"""Read-only full-file options clock/schema audit; never create proxy option features."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import pandas as pd
from training.v1.local_data import sha256,write_once
from training.v1.registry import canonical_json


def audit(path,output):
    path=Path(path);output=Path(output)
    header=pd.read_csv(path,nrows=0)
    names={c:c.strip('[] ') for c in header}
    wanted=['QUOTE_UNIXTIME','QUOTE_READTIME','QUOTE_DATE','QUOTE_TIME_HOURS','UNDERLYING_LAST',
            'EXPIRE_DATE','EXPIRE_UNIX','DTE','STRIKE','C_IV','P_IV','C_VOLUME','P_VOLUME','C_BID','C_ASK','P_BID','P_ASK']
    use=[c for c in header if names[c] in wanted]
    rows=0;dates=Counter();hours=Counter();missing=Counter();bad_clock=0;bad_dates=0;unparseable=0
    minimum={};maximum={};previous=None;ordered=True;expiry_before=0
    for chunk in pd.read_csv(path,usecols=use,chunksize=200000):
        chunk=chunk.rename(columns=names);rows+=len(chunk)
        for col in chunk:missing[col]+=int(chunk[col].isna().sum())
        dates.update(chunk.QUOTE_DATE.astype(str));hours.update(chunk.QUOTE_TIME_HOURS.astype(str))
        utc=pd.to_datetime(chunk.QUOTE_UNIXTIME,unit='s',utc=True,errors='coerce')
        local=utc.dt.tz_convert('America/New_York').dt.tz_localize(None)
        text=pd.to_datetime(chunk.QUOTE_READTIME,errors='coerce')
        reference=pd.to_datetime(chunk.QUOTE_DATE,errors='coerce')
        unparseable+=int((utc.isna()|text.isna()|reference.isna()).sum())
        bad_clock+=int((local!=text).sum());bad_dates+=int((local.dt.normalize()!=reference).sum())
        quote=chunk.QUOTE_UNIXTIME
        ordered &= bool(quote.is_monotonic_increasing and (previous is None or quote.iloc[0]>=previous))
        previous=quote.iloc[-1]
        expiry_before+=int((pd.to_datetime(chunk.EXPIRE_DATE,errors='coerce')<reference).sum())
        for col in ['STRIKE','UNDERLYING_LAST','DTE','C_IV','P_IV','C_VOLUME','P_VOLUME']:
            values=pd.to_numeric(chunk[col],errors='coerce')
            if values.notna().any():
                minimum[col]=min(minimum.get(col,float('inf')),float(values.min()))
                maximum[col]=max(maximum.get(col,float('-inf')),float(values.max()))
    digest=sha256(path)
    info=dict(path=str(path),sha256=digest,size_bytes=path.stat().st_size,rows=rows,columns=list(names.values()),
        first_date=min(dates),last_date=max(dates),observed_dates=len(dates),quote_hours=dict(hours),
        quote_clock_matches_America_New_York=bad_clock==0,clock_mismatch_rows=bad_clock,
        reference_date_mismatch_rows=bad_dates,unparseable_clock_rows=unparseable,
        quote_time_monotonic=ordered,expiry_before_quote_rows=expiry_before,missing_counts=dict(missing),
        numeric_min=minimum,numeric_max=maximum,timezone='America/New_York inferred and full-file checked; vendor not documented',
        underlying='SPY inferred from file identity; no explicit underlying ticker field',
        source_vendor='UNRECOVERED',license_or_entitlement='UNRECOVERED',delivery_timestamp='UNRECOVERED',
        open_interest='UNSUPPORTED_SCHEMA; quote size is not open interest',
        features={'SPY_put_call_volume_ratio':'PARTIALLY_SUPPORTED','SPY_ATM_put_call_ratio':'PARTIALLY_SUPPORTED',
                  'SPY_IV_skew':'PARTIALLY_SUPPORTED; historical chunk aggregation defect must be fixed in a new builder',
                  'open_interest_features':'UNSUPPORTED_SCHEMA','short_interest_vintage':'UNSUPPORTED_PROVENANCE'},
        PANEL_B_STATUS='OPTIONS_PANEL_PROVENANCE_INCOMPLETE',OPTIONS_2023_2025_STATUS='LICENSED_DATA_NOT_AVAILABLE',
        search_scope=['repository data and documented source references','ADMIN Downloads/Documents/Desktop matching option/spy/chain csv/parquet/zip/7z'],
        coverage_is_not_approved_panel=True)
    write_once(output/'OPTIONS_SOURCE_AUDIT.json',canonical_json(info))
    write_once(output/'OPTIONS_SOURCE_AUDIT.md','# Existing options audit\n\n'+canonical_json(info))
    print(json.dumps({k:info[k] for k in ['rows','first_date','last_date','observed_dates','clock_mismatch_rows','PANEL_B_STATUS','sha256']}),flush=True)
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();audit(a.input,a.output)
