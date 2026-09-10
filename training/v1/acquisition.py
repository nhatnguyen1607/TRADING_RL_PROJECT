"""Allowlisted public-source retrieval. Raw response bodies are never transformed."""
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import uuid
import pandas as pd
import requests
from .local_data import sha256, write_once
from .registry import canonical_json

SYMBOLS={'yahoo':('SPY','SH','TLT','HYG','LQD','EMB'),
         'cboe':('VIX',),'fred':('DGS2','DGS10','DTWEXBGS'),'fed':('H10_POLICY',)}
CBOE_URL='https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv'


def request_spec(source,symbol,start,end):
    lo,hi=pd.Timestamp(start),pd.Timestamp(end)
    if lo>=hi or lo.tz is not None or hi.tz is not None:raise ValueError('Explicit ordered date bounds required')
    if source not in SYMBOLS or symbol not in SYMBOLS[source]:raise ValueError('Source/symbol not approved')
    if source=='yahoo':
        return f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}',dict(
            period1=int(lo.tz_localize('UTC').timestamp()),period2=int(hi.tz_localize('UTC').timestamp()),
            interval='1d',events='div,splits,capitalGains',includeAdjustedClose='true',includePrePost='false')
    if source=='cboe':return CBOE_URL,{}
    if source=='fed':return 'https://www.federalreserve.gov/releases/h10/default.htm',{}
    return 'https://fred.stlouisfed.org/graph/fredgraph.csv',dict(id=symbol,cosd=str(lo.date()),coed=str((hi-pd.Timedelta(days=1)).date()))


def parse_raw(source,symbol,body):
    if source=='yahoo':
        chart=json.loads(body)['chart']
        if chart.get('error') or not chart.get('result'):raise ValueError('Yahoo returned no valid chart')
        result=chart['result'][0]
        if result['meta']['symbol']!=symbol:raise ValueError('Yahoo symbol mismatch')
        dates=pd.to_datetime(result['timestamp'],unit='s',utc=True).tz_convert(result['meta']['exchangeTimezoneName']).tz_localize(None).normalize()
        quotes=result['indicators']['quote'][0]
        frame=pd.DataFrame({k.title():v for k,v in quotes.items()},index=dates)
        frame['Adj Close']=result['indicators']['adjclose'][0]['adjclose']
        for name,event,field in [('Dividends','dividends','amount'),('Stock Splits','splits','splitRatio'),('Capital Gains','capitalGains','amount')]:
            frame[name]=0.
            for item in result.get('events',{}).get(event,{}).values():
                day=pd.Timestamp(item['date'],unit='s',tz='UTC').tz_convert(result['meta']['exchangeTimezoneName']).tz_localize(None).normalize()
                value=item[field]
                if event=='splits':
                    numerator,denominator=value.split(':');value=float(numerator)/float(denominator)
                if day in frame.index:frame.loc[day,name]=value
        frame.index.name='Date'
        return frame
    frame=pd.read_csv(io.BytesIO(body),na_values=['.'])
    date_col='DATE' if source=='cboe' else frame.columns[0]
    frame[date_col]=pd.to_datetime(frame[date_col],format='%m/%d/%Y' if source=='cboe' else '%Y-%m-%d')
    return frame.set_index(date_col).rename_axis('Date')


def fetch(source,symbol,start,end,output):
    url,params=request_spec(source,symbol,start,end)
    root=Path(output)/source/symbol
    root.mkdir(parents=True,exist_ok=False)
    receipt=dict(source_name=source,symbol=symbol,source_url=url,series_id=symbol if source=='fred' else None,
        retrieval_utc=datetime.now(timezone.utc).isoformat(),requested_start=start,requested_end=end,
        end_exclusive=True,library='requests',library_version=requests.__version__,parameters=params,
        status='FAILED',actual_start=None,actual_end=None,rows=0,columns=[],sha256=None,size_bytes=0,
        etag=None,last_modified=None,raw_path=None)
    try:
        response=requests.get(url,params=params,timeout=45,headers={'User-Agent':'Mozilla/5.0 RLResearchSnapshot/1.0'},allow_redirects=False)
        raw=root/('response.json' if source=='yahoo' else 'response.html' if source=='fed' else 'response.csv')
        with raw.open('xb') as f:f.write(response.content)
        receipt.update(source_url=response.url,http_status=response.status_code,etag=response.headers.get('ETag'),
            last_modified=response.headers.get('Last-Modified'),raw_path=str(raw),sha256=sha256(raw),size_bytes=raw.stat().st_size)
        response.raise_for_status()
        if response.is_redirect:raise ValueError('Redirect requires explicit source review')
        if source=='fed':
            if b'4:15' not in response.content or b'previous business week' not in response.content:
                raise ValueError('Expected H10 publication policy not found')
            receipt.update(status='DOWNLOADED',columns=['HTML_RELEASE_POLICY'],rows=0)
            write_once(root/'receipt.json',canonical_json(receipt))
            return receipt
        frame=parse_raw(source,symbol,response.content)
        selected=frame.loc[(frame.index>=start)&(frame.index<end)]
        if selected.empty:raise ValueError('No observations in requested interval')
        receipt.update(status='DOWNLOADED',actual_start=str(selected.index.min().date()),actual_end=str(selected.index.max().date()),
            rows=len(selected),columns=list(frame),raw_rows=len(frame),raw_start=str(frame.index.min().date()),raw_end=str(frame.index.max().date()))
    except Exception as exc:
        receipt['error']=f'{type(exc).__name__}: {exc}'
    write_once(root/'receipt.json',canonical_json(receipt))
    return receipt


def collect_receipts(root,output):
    rows=[json.loads(p.read_text()) for p in sorted(Path(root).rglob('receipt.json'))]
    write_once(Path(output)/'DOWNLOAD_RECEIPT.json',canonical_json(rows))
    csv_rows=[{k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows]
    write_once(Path(output)/'DOWNLOAD_RECEIPT.csv',pd.DataFrame(csv_rows).to_csv(index=False,lineterminator='\n'))
    return rows
