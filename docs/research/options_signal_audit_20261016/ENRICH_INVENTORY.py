"""Read only date columns of small known local sources; never parse lockbox prices."""
import argparse,json,time
from pathlib import Path
import pandas as pd
from training.v1.local_data import sha256
from training.repair.options_cap_study import write
from docs.research.options_signal_audit_20261016.DIAGNOSE import DOC

def run(out):
    start=time.perf_counter();path=out/'DATA_INVENTORY.csv';x=pd.read_csv(path,keep_default_na=False);before=sha256(path);checks=[]
    x=x.replace({'':'UNKNOWN','UNKNOWN..UNKNOWN':'UNKNOWN','GENERATED_ARTIFACT_NOT_NEW_VENDOR_SOURCE':'ARTIFACT_ORIGIN_UNRESOLVED_UNLESS_REFERENCED'})
    for name in ['EMB_data.csv','HYG_data.csv','LQD_data.csv','TLT_data.csv','SPY_price_from_options.csv','sh_eod_2015_2023.csv','options_features_daily.csv']:
        p=Path('data/external')/name;assert p.stat().st_size<3_000_000
        with p.open(encoding='utf-8-sig') as stream:header=stream.readline()
        sep=';' if header.count(';')>header.count(',') else ','
        d=pd.read_csv(p,usecols=[0],sep=sep);dates=pd.to_datetime(d.iloc[:,0],errors='coerce',format='mixed',dayfirst=sep==';').dropna()
        assert len(dates)>0 and dates.max()<pd.Timestamp('2025-01-01')
        h=sha256(p);mask=x.sha256==h
        x.loc[mask,'coverage']=f'{dates.min()}..{dates.max()} (date-column-only check; {len(dates)} valid dates)'
        x.loc[mask,'time_columns']=f'{d.columns[0]} (first CSV field contains session dates; invalid header rows excluded)'
        x.loc[mask,'evidence']=x.loc[mask,'evidence']+';'+str(out/'DATE_COLUMN_RECEIPT.json')
        if name=='options_features_daily.csv':x.loc[mask,'original_source']='DERIVED_LOCAL_OPTIONS_PANEL; upstream vendor unresolved'
        checks.append(dict(path=str(p),sha256=h,date_column=str(d.columns[0]),start=str(dates.min()),end=str(dates.max()),dates=len(dates),matching_file_copies=int(mask.sum())))
    # Only same-hash source duplicates inherit checked coverage; filenames alone are insufficient.
    path.write_text(x.to_csv(index=False),encoding='utf-8',newline='')
    write(out/'DATE_COLUMN_RECEIPT.json',dict(input_inventory_hash=before,output_inventory_hash=sha256(path),seconds=time.perf_counter()-start,
        checks=checks,scope='Only first date column in seven small existing local source CSVs; no OHLC/features/outcomes evaluated; no2025 dates',
        classification_fix='Unreferenced artifact origin is unresolved, not automatically a generated derivative'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DOC);a=p.parse_args();run(a.output)
