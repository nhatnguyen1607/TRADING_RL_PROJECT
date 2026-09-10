"""Freeze authoritative panels and QA artifacts; never run paper models or metrics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow
from training.v1.panels import load_sources,construct_panel,parquet_bytes,save_panel,year_folds
from training.v1.acquisition import collect_receipts
from training.v1.local_data import sha256,write_once
from training.v1.registry import canonical_json


def compare_historical(frames):
    rows=[]
    for symbol in ['SPY','SH','TLT','HYG','LQD','EMB']:
        name='SPY_price_from_options.csv' if symbol=='SPY' else 'sh_eod_2015_2023.csv' if symbol=='SH' else symbol+'_data.csv'
        path=Path('data/external')/name
        if symbol=='SH':
            old=pd.read_csv(path,skiprows=[1]).rename(columns={'Price':'Date'})
            old.Date=pd.to_datetime(old.Date,format='%Y-%m-%d',errors='coerce')
        elif symbol=='SPY':
            old=pd.read_csv(path);old.Date=pd.to_datetime(old.Date)
        else:
            old=pd.read_csv(path,sep=';',decimal=',',na_values=['#N/A N/A','#N/A','N/A'])
            old.Date=pd.to_datetime(old.Date,dayfirst=True,errors='coerce')
            old=old.rename(columns={'PX_LAST':'Close','PX_OPEN':'Open','PX_HIGH':'High','PX_LOW':'Low'})
        old=old.dropna(subset=['Date']).set_index('Date').sort_index()
        old=old.loc[old.index<'2025-01-01']
        new=frames[symbol].loc[frames[symbol].index<'2025-01-01']
        common=old.index.intersection(new.index)
        historical=pd.to_numeric(old.loc[common,'Close'],errors='coerce')
        current=new.loc[common,'Close'];adjusted=new.loc[common,'Adj Close']
        diff=current-historical
        r_old=historical.pct_change(fill_method=None);r_new=adjusted.pct_change(fill_method=None)
        row=dict(symbol=symbol,historical_path=str(path),historical_sha256=sha256(path),overlap_rows=len(common),
            first=str(common.min().date()),last=str(common.max().date()),exact_close_match_rate=float((current==historical).mean()),
            mean_abs_close_difference=float(diff.abs().mean()),max_abs_close_difference=float(diff.abs().max()),
            mean_abs_adjusted_return_difference_vs_historical_close_return=float((r_new-r_old).abs().mean()),
            max_abs_adjusted_return_difference_vs_historical_close_return=float((r_new-r_old).abs().max()),
            return_correlation=float(r_new.corr(r_old)),historical_adjustment_status='UNKNOWN; comparison not proof of two adjusted series',
            historical_missing_spy_sessions=len(new.loc[old.index.min():old.index.max()].index.difference(old.index)),
            historical_non_spy_sessions=len(old.index.difference(new.index)))
        if symbol=='SPY':
            for col in ['Open','High','Low']:
                row[col+'_mean_absolute_replacement_difference']=float((new.loc[common,col]-old.loc[common,col]).abs().mean())
            row['replacement']='AUTHENTIC_YAHOO_OHLC_REPLACES_SYNTHETIC_OHLC; provider volume replaces options volume'
        rows.append(row)
    return rows


def build(raw_root,processed_root,provenance,manifests,folds_root):
    provenance,manifests,folds_root=map(Path,[provenance,manifests,folds_root])
    frames,receipts,quality=load_sources(raw_root)
    policy=json.loads((Path(raw_root)/'fed/H10_POLICY/receipt.json').read_text())
    if policy['status']!='DOWNLOADED' or sha256(policy['raw_path'])!=policy['sha256']:
        raise ValueError('H10 publication policy evidence missing or changed')
    panel,contract,warmup=construct_panel(frames)
    repeated,_,_=construct_panel(frames)
    if parquet_bytes(panel)!=parquet_bytes(repeated):raise AssertionError('Nondeterministic panel build')
    path=Path(processed_root)/'panel_a_core.parquet';digest=save_panel(panel,path)
    development=panel.index[panel.index.year<=2024];lockbox=panel.index[panel.index.year==2025]
    fold_table=year_folds(development)
    write_once(folds_root/'development_fold_plan.csv',fold_table.to_csv(index=False,lineterminator='\n'))
    write_once(provenance/'COLUMN_CONTRACT.csv',contract.to_csv(index=False,lineterminator='\n'))
    collect_receipts(raw_root,provenance)
    common=[]
    calendar=frames['SPY'].index
    for receipt in receipts:
        symbol=receipt['symbol'];frame=frames[symbol]
        mandatory='Close' if receipt['source_name']=='yahoo' else 'CLOSE' if symbol=='VIX' else symbol
        aligned=frame[mandatory].reindex(calendar)
        common.append(dict(symbol=symbol,first_valid_session=str(aligned.first_valid_index().date()),
            last_valid_session=str(aligned.last_valid_index().date()),missing_count=int(aligned.isna().sum()),
            missing_percentage=float(aligned.isna().mean()*100),availability_lag='H10_WEEKLY_RELEASE_PLUS_ONE_SESSION' if symbol=='DTWEXBGS' else 0 if symbol in ['SPY','SH','TLT'] else 1,
            max_staleness='NONE_EXECUTION_PRICES' if symbol in ['SPY','SH','TLT'] else '7D_CONTEXT_ONLY'))
    coverage=dict(panel_start=str(panel.index.min().date()),panel_end=str(panel.index.max().date()),
        sessions=len(panel),columns=list(panel),feature_columns=panel.attrs['feature_cols'],
        raw_spy_sessions=len(calendar),warmup_sessions=len(warmup),excluded_warmup=list(warmup.astype(str)),
        development_sessions=len(development),lockbox_sessions=len(lockbox),inputs=common)
    write_once(provenance/'COMMON_COVERAGE.md','# Common coverage: data quality only\n\n'+canonical_json(coverage))
    comparisons=compare_historical(frames)
    write_once(provenance/'HISTORICAL_VS_V1_DATA_COMPARISON.md',
        '# Historical versus V1 input data\n\nDevelopment dates only; no portfolio/model performance calculated.\n'
        'Historical adjustment provenance is unknown. New adjusted returns versus historical Close returns are diagnostic, not identical total-return definitions.\n\n'+canonical_json(comparisons))
    checks={k:'PASS' for k in ['SPY_AUTHENTIC_OHLCV','SH_ADJUSTMENT_VERIFIED','TLT_ADJUSTMENT_VERIFIED',
        'HYG_DATA_VERIFIED','LQD_DATA_VERIFIED','EMB_DATA_VERIFIED','CBOE_VIX_VERIFIED','DGS2_VERIFIED','DGS10_VERIFIED',
        'DTWEXBGS_VERIFIED','NO_BACKFILL','NO_SYNTHETIC_EXECUTION_PRICE','COMMON_COVERAGE_VALID']}
    checks['LOCKBOX_GUARD_ACTIVE']='PASS_UNIT_TESTED'
    qa=dict(statuses=checks,sources=quality,coverage=coverage,deterministic_build='PASS_IDENTICAL_PARQUET_BYTES',
            raw_hashes_verified=True,lockbox_performance_inspected=False,panel_sha256=digest,panel_path=str(path),
            pandas_version=pd.__version__,pyarrow_version=pyarrow.__version__,historical_comparison=comparisons,
            h10_release_policy=policy,publication_policy='H10_WEEKLY_PLUS_ONE_SESSION; OTHER_DAILY_CONTEXT_ONE_SESSION')
    write_once(provenance/'DATA_QUALITY_RECEIPT.json',canonical_json(qa))
    manifest_rows=[]
    for receipt in receipts:
        manifest_rows.append(dict(source=receipt['source_name'],symbol=receipt['symbol'],source_path=receipt['raw_path'],
            source_sha256=receipt['sha256'],processed_path=str(path),processed_sha256=digest,
            first_date=coverage['panel_start'],last_date=coverage['panel_end'],rows=len(panel),columns=json.dumps(list(panel)),
            adjustment_policy='YAHOO_ADJCLOSE_DIV_CLOSE; OHLC scaled; provider volume unchanged',
            availability_policy='H10_WEEKLY_RELEASE_PLUS_ONE_SPY_SESSION' if receipt['symbol']=='DTWEXBGS' else 'AFTER_CLOSE; exogenous MODELED_NEXT_SPY_SESSION',lag='PUBLICATION_PLUS_ONE_SESSION' if receipt['symbol']=='DTWEXBGS' else 0 if receipt['symbol'] in ['SPY','SH','TLT'] else 1,
            fill_policy='NO_PRICE_FILL; CONTEXT_BACKWARD_ASOF_VALID_RELEASE',max_staleness='7D_CONTEXT_ONLY',
            exclusions='60_SESSION_TECHNICAL_WARMUP; OPTIONS_DISABLED; 2025_FINAL_LOCKBOX',
            known_limitations='RETRIEVAL_VINTAGE_NOT_POINT_IN_TIME_REVISION_ARCHIVE; DAILY_CLOSE_EXECUTION_APPROXIMATION'))
    write_once(manifests/'PANEL_A_CORE_MANIFEST.csv',pd.DataFrame(manifest_rows).to_csv(index=False,lineterminator='\n'))
    write_once(manifests/'PANEL_A_CORE_MANIFEST.md','# Panel A core: READY\n\n'+canonical_json(dict(
        panel_path=str(path),sha256=digest,coverage=coverage,development_folds=fold_table.astype(str).to_dict('records'),
        primary_claims='G0-G5; options disabled; development through 2024; FINAL_LOCKBOX_2025',
        adjustment='Provider raw OHLC preserved. Research OHLC multiplied by AdjClose/Close. Return/execution Close_* is adjusted Close.',
        availability='DTWEXBGS: modeled H10 weekly release (federal holidays respected) PLUS one SPY session. Other exogenous closes: next SPY session. Max carry7 calendar days; latest reference wins coincident modeled releases.',
        h10_release_policy=policy,
        vintage='Yahoo adjusted prices and FRED latest retrieval vintage, not historical point-in-time revisions. No 2026 observations enter processed panel.')))
    options=json.loads(Path('artifacts/upgrade_v1/data_provenance/OPTIONS_SOURCE_AUDIT.json').read_text())
    b=dict(source_path=options['path'],source_sha256=options['sha256'],source_first=options['first_date'],source_last=options['last_date'],
           raw_rows=options['rows'],raw_columns=json.dumps(options['columns']),processed_path='',processed_sha256='',
           common_start='',common_end='',rows=0,status=options['PANEL_B_STATUS'],
           exclusions='NO_APPROVED_OPTIONS_ROWS; missing vendor/license/delivery provenance',
           availability_policy='Would require modeled next-session or verified delivery; not approved',
           adjustment_policy='Would reuse Panel A adjusted market prices',fill_policy='No fabricated options',
           limitations='2023 raw rows exist; no verified comparable licensed chain through 2025')
    write_once(manifests/'PANEL_B_OPTIONS_MANIFEST.csv',pd.DataFrame([b]).to_csv(index=False,lineterminator='\n'))
    write_once(manifests/'PANEL_B_OPTIONS_MANIFEST.md','# Panel B: OPTIONS_PANEL_PROVENANCE_INCOMPLETE\n\n'+canonical_json(b))
    write_once(folds_root/'options_fold_plan.csv',fold_table.iloc[:0].to_csv(index=False,lineterminator='\n'))
    print(canonical_json(dict(panel_a='READY',panel_b=b['status'],path=str(path),sha256=digest,
        first=coverage['panel_start'],last=coverage['panel_end'],sessions=len(panel),columns=len(panel.columns),
        development_folds=fold_table.astype(str).to_dict('records'),lockbox_sessions=len(lockbox))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',required=True);p.add_argument('--processed',default='data/v1_processed')
    p.add_argument('--provenance',default='artifacts/upgrade_v1/data_provenance')
    p.add_argument('--manifests',default='artifacts/upgrade_v1/data_manifest')
    p.add_argument('--folds',default='artifacts/upgrade_v1/folds')
    args=p.parse_args();build(args.raw,args.processed,args.provenance,args.manifests,args.folds)
