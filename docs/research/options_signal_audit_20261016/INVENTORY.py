"""File inventory and provenance metadata only. Lockbox payloads are never opened."""
import argparse,hashlib,json,re,time
from pathlib import Path
import pandas as pd
from training.repair.options_cap_study import write,csv

DOC=Path('docs/research/options_signal_audit_20261016')
SKIP={'.git','venv','.venv','__pycache__','.agents','.codex','.aws','.pytest_cache'}
ROOTS={'data','artifacts','results','models','reports','archived_runs'}
ARTIFACT_EXT={'.csv','.parquet','.pt','.pth','.pkl','.npz','.npy','.xlsx','.docx','.zip','.json','.log'}
UNKNOWN='UNKNOWN'

def filesystem_path(p):
    import os
    return Path('\\\\?\\'+str(p.absolute())) if os.name=='nt' else p

def digest(p):
    h=hashlib.sha256()
    with filesystem_path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def closed(p):
    s=str(p).replace('\\','/').lower()
    return 'lockbox' in s or ('2025' in s and 'phase4_2015_2025_attempt' not in s)

def norm(p):return str(Path(str(p).replace('\\','/')))

def run(out):
    started=time.perf_counter();files=[]
    # Filename inventory over repo; skip environments/control/private caches, never follow symlinks.
    import os
    for root,dirs,names in os.walk('.'):
        dirs[:]=[d for d in dirs if d not in SKIP and not (Path(root)/d).is_symlink()]
        for name in names:
            p=Path(root)/name
            if DOC==p or DOC in p.parents or out==p or out in p.parents or p.is_symlink():continue
            if p.parts[0] in ROOTS or p.suffix.lower() in ARTIFACT_EXT:files.append(p)
    files=sorted(set(files));mapping={};recorded={};metadata={};parsed=[]
    def collect(obj,evidence):
        if isinstance(obj,dict):
            path=obj.get('path',obj.get('raw_path',obj.get('checkpoint')))
            h=obj.get('sha256',obj.get('checkpoint_hash'))
            if isinstance(path,str) and isinstance(h,str) and re.fullmatch('[0-9a-fA-F]{64}',h):
                key=norm(path);recorded[key]=(h,evidence);mapping.setdefault(key,[]).append((obj,evidence))
            for k,v in obj.items():
                if isinstance(v,str) and re.fullmatch('[0-9a-fA-F]{64}',v) and ('/' in k or '\\' in k):recorded[norm(k)]=(v,evidence)
                elif isinstance(v,(dict,list)):collect(v,evidence)
        elif isinstance(obj,list):
            for x in obj:collect(x,evidence)
    for p in files:
        if p.suffix!='.json' or closed(p) or filesystem_path(p).stat().st_size>8_000_000:continue
        if not re.search('manifest|receipt|audit|source|provenance|registry|split|config|identity',p.name,re.I):continue
        # No parsing of price response, logs, model bytes, cookies, or strategy results.
        try:obj=json.loads(filesystem_path(p).read_text(encoding='utf-8-sig'))
        except (UnicodeError,ValueError,OSError):continue
        collect(obj,str(p));metadata[str(p)]=obj;parsed.append(str(p))
    rows=[];hashbytes=0
    source_refs=json.loads(Path('docs/research/options_assumed_20261003/SOURCES.json').read_text())
    for obj in source_refs:mapping.setdefault(norm(obj['path']),[]).insert(0,(obj,'docs/research/options_assumed_20261003/SOURCES.json'))
    for index,p in enumerate(files):
        key=str(p);size=filesystem_path(p).stat().st_size;is_closed=closed(p)
        h,he=recorded.get(key,(UNKNOWN,UNKNOWN))
        if not is_closed:
            actual=digest(p);hashbytes+=size;h=actual;hashstatus='FRESH_SHA256_OPAQUE_BYTES'
        else:hashstatus='RECORDED_NOT_REOPENED' if h!=UNKNOWN else 'UNKNOWN_CLOSED_NOT_READ'
        refs=mapping.get(key,[]);receipt=p.parent/'receipt.json';r=metadata.get(str(receipt),{})
        if not isinstance(r,dict):r={}
        origin=r.get('source_name',UNKNOWN);url=r.get('source_url',UNKNOWN);acq=r.get('retrieval_utc',UNKNOWN)
        coverage=r.get('actual_start',r.get('raw_start',UNKNOWN))+'..'+r.get('actual_end',r.get('raw_end',UNKNOWN)) if isinstance(r.get('actual_start',r.get('raw_start',UNKNOWN)),str) else UNKNOWN
        timecols=UNKNOWN;delivery=UNKNOWN;revision=UNKNOWN;license_=UNKNOWN;usage=UNKNOWN;ev=[]
        if r:ev.append(str(receipt))
        for obj,evidence in refs:
            ev.append(evidence)
            if coverage=='UNKNOWN..UNKNOWN' or coverage==UNKNOWN:
                lo=obj.get('first_date',obj.get('start',obj.get('actual_start',obj.get('raw_start'))));hi=obj.get('last_date',obj.get('end',obj.get('actual_end',obj.get('raw_end'))))
                if lo is not None or hi is not None:coverage=f'{lo}..{hi} (metadata, not reparsed)'
            if obj.get('date_statistics'):
                coverage=json.dumps(obj['date_statistics'],default=str);timecols=','.join(obj['date_statistics'])
            if isinstance(obj.get('columns'),list):
                names=[str(c) for c in obj['columns'] if re.search('date|time|available|publish|release',str(c),re.I)]
                if names:timecols=','.join(names)
        if p.name=='spy_eod_total.csv':
            coverage='2015-01-02..2023-12-29';timecols='QUOTE_UNIXTIME;QUOTE_READTIME;QUOTE_DATE;QUOTE_TIME_HOURS'
            origin='UNKNOWN vendor; SPY inferred from file identity';usage='Train2015-2019;expert validation2020-2021-07-27;exploratory2021-2022;2023 selection documented; earliest use not established'
            ev.append('docs/research/manuscript_audit_20260929/OPTIONS_CLOCK_EVIDENCE.json')
        if 'yahoo' in p.parts and r:
            timecols='timestamp UNIX (response schema);Date (normalized)';usage='2015-2019 train;2020-2021 validation;2021-2022 exploratory;2023 validation/2024 development;2025 CLOSED (metadata only)'
        if p.name in ['SPY_price_from_options.csv','options_features_daily.csv','sh_eod_2015_2023.csv','TLT_data.csv','HYG_data.csv','LQD_data.csv','EMB_data.csv']:
            import csv as reader_csv
            with filesystem_path(p).open(encoding='utf-8-sig') as stream:header=next(reader_csv.reader(stream))
            timecols=';'.join(c for c in header if re.search('date|time',c,re.I)) or UNKNOWN
            usage='Historical source/fallback; exact use requires cited run config; not an unused extension'
            origin='OPTIONS_DERIVATIVE_NOT_YAHOO_OHLC' if p.name=='SPY_price_from_options.csv' else 'LOCAL_CSV_VENDOR_UNAUTHENTICATED'
        if 'options_sf_train_20261010' in key or 'options_outer_notrade_20261011' in key:
            usage='Run lineage:train2015-03-31..2019-12-31;selection2020-01-02..2021-07-27;no-trade evaluated ONLY2020'
            ev.append('docs/research/options_sf_train_20261010/CONFIG_LOCK.json')
        known_folds=any(s in key for s in ['options_evidence_20261008','options_self_financing_20261008','options_sf_e2e_20261008','options_sf_train_20261010','options_outer_notrade_20261011','options_v2_20261007'])
        if known_folds and 'fold0_' in p.name:coverage='2020-01-02..2020-06-30 (fold protocol, not file-content scan)'
        if known_folds and 'fold1_' in p.name:coverage='2020-07-01..2020-12-31 (fold protocol, not file-content scan)'
        if 'fold2_' in p.name and 'options_sf_train_20261010' in key:coverage='2021-07-28..2022-12-29 (fold protocol)'
        role='GENERATED_ARTIFACT_NOT_NEW_VENDOR_SOURCE'
        if p.parts[0]=='data':role='RAW_OR_DERIVED_DATA_SOURCE' if 'yf_cache' not in p.parts else 'OPERATIONAL_CACHE_NOT_MARKET_SOURCE'
        if is_closed:role='CLOSED_SCOPE_METADATA_ONLY'
        rows.append(dict(path=key,bytes=size,sha256=h,hash_status=hashstatus,recorded_hash_evidence=he,role=role,
            coverage=coverage,time_columns=timecols,original_source=origin,download_url=url,download_receipt=str(receipt) if r else UNKNOWN,
            acquisition_utc=acq,delivery_utc=delivery,revision_utc=revision,license=license_,training_validation_selection_use=usage,
            unused_independent_period='NOT_ESTABLISHED',evidence=';'.join(dict.fromkeys(ev)) or UNKNOWN))
        if index%5000==0:print('inventory',index,'of',len(files),flush=True)
    csv(out/'DATA_INVENTORY.csv',pd.DataFrame(rows))
    write(out/'INVENTORY_RECEIPT.json',dict(files=len(files),fresh_hash_bytes=hashbytes,seconds=time.perf_counter()-started,
        metadata_files_parsed=len(parsed),closed_files=sum(closed(p) for p in files),
        unknowns='UNKNOWN is missing evidence, not evidence of absence; context ranges are explicitly not payload ranges',
        scope='All files in data/artifacts/results/models/reports/archived_runs plus artifact extensions elsewhere; excludes git/venv/private-control/cache directories and this output directory',
        lockbox='No closed payload parsed or freshly hashed; multiyear raw response opaque hashing only, receipt metadata parsed; no2025 values read',
        parsed_metadata=parsed))
    print('inventory complete',len(files))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DOC);a=p.parse_args();run(a.output)
