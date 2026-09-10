"""Explicit local-only V1 input snapshot. Never refresh Yahoo or overwrite evidence."""
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np
from .data import technical_features, AvailabilityRule, align_available


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_once(path, text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=text.encode('utf-8'): raise FileExistsError(f"Immutable artifact differs: {path}")
        return
    with path.open('x',encoding='utf-8',newline='') as f:f.write(text)


def load_local_inputs(root='.', *, allow_proxy=False):
    root=Path(root)
    paths={a:root/'data/external'/name for a,name in {
        'SPY':'SPY_price_from_options.csv','SH':'sh_eod_2015_2023.csv','TLT':'TLT_data.csv'}.items()}
    if not allow_proxy:
        raise ValueError("EXTERNAL_DATA_REQUIRED: verified SPY OHLCV; local SPY cache is an options-derived proxy")
    bars={};inventory=[]
    for asset,path in paths.items():
        if not path.exists():raise FileNotFoundError(f"EXTERNAL_DATA_REQUIRED: {path}")
        if asset=='TLT':
            raw=pd.read_csv(path,sep=';',decimal=',',na_values=['#N/A N/A','#N/A','N/A'])
            raw.Date=pd.to_datetime(raw.Date,dayfirst=True,errors='coerce')
            raw=raw.rename(columns=dict(PX_OPEN='Open',PX_HIGH='High',PX_LOW='Low',PX_LAST='Close',PX_VOLUME='Volume'))
        elif asset=='SH':
            raw=pd.read_csv(path,skiprows=[1]).rename(columns={'Price':'Date'})
            raw.Date=pd.to_datetime(raw.Date,format='%Y-%m-%d',errors='coerce')
        else:
            raw=pd.read_csv(path);raw.Date=pd.to_datetime(raw.Date,errors='raise')
        valid=raw.dropna(subset=['Date']).set_index('Date').sort_index()
        if not valid.index.is_unique:raise ValueError(f'Duplicate source dates: {path}')
        inventory.append(dict(path=str(path),sha256=sha256(path),rows=len(raw),columns=json.dumps(list(raw.columns)),
            first_date=str(valid.index.min().date()),last_date=str(valid.index.max().date()),
            availability_rule='AFTER_DAILY_CLOSE',lag_rule='NEXT_CLOSE_EXECUTION',
            missing_value_policy='NO_PRICE_FILL_COMMON_COMPLETE_ROWS',role='SMOKE_PRICE_PROXY' if asset=='SPY' else 'LOCAL_PRICE',
            quality='SPY_SYNTHETIC_OHLC_OPTIONS_VOLUME' if asset=='SPY' else 'ADJUSTMENT_PROVENANCE_REQUIRES_REVIEW'))
        bars[asset]=valid[['Open','High','Low','Close','Volume']].apply(pd.to_numeric,errors='coerce')
    # Explicit intersection and complete-price mask; counts persist in metadata.
    calendar=bars['SPY'].index.intersection(bars['SH'].index).intersection(bars['TLT'].index).sort_values()
    complete=np.ones(len(calendar),dtype=bool)
    for b in bars.values():complete &= np.isfinite(b.reindex(calendar).to_numpy(float)).all(axis=1)
    calendar=calendar[complete]
    prices=pd.DataFrame({f'Close_{a}':b.loc[calendar,'Close'] for a,b in bars.items()})
    alltech=pd.concat([technical_features(b.loc[calendar]).add_prefix(a+'_') for a,b in bars.items()],axis=1)
    market=alltech[[a+'_Return' for a in bars]]
    tech=alltech.drop(columns=list(market.columns))
    groups={'market':market,'technical':tech}
    options_path=root/'data/external/options_features_daily.csv'
    if options_path.exists():
        options=pd.read_csv(options_path)
        options.Date=pd.to_datetime(options.Date)
        # No short-interest descendants, composite RiskOff/BondStress or known chunk-IV mean defect.
        safe=['Options_SPY_PutCallRatio_Z20','Options_SPY_ATM_PutCallRatio_Z20',
              'Options_CreditStress_PutCall_Z20','Options_TLT_PutCallRatio_Z20']
        if not set(safe).issubset(options):raise ValueError('Safe options schema unavailable')
        # Source includes holiday rows. Exclude non-session observations explicitly;
        # never collapse different reference dates into an invented release vintage.
        session_options=options.loc[options.Date.isin(bars['SH'].index)]
        aligned=align_available(session_options.rename(columns={'Date':'observation_date'}),calendar,bars['SH'].index,
                                AvailabilityRule(lag_sessions=1,max_staleness='7D'),safe)
        groups['options']=aligned[safe]
        inventory.append(dict(path=str(options_path),sha256=sha256(options_path),rows=len(options),
            columns=json.dumps(list(options.columns)),first_date=str(options.Date.min().date()),
            last_date=str(options.Date.max().date()),availability_rule='MODELED_NEXT_SESSION_AVAILABILITY',
            lag_rule='1_SESSION_AVAILABILITY_PLUS_NEXT_CLOSE_EXECUTION',missing_value_policy='BACKWARD_ASOF_MAX_7D_NO_INITIAL_FILL',
            role='SAFE_OPTIONS_SUBSET',quality=f'DATE_ONLY_NO_SHORT_INTEREST_NO_COMPOSITES_NO_IV_SKEW;NONSESSION_ROWS_EXCLUDED={len(options)-len(session_options)}'))
    return prices,groups,pd.DataFrame(inventory)


def create_snapshot(root='.', output='artifacts/upgrade_v1/data_manifest'):
    prices,groups,manifest=load_local_inputs(root,allow_proxy=True)
    # Matched basic market/technical coverage, explicitly independent of options ablation coverage.
    eligible=pd.concat([groups['market'],groups['technical']],axis=1).notna().all(axis=1)
    prices=prices.loc[eligible]
    groups={k:v.loc[prices.index] for k,v in groups.items()}
    output=Path(output)
    write_once(output/'V1_DATA_MANIFEST.csv',manifest.to_csv(index=False,lineterminator='\n'))
    body=("# UPGRADE_V1_DATASET_SNAPSHOT\n\nSMOKE_ONLY_NOT_PAPER_RESULT\n\n"
          f"Common complete market/technical coverage: {prices.index.min().date()} to {prices.index.max().date()}, {len(prices)} rows.\n\n"
          "EXTERNAL_DATA_REQUIRED: verified SPY OHLCV over at least the local 2015-01-02 through 2022-12-30 interval; "
          "local SPY Open/High/Low are synthetic and Volume is options volume. SH/TLT adjustment/corporate-action provenance "
          "must be reconciled before primary matched experiments. Real historical VIX/yield/DXY snapshots absent; "
          "macro feature groups are unavailable, never downloaded automatically.\n\n"
          "Only safe declared options columns are aligned with a modeled one-session delay; publication-sensitive "
          "short-interest, BondStress/RiskOff composites and chunk-sensitive IV skew are excluded. "
          "This is a current local proxy snapshot, not exact historical training data or a verified primary V1 dataset.\n\n"
          +manifest.to_csv(index=False))
    write_once(output/'V1_DATA_MANIFEST.md',body)
    return prices,groups,manifest,sha256(output/'V1_DATA_MANIFEST.csv')
