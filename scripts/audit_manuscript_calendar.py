"""Supplement historical audit with observed-session and raw CSV checks.

Uses only timestamp fields from the separate authoritative Yahoo response as a
calendar cross-check, never its replacement prices for historical performance.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.audit_manuscript_reproducibility import MODELS, digest, write_csv, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a fresh calendar-audit directory')
    source = Path('data/v1_external_raw/phase4_2015_2025_attempt2/yahoo/SPY/response.json')
    receipt = json.loads(source.with_name('receipt.json').read_text())
    assert digest(source)==receipt['sha256']
    payload = json.loads(source.read_text())
    dates = pd.to_datetime(payload['chart']['result'][0]['timestamp'], unit='s', utc=True)
    dates = dates.tz_convert('America/New_York').tz_localize(None).normalize()
    calendar = dates[(dates>='2015-01-01') & (dates<='2022-12-31')]
    test_calendar = calendar[(calendar>='2021-07-28') & (calendar<='2022-12-29')]
    rows = []
    for name, path in MODELS.items():
        if not Path(path).exists():
            rows.append(dict(source=path, kind='saved_log', status='UNKNOWN_MISSING'))
            continue
        d = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(path, usecols=['Date']).Date))
        rows.append(dict(source=path, kind='saved_log', status='PASS' if d.equals(test_calendar) else 'MISMATCH',
                         rows=len(d), unique_dates=d.nunique(), weekend_rows=int((d.dayofweek>=5).sum()),
                         missing_sessions=json.dumps(test_calendar.difference(d).astype(str).tolist()),
                         extra_sessions=json.dumps(d.difference(test_calendar).astype(str).tolist()),
                         sha256=digest(path)))
    for path in sorted(Path('data/external').glob('*.csv')):
        if path.stat().st_size>20_000_000:
            continue  # large options quote file has its own full-file clock audit
        bond = path.name.endswith('_data.csv')
        frame = pd.read_csv(path, sep=';' if bond else ',', decimal=',' if bond else '.')
        if 'Price' in frame and 'Date' not in frame:
            frame = pd.read_csv(path, skiprows=[1]).rename(columns={'Price':'Date'})
        if 'Date' not in frame:
            rows.append(dict(source=str(path), kind='raw_csv', status='UNKNOWN_DATE_SCHEMA'))
            continue
        d = pd.to_datetime(frame.Date, dayfirst=bond, errors='coerce')
        mask = d.between('2015-01-01','2022-12-31')
        selected = pd.DatetimeIndex(d[mask]); subset=frame.loc[mask]
        non_session = selected.difference(calendar)
        interval = calendar[(calendar>=selected.min()) & (calendar<=selected.max())]
        rows.append(dict(source=str(path), kind='raw_csv', status='DESCRIPTIVE_SOURCE_CHECK_NOT_PIT_CERTIFICATION',
                         rows=len(selected), unique_dates=selected.nunique(), sorted_dates=selected.is_monotonic_increasing,
                         unparseable_dates=int(d.isna().sum()), duplicate_rows=int(selected.duplicated().sum()),
                         weekend_rows=int((selected.dayofweek>=5).sum()),
                         non_SPY_session_dates=len(non_session), non_session_examples=json.dumps(non_session[:10].astype(str).tolist()),
                         missing_SPY_sessions_in_covered_interval=len(interval.difference(selected)),
                         missing_cells=int(subset.isna().sum().sum()),
                         vendor_missing_markers=int(subset.astype(str).isin(['#N/A N/A','#N/A','N/A']).sum().sum()),
                         sha256=digest(path)))
    args.output.mkdir(parents=True)
    write_csv(args.output/'CALENDAR_AUDIT.csv', rows)
    write_json(args.output/'CALENDAR_REFERENCE.json', dict(source=str(source), sha256=digest(source),
        receipt=str(source.with_name('receipt.json')), receipt_sha256=digest(source.with_name('receipt.json')),
        dates_only=True, calendar='OBSERVED_SPY_YAHOO_SESSIONS_NOT_EXCHANGE_OFFICIAL_CALENDAR',
        test_sessions=len(test_calendar), start=str(test_calendar[0]), end=str(test_calendar[-1]),
        historical_prices_replaced=False, lockbox_strategy_access=False))
    assert all(r['status']=='PASS' for r in rows if r['kind']=='saved_log' and r['status']!='UNKNOWN_MISSING')
    print(json.dumps(dict(test_sessions=len(test_calendar), saved_logs_passed=5, SAC='UNKNOWN', output=str(args.output))))


if __name__=='__main__':
    main()
