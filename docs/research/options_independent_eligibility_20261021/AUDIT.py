"""Read-only eligibility audit. No policy/model imports, downloads or lockbox reads."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
import pandas as pd

DOC = Path('docs/research/options_independent_eligibility_20261021')
OLD = Path('artifacts/options_assumed_20261003/strict_run')
NET = Path('docs/research/options_train_only_netgate_20261017')


def closed(path):
    s = str(path).replace('\\', '/').lower()
    # Also avoid opaque hashing of mixed-year payloads containing closed 2025 rows.
    return ('lockbox' in s or ('2025' in s and not s.endswith('receipt.json'))
            or s.startswith('data/v1_processed/') or s.endswith('panel_a_core.parquet'))


def sha(path):
    if closed(path):
        raise ValueError('CLOSED_PAYLOAD: ' + str(path))
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    if closed(path):
        raise ValueError('CLOSED_PAYLOAD: ' + str(path))
    return json.loads(Path(path).read_text(encoding='utf-8'))


def ref(path, token):
    for i, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if token in line:
            return f'{Path(path).as_posix()}:{i}'
    raise AssertionError((path, token))


def csv(out, name, rows):
    pd.DataFrame(rows).to_csv(out/name, index=False)


def dump(out, name, obj):
    (out/name).write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')


def run(out):
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    lock = read(NET/'CONFIG_LOCK_NATIVE_TYPES.json')
    expected = {**lock['protected'], **lock['inputs'], **read(NET/'OUTPUT_MANIFEST.json')}
    historical = pd.read_csv('docs/research/manuscript_audit_20260929/FROZEN_HASH_VERIFICATION.csv')
    historical = historical.loc[historical.status == 'MATCH']
    assert len(historical) == 373
    expected.update(dict(zip(historical.path, historical.frozen_sha256)))
    checks = []
    def check(name, ok):
        checks.append(dict(test=name, status='PASS' if ok else 'FAIL'))
        if not ok:
            raise AssertionError(name)
    before = []; skipped = []
    for name, h in sorted(expected.items()):
        if closed(name):
            skipped.append(dict(path=name, recorded_sha256=h, status='NOT_READ_NOT_HASHED'))
            continue
        actual = sha(name)
        if actual != h:
            raise AssertionError('Protected hash mismatch: ' + name)
        before.append(dict(path=name, expected_sha256=h, before_sha256=actual))
    csv(out, 'PROTECTED_BEFORE.csv', before)
    csv(out, 'CLOSED_EXCLUSIONS.csv', skipped)
    check('373 historical identities present and matched', all(not closed(p) for p in historical.path))
    cps = pd.read_csv(NET/'CHECKPOINT_AUDIT.csv')
    check('25 frozen expert checkpoint identities', len(cps) == 25 and all(sha(r.checkpoint) == r.checkpoint_hash for r in cps.itertuples()))
    for p in ['artifacts/lockbox2025/panel.parquet', 'data/v1_external_raw/phase4_2015_2025_attempt2/yahoo/SPY/response.json', 'data/v1_processed/authoritative_20260910/panel_a_core.parquet']:
        try:
            sha(p)
        except ValueError:
            continue
        raise AssertionError('Closed path accepted')
    check('closed and mixed-year payloads rejected before opening', True)

    sources = read(OLD/'SOURCES.json')
    daily = pd.read_parquet(OLD/'quote_daily.parquet')
    panel = pd.read_parquet(OLD/'panel.parquet', columns=['Close_SPY'])
    timeline = pd.read_csv(OLD/'TIMELINE.csv', parse_dates=['session','quote_session'])
    calendar = panel.index
    q = daily.index[(daily.index >= calendar.min()) & (daily.index <= calendar.max())]
    missing = calendar.difference(q); extra = q.difference(calendar)
    original = read(OLD/'CALENDAR_AUDIT.json')
    check('exact 13 missing and 10 extra dates reproduced on frozen common-calendar interval',
          list(missing.strftime('%Y-%m-%d')) == original['missing'] and list(extra.strftime('%Y-%m-%d')) == original['extra'])
    check('calendar unique monotonic and before 2025', calendar.is_unique and calendar.is_monotonic_increasing and calendar.max() < pd.Timestamp('2025-01-01'))
    check('quote aggregate unique and before 2025', daily.index.is_unique and daily.index.max() < pd.Timestamp('2025-01-01'))
    valid_quotes = daily.index.intersection(calendar)
    # Data-only reconstruction of strict-prior quote mapping; no policy call.
    for row in timeline.itertuples():
        prior = valid_quotes[valid_quotes < row.session]
        if not len(prior):
            # The saved panel begins after feature warmup. Its first quote is
            # outside this truncated calendar; verify membership/lag, not an
            # invented claim that the first panel session is the first session.
            assert row.session == calendar.min()
            assert row.quote_session in daily.index and row.quote_session < row.session
        else:
            assert row.quote_session == prior[-1]
        assert (row.session - row.quote_session).days <= 7
    check('interior decisions use latest prior quote; first warmup quote exists; all ages <=7 days', True)
    check('saved availability precedes decision', (pd.to_datetime(timeline.available_at_assumed, utc=True) <= pd.to_datetime(timeline.decision_time, utc=True)).all())
    code = 'training/repair/options_assumed.py'
    joinref = ref(code, 'joined=pd.merge_asof')
    legacy = ref('utils/data_loader.py', 'return df.join(external_df, how="left").ffill()')
    rows=[]
    for issue, dates in [('MISSING_QUOTE',missing), ('EXTRA_QUOTE',extra)]:
        for date in dates:
            at = timeline.loc[timeline.session == date]
            following = timeline.loc[timeline.session > date].head(1)
            rows.append(dict(date=date.date(), issue=issue,
                calendar_source='Frozen SPY Yahoo-derived panel; common SPY/SH/TLT calendar',
                calendar_path=str(OLD/'panel.parquet'), calendar_sha256=sha(OLD/'panel.parquet'),
                comparison_interval=f'{calendar.min().date()}..{calendar.max().date()}',
                yahoo_snapshot_path=sources[0]['path'], yahoo_recorded_sha256=sources[0]['sha256'],
                yahoo_retrieval_utc=sources[0]['retrieval_utc'], yahoo_receipt=sources[0]['receipt'],
                raw_options_sha256=sources[3]['sha256'], quote_daily_sha256=sha(OLD/'quote_daily.parquet'),
                decision_quote_on_date=str(at.quote_session.iloc[0].date()) if len(at) else 'NO_EQUITY_DECISION',
                next_decision_session=str(following.session.iloc[0].date()) if len(following) else 'NONE',
                next_decision_quote=str(following.quote_session.iloc[0].date()) if len(following) else 'NONE',
                actual_handling='Backward carry from strictly earlier eligible quote; no price/quote fabrication' if len(at) else 'Excluded BEFORE rolling Z20; no equity session or decision',
                legacy_handling='Date-left-join plus unbounded forward-fill; extra-date aggregates could affect legacy rolling statistics',
                code_reference=joinref+';'+ref(code,'d=daily.loc[daily.index.intersection(calendar)]')+';'+legacy,
                cause='UNKNOWN', cause_evidence='No date-specific vendor omission/correction/delivery explanation recovered'))
    csv(out,'CALENDAR_DIFF.csv',rows)
    check('no missing or extra date used as quote in saved repaired timeline', not set(missing.union(extra)).intersection(set(timeline.quote_session)))

    inventory = pd.read_csv('docs/research/options_signal_audit_20261016/DATA_INVENTORY.csv', keep_default_na=False)
    files = sorted(p for p in Path('data').rglob('*') if p.is_file())
    old_inventory = set(read('docs/research/options_v2_20261007/POST2023_AUDIT.json')['data_inventory'])
    added = [str(p) for p in files if str(p) not in old_inventory]
    dump(out,'FILENAME_INVENTORY.json',dict(files=[str(p) for p in files], added_since_prior_audit=added,
        scope='Names only; closed payloads never opened; additions require review, not assumed coverage'))
    check('no additional data-source filename since prior 41-file audit', not added)
    matrix=[]
    for p in files:
        if p.name in {'.gitkeep','cookies.db','tkr-tz.db'}:continue
        matched=inventory.loc[inventory.path == str(p)]
        r=matched.iloc[0].to_dict() if len(matched) else {}
        matrix.append(dict(path=str(p), sha256=sha(p) if not closed(p) else r.get('sha256','UNKNOWN'),
            hash_status='FRESH' if not closed(p) else 'RECORDED_ONLY_NOT_READ',
            coverage=r.get('coverage','UNKNOWN'), timestamp_columns=r.get('time_columns','UNKNOWN'),
            source=r.get('original_source','UNKNOWN'), download_url=r.get('download_url','UNKNOWN'),
            receipt=r.get('download_receipt','UNKNOWN'), acquisition=r.get('acquisition_utc','UNKNOWN'),
            vendor_delivery=r.get('delivery_utc','UNKNOWN'), revision=r.get('revision_utc','UNKNOWN'),
            license=r.get('license','UNKNOWN'), evidence=r.get('evidence','UNKNOWN'),
            role='SOURCE_OR_CACHE; see explicit lineage below'))
    for name,role in [('quote_daily.parquet','Repaired sums/counts raw daily aggregate; quote clock retained; no delivery proof'),
                      ('panel.parquet','51-feature frozen panel; assumed alignment, no short interest'),
                      ('TIMELINE.csv','Assumed completion/availability/decision/execution provenance'),
                      ('SOURCES.json','Source mapping and Yahoo retrieval receipts, not options delivery'),
                      ('MANIFEST.json','Local build time, not historical availability')]:
        matrix.append(dict(path=str(OLD/name), sha256=sha(OLD/name), hash_status='FRESH', role=role,
            vendor_delivery='UNKNOWN', revision='UNKNOWN', license='UNKNOWN',
            evidence=ref(code,'def prepare')+';'+ref('training/repair/data.py','def build_options')))
    csv(out,'PROVENANCE_MATRIX.csv',matrix)

    periods=[]
    def period(start,end,use,evidence,why):
        periods.append(dict(start=start,end=end,usage=use,evidence=evidence,
            evidence_sha256=sha(evidence.split(':')[0]), independent_test='BLOCKED', reason=why))
    period('2015-03-31','2019-12-31','25 SF experts TRAIN; scaler fit',str(OLD/'SPLIT.json')+':1','Training data')
    period('2015-05-13','2018-12-31','TrainOnlyNetGate TRAIN; gate scaler',ref(NET/'EXPERIMENT_PREREGISTRATION.md','2018'),'Gate development; not a new test')
    period('2019-01-02','2019-12-31','TrainOnlyNetGate checkpoint validation within expert TRAIN',ref(NET/'EXPERIMENT_PREREGISTRATION.md','2019'),'Not expert out-of-sample')
    period('2020-01-02','2021-07-27','Expert checkpoint validation; cap .30/.50 selection validation',ref('docs/research/options_cap_validation_20261005/PREREGISTRATION.md','395'),'Reused model selection')
    for a,b in [('2020-01-02','2020-06-30'),('2020-07-01','2020-12-31')]:
        period(a,b,'Repeated PositiveEvidence/self-financing/no-trade/MarginalSleeve/TrainOnly gate development',ref(NET/'REPORT.md','two-fold2020'),'Repeated development plus inherited expert-selection dependence')
    period('2021-07-28','2022-12-29','Historical Table2/blend inspection; assumed and SF multi-seed evaluation; diagnostics',ref('docs/research/options_sf_train_20261010/REPORT.md','2021'),'Already viewed; exploratory, not untouched')
    for p in sorted(Path('artifacts/upgrade_v1/metagate/configs').glob('fold*_selection.json')):
        f=read(p)['fold']
        for kind,a,b in [('TRAIN','train_start','train_end'),('VALIDATION_SELECTION','validation_start','validation_end'),('DEVELOPMENT_EVALUATION','test_start','test_end')]:
            if f[b] >= '2025':raise AssertionError('Unexpected closed fold')
            period(f[a],f[b],f'Panel A G2-G5 fold{f["fold_id"]} {kind}',ref(p,a),'Broader project model development; not an options independent test')
    period('2023-01-03','2023-12-29','Options/equity coverage QA only in cap study; prior Panel A selection independently documented',ref('docs/research/options_cap_validation_20261005/HOLDOUT_AUDIT.md','fold4_selection'),'250 aligned quote/equity sessions exist under assumption, but selection exposure excludes independence')
    period('2024-01-02','2024-12-31','252 equity sessions QA; broader development already evaluated',ref('docs/research/METAGATE_DEVELOPMENT_RESULTS.md','2020-2024'),'No SPY options extension after2023; already viewed broader project period')
    periods.append(dict(start='2025-01-01',end='2025-12-31',usage='CLOSED_NOT_READ',evidence='User exclusion; metadata only',independent_test='BLOCKED',reason='Not authorized; no eligibility claim'))
    csv(out,'PERIOD_USAGE.csv',periods)
    check('2023 direct selection artifact and 2024 development evidence', any('2023-01-03'==r['start'] and 'VALIDATION_SELECTION' in r['usage'] for r in periods))
    raw = read('artifacts/upgrade_v1/data_provenance/OPTIONS_SOURCE_AUDIT.json')
    check('raw full-file coverage receipt bound to unchanged raw source', sha('data/external/spy_eod_total.csv') == raw['sha256'] and raw['last_date']=='2023-12-29')
    check('vendor delivery/license remain unrecovered', raw['delivery_timestamp']=='UNRECOVERED' and raw['license_or_entitlement']=='UNRECOVERED')
    for row in before:
        row['after_sha256']=sha(row['path'])
        assert row['after_sha256']==row['before_sha256']
        row['status']='MATCH'
    csv(out,'PROTECTED_BEFORE_AFTER.csv',before)
    check('all permitted protected hashes unchanged before/after',True)
    csv(out,'TEST_RESULTS.csv',checks)
    dump(out,'AUDIT_RECEIPT.json',dict(status='PASS_WITH_LIMITATIONS',PIT='ASSUMED_AVAILABILITY',
        actual_vendor_PIT='UNKNOWN',INDEPENDENT_TEST='BLOCKED',pass_count=len(checks),fail_count=0,
        historical_files=373,frozen_experts=25,protected_checked=len(before),closed_exclusions=len(skipped),
        runtime_seconds=time.perf_counter()-start,git_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        audit_source_sha256=sha(Path(__file__)),policy_runs=0,training_runs=0,lockbox_content_reads=0,lockbox_content_hashes=0))
    dump(out,'OUTPUT_HASHES.json',{str(p):sha(p) for p in out.iterdir() if p.is_file()})
    print(json.dumps(read(out/'AUDIT_RECEIPT.json'),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
