"""One-time registration, not a parameter selection script. Run before outcomes."""
import json,subprocess,sys,time
from pathlib import Path
from training.repair.options_outer_notrade import CONFIG,DOC,ROOT,OLD,e
from training.repair.options_cap_study import write,csv
from training.v1.local_data import sha256
import pandas as pd

if __name__=='__main__':
    assert not (DOC/'CONFIG_LOCK.json').exists() and not (ROOT/'run').exists()
    start=time.perf_counter()
    cmd=[sys.executable,'-m','unittest','tests.repair.test_options_outer_notrade']
    p=subprocess.run(cmd,capture_output=True,text=True)
    write(DOC/'TEST_RECEIPT.json',dict(command=cmd,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,seconds=time.perf_counter()-start,
        previous_full_suite=dict(tests=72,status='PASS',seconds=106.137,command='python -m unittest tests.repair.test_options_outer_notrade tests.repair.test_sf_training tests.repair.test_options_sf_e2e tests.repair.test_self_financing tests.repair.test_options_positive_evidence tests.repair.test_options_evidence tests.repair.test_options_v2 tests.repair.test_options_cap_study tests.repair.test_options_cap_contract tests.repair.test_options_assumed tests.repair.test_protocol'),
        distinction='6 narrow tests repeated after adding movement-only override assertion; no candidate market outcomes opened'))
    assert p.returncode==0,p.stderr
    protected=json.loads((ROOT/'PROTECTED.json').read_text())
    source={str(p):sha256(p) for p in [Path('training/repair/options_outer_notrade.py'),Path('training/repair/options_notrade_diagnostic.py'),Path('tests/repair/test_options_outer_notrade.py'),DOC/'CANDIDATE_SPEC.md',DOC/'PREPARE_LOCK.py',DOC/'RERUN.ps1']}
    diagnostic={str(p):sha256(p) for p in ROOT.glob('DIAGNOSTIC*')}
    for name in ['DIAGNOSTIC_PER_FOLD_SEED.csv','DIAGNOSTIC_RECEIPT.json']:write(DOC/name,(ROOT/name).read_text())
    oldaudit=json.loads(Path('docs/research/options_v2_20261007/POST2023_AUDIT.json').read_text())
    inventory=sorted(str(p) for p in Path('data').rglob('*') if p.is_file())
    assert set(inventory)==set(oldaudit['data_inventory'])
    write(DOC/'METADATA_RECEIPT.json',dict(checked_at=e.d.o.now(),inventory=inventory,unchanged_paths=True,
        evidence={str(p):sha256(p) for p in [Path('docs/research/options_v2_20261007/POST2023_AUDIT.json'),Path('docs/research/options_v2_20261007/PARQUET_METADATA_AUDIT.json'),Path('docs/research/options_cap_validation_20261005/HOLDOUT_AUDIT.md')]},
        raw_options_sha256=sha256('data/external/spy_eod_total.csv'),coverage='inherited hashed metadata: ends2023-12-29',delivery='UNKNOWN',revision='UNKNOWN',license='UNKNOWN',lockbox_2025='CLOSED'))
    reg=json.loads((OLD/'REGISTRY_LOCK.json').read_text());csv(DOC/'CHECKPOINT_LINEAGE.csv',pd.DataFrame(reg['fits']))
    write(DOC/'CONFIG_LOCK.json',dict(parent='25e5e99f5aa695c66872846d28d5a30fbf1a41ec',locked_at=e.d.o.now(),config=CONFIG,
        source=source,protected=protected,diagnostic=diagnostic,registry_sha256=sha256(OLD/'REGISTRY_LOCK.json'),
        frozen_training_config_sha256=sha256(OLD/'CONFIG_LOCK.json'),candidate_count=1,selection_outcomes_opened=False,
        gate_formula=e.candidate.CONFIG,client_date='2026-10-14'))
    print('LOCKED',sha256(DOC/'CONFIG_LOCK.json'))
