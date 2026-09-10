"""Ordered Phase3 gates; stop at the first failing stage, never start training."""
from datetime import datetime,timezone
import io
import json
from pathlib import Path
import subprocess
import unittest
import uuid
from training.v1.local_data import sha256

STAGES=[
    ('unit',['tests.v1.test_core.UnitTests']),
    ('no_lookahead',['tests.v1.test_core.AcceptanceTests','tests.v1.test_baselines.RelationTests',
                    'tests.v1.test_experts.EnsembleTests','tests.v1.test_folds.FoldTests',
                    'tests.v1.test_registry_stats.RegistryTests.test_L_provenance_and_immutability']),
    ('accounting',['tests.v1.test_core.AccountingTests']),
    ('classical',['tests.v1.test_baselines.ClassicalTests']),
    ('legacy_regression',['tests.v1.test_legacy.LegacyRegressionTests']),
    ('walk_forward',['tests.v1.test_folds.FoldTests']),
    ('registry_and_statistics',['tests.v1.test_registry_stats.RegistryTests','tests.v1.test_registry_stats.StatisticsTests'])]


def main():
    root=Path('artifacts/upgrade_v1/validation')/('ordered_'+uuid.uuid4().hex)
    root.mkdir(parents=True,exist_ok=False)
    files=sorted([*Path('training/v1').glob('*.py'),*Path('tests/v1').glob('*.py'),
                  Path('scripts/run_v1_foundation.py'),Path('scripts/validate_v1_foundation.py')])
    report=dict(git_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                created_at=datetime.now(timezone.utc).isoformat(),stages=[],source_sha256={str(p):sha256(p) for p in files})
    def save():
        (root/'VALIDATION.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    try:
        for path in files:compile(path.read_text(encoding='utf-8'),str(path),'exec')
        report['stages'].append(dict(stage='syntax',verdict='PASS',files=len(files)))
        for name,tests in STAGES:
            buffer=io.StringIO()
            suite=unittest.defaultTestLoader.loadTestsFromNames(tests)
            result=unittest.TextTestRunner(stream=buffer,verbosity=2).run(suite)
            (root/(name+'.txt')).write_text(buffer.getvalue(),encoding='utf-8')
            verdict='PASS' if result.wasSuccessful() else 'FAIL'
            report['stages'].append(dict(stage=name,verdict=verdict,tests=result.testsRun))
            print(f'{name}: {verdict} ({result.testsRun})',flush=True)
            if not result.wasSuccessful():
                print(buffer.getvalue());raise RuntimeError('Earlier validation gate failed: '+name)
        report['verdict']='PASS';save();print(root,flush=True)
    except Exception:
        report['verdict']='FAIL';save();raise


if __name__=='__main__':main()
