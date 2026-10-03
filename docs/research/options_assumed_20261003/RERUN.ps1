# Run from repository root; clean committed source, fresh output directories.
$python = 'C:/Users/ADMIN/anaconda3/python.exe'
$gate = 'artifacts/options_assumed_recheck/software'
$run = 'artifacts/options_assumed_recheck/run'
& $python -m scripts.run_options_assumed test --root $gate
if ($LASTEXITCODE -ne 0) { throw 'Gate failed' }
& $python -m scripts.run_options_assumed prepare --root $run --software-receipt "$gate/SOFTWARE_GATE.json"
if ($LASTEXITCODE -ne 0) { throw 'Panel/manifest failed' }
& $python -m scripts.run_options_assumed pilot --root $run
if ($LASTEXITCODE -ne 0) { throw 'Pilot failed' }
& $python -m scripts.run_options_assumed execute --root $run --workers 4
if ($LASTEXITCODE -ne 0) { throw 'Preserve failure. Reissue execute only on same SHA/config to resume exact snapshots.' }
& $python -m scripts.run_options_assumed verify --root $run
if ($LASTEXITCODE -ne 0) { throw 'Replay failed' }

# Supplementary read-only optimizer/scaler/seed audit (repository-root Python path).
& $python -c "import runpy; runpy.run_path('docs/research/options_assumed_20261003/evidence/checkpoint_audit.py', run_name='__main__')" --root $run
if ($LASTEXITCODE -ne 0) { throw 'Selected checkpoint audit failed' }
