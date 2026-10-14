param([string]$Output = ('artifacts/options_outer_notrade_rerun_' + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..')))
if (git status --porcelain) { throw 'Clean worktree required; no automatic stash.' }
if (Test-Path -LiteralPath $Output) { throw 'Choose a new output directory; completed outputs are immutable.' }
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest tests.repair.test_options_outer_notrade tests.repair.test_options_sf_e2e tests.repair.test_self_financing tests.repair.test_sf_training
if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
python -m training.repair.options_outer_notrade --output $Output --lock docs/research/options_outer_notrade_20261011/CONFIG_LOCK.json
if ($LASTEXITCODE -ne 0) { throw 'Replay failed; preserve outputs for diagnosis.' }
