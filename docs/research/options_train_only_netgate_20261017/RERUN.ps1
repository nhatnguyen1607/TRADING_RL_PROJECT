param([string]$Output = ('artifacts/options_train_only_netgate_rerun_' + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..')))
if (git status --porcelain) { throw 'Clean worktree required; no automatic stash.' }
if (Test-Path -LiteralPath $Output) { throw 'Choose a fresh directory. For interrupted training only, use module command directly; completed evaluation cannot reopen.' }
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest tests.repair.test_train_only_netgate tests.repair.test_options_sf_e2e tests.repair.test_self_financing tests.repair.test_options_marginal_sleeve
if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
python -m training.repair.train_only_netgate --output $Output --lock docs/research/options_train_only_netgate_20261017/CONFIG_LOCK.json
if ($LASTEXITCODE -ne 0) { throw 'Preserve outputs. Technical failure is BLOCKED, not a new configuration.' }
