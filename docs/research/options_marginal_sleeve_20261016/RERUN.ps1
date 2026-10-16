param([string]$Output = ('artifacts/options_marginal_sleeve_rerun_' + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..')))
if (git status --porcelain) { throw 'Clean worktree required; no automatic stash.' }
if (Test-Path -LiteralPath $Output) { throw 'Output must be a new directory.' }
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest tests.repair.test_options_marginal_sleeve tests.repair.test_options_sf_e2e tests.repair.test_self_financing
if ($LASTEXITCODE -ne 0) { throw 'Preflight tests failed.' }
python -m training.repair.options_marginal_sleeve --output $Output --lock docs/research/options_marginal_sleeve_20261016/CONFIG_LOCK.json
if ($LASTEXITCODE -ne 0) { throw 'Replay failed; preserve outputs.' }
