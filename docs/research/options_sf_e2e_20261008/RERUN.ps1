param([string]$Output = ('artifacts/options_sf_e2e_replay_' + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
$e2eRepo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
Set-Location -LiteralPath $e2eRepo
if (Test-Path -LiteralPath $Output) { throw 'Choose a fresh namespace; preserve prior and partial outputs.' }
if (git status --porcelain) { throw 'A clean worktree is required; no automatic stash.' }
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest tests.repair.test_options_sf_e2e tests.repair.test_self_financing tests.repair.test_options_positive_evidence tests.repair.test_options_evidence tests.repair.test_options_v2 tests.repair.test_options_cap_study tests.repair.test_options_cap_contract tests.repair.test_options_assumed tests.repair.test_protocol
if ($LASTEXITCODE -ne 0) { throw 'Software tests failed.' }
$e2eLock = 'docs/research/options_sf_e2e_20261008/LOCK.json'
python -m training.repair.options_sf_e2e --output $Output --lock $e2eLock
if ($LASTEXITCODE -ne 0) { throw 'End-to-end inference failed; preserve partial evidence.' }
python -m training.repair.options_sf_e2e_verify --output $Output --lock $e2eLock
if ($LASTEXITCODE -ne 0) { throw 'Saved ledger/gate verification failed.' }
Write-Output "Saved frozen-checkpoint self-financing inference to $Output. No retraining, new beta grid, or holdout evaluation."
