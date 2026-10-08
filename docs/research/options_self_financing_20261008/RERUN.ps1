param([string]$Output = ('artifacts/options_self_financing_replay_' + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
$ledgerRepo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
Set-Location -LiteralPath $ledgerRepo
if (Test-Path -LiteralPath $Output) { throw 'Use a new output directory; do not overwrite evidence.' }
if (git status --porcelain) { throw 'Clean worktree required; no automatic stash.' }
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest tests.repair.test_self_financing tests.repair.test_options_positive_evidence tests.repair.test_options_evidence tests.repair.test_options_v2 tests.repair.test_options_cap_study tests.repair.test_options_cap_contract tests.repair.test_options_assumed tests.repair.test_protocol
if ($LASTEXITCODE -ne 0) { throw 'Software tests failed.' }
python -m training.repair.options_self_financing --output $Output --lock docs/research/options_self_financing_20261008/LOCK.json
if ($LASTEXITCODE -ne 0) { throw 'Replay failed; preserve partial output.' }
python -m training.repair.self_financing_verify --output $Output --lock docs/research/options_self_financing_20261008/LOCK.json
if ($LASTEXITCODE -ne 0) { throw 'Saved cash/unit replay verification failed.' }
Write-Output "Saved frozen-policy development accounting replay to $Output; no beta selection, training or holdout evaluation."
