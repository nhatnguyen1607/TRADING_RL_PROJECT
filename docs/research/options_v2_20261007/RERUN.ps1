param([string]$Output = ('artifacts/options_v2_replay_' + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
$v2RepoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
Set-Location -LiteralPath $v2RepoRoot
if (Test-Path -LiteralPath $Output) { throw 'Use a new namespace; never overwrite completed evidence.' }
if (git status --porcelain) { throw 'A clean worktree is required; this script does not stash changes.' }
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest tests.repair.test_options_v2 tests.repair.test_options_cap_study tests.repair.test_options_cap_contract tests.repair.test_options_assumed tests.repair.test_protocol
if ($LASTEXITCODE -ne 0) { throw 'Software gate failed' }
$v2Lock = 'docs/research/options_v2_20261007/PREREGISTRATION.json'
python -m training.repair.options_v2 --output $Output --lock $v2Lock
if ($LASTEXITCODE -ne 0) { throw 'Development replay failed; keep all partial evidence.' }
python -m training.repair.options_v2_verify --output $Output --lock $v2Lock
if ($LASTEXITCODE -ne 0) { throw 'Action-log replay failed' }
Write-Output "Saved retrospective development replay to $Output; no training or independent-test evaluation."
