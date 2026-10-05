param([string]$Output = ('artifacts/options_cap_validation_replay_' + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
Set-Location -LiteralPath $repoRoot
if (Test-Path -LiteralPath $Output) { throw 'Use a new output directory; completed evidence must not be overwritten.' }
if (git status --porcelain) { throw 'Commit or isolate current work before replay; this script never stashes changes.' }
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest tests.repair.test_options_cap_study tests.repair.test_options_cap_contract tests.repair.test_options_assumed tests.repair.test_protocol
if ($LASTEXITCODE -ne 0) { throw 'Software tests failed' }
python -m training.repair.options_cap_study diagnostic --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Historical replay failed' }
python -m training.repair.options_cap_study coverage --output $Output
if ($LASTEXITCODE -ne 0) { throw '2023 data QA failed' }
python -m training.repair.options_cap_coverage --output $Output
if ($LASTEXITCODE -ne 0) { throw '2023 execution/context QA failed' }
python -m training.repair.options_cap_study validation --output $Output --preregistration docs/research/options_cap_validation_20261005/PREREGISTRATION.json
if ($LASTEXITCODE -ne 0) { throw 'Validation replay failed' }
python -m training.repair.options_cap_verify --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Canonical log verification failed' }
Write-Output "Saved validation-only replay to $Output. No training, 2023 policy evaluation, or 2025 lockbox access."
