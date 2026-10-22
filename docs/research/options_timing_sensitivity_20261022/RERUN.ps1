param([string]$Output = ("docs/research/options_timing_sensitivity_20261022/rerun_" + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
Set-Location D:/trading_rl_project
python -m unittest tests.repair.test_timing_sensitivity tests.repair.test_self_financing tests.repair.test_options_sf_e2e
if ($LASTEXITCODE -ne 0) { throw 'Preflight tests failed; do not run policy.' }
python -m training.repair.timing_sensitivity run --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Timing run failed; retain partial evidence and report blocker.' }
