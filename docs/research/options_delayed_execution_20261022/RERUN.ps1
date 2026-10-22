param([string]$Output = ("docs/research/options_delayed_execution_20261022/rerun_" + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
Set-Location D:/trading_rl_project
python -m unittest tests.repair.test_delayed_execution -v
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed.' }
python -m training.repair.delayed_execution run --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Run failed; retain partial outputs.' }
