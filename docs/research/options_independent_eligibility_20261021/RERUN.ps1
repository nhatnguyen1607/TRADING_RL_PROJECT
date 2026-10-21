param([string]$Output = ("docs/research/options_independent_eligibility_20261021/rerun_" + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
Set-Location D:/trading_rl_project
python docs/research/options_independent_eligibility_20261021/TEST_AUDIT.py
if ($LASTEXITCODE -ne 0) { throw 'Audit safety tests failed.' }
python docs/research/options_independent_eligibility_20261021/AUDIT.py --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Eligibility audit failed; preserve partial receipt directory.' }
