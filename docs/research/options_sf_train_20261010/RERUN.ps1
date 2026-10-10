param([string]$Output = ('artifacts/options_sf_training_rerun_' + (Get-Date -Format 'yyyyMMddTHHmmss')), [int]$Workers = 2)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..')))
if (git status --porcelain) { throw 'Clean worktree required; no automatic stash.' }
if (Test-Path -LiteralPath $Output) { throw 'Use fit/dispatch commands for explicit resume; choose a fresh rerun directory here.' }
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest tests.repair.test_sf_training tests.repair.test_options_sf_e2e tests.repair.test_self_financing tests.repair.test_options_positive_evidence tests.repair.test_options_evidence tests.repair.test_options_v2 tests.repair.test_options_cap_study tests.repair.test_options_cap_contract tests.repair.test_options_assumed tests.repair.test_protocol
if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
New-Item -ItemType Directory -Path $Output | Out-Null
$source = 'artifacts/options_sf_train_20261010'
$lock = Get-Content -LiteralPath (Join-Path $source 'CONFIG_LOCK.json') -Raw | ConvertFrom-Json
$newInputs = [ordered]@{}
foreach ($item in $lock.inputs.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath $item.Name -Algorithm SHA256).Hash.ToLower() -ne $item.Value) { throw "Snapshot changed: $($item.Name)" }
    $destination = Join-Path $Output ([IO.Path]::GetFileName($item.Name))
    Copy-Item -LiteralPath $item.Name -Destination $destination
    $newInputs[$destination] = $item.Value
}
$lock.inputs = $newInputs
$lock.locked_at = [DateTime]::UtcNow.ToString('o')
$lockText = $lock | ConvertTo-Json -Depth 100
[IO.File]::WriteAllText((Join-Path $Output 'CONFIG_LOCK.json'), $lockText, (New-Object System.Text.UTF8Encoding($false)))
# Reuse the measured timing receipt only; never copy old fit/pilot checkpoints.
Copy-Item -LiteralPath (Join-Path $source 'PILOT_RECEIPT.json') -Destination $Output
python -m training.repair.sf_train_dispatch --root $Output --workers $Workers
if ($LASTEXITCODE -ne 0) { throw 'Fit failed; keep partial namespace and resume explicitly.' }
python -m training.repair.options_sf_train_evaluate --root $Output
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed; preserve receipts.' }
python -m training.repair.sf_train_saved_checks --root $Output
if ($LASTEXITCODE -ne 0) { throw 'Saved-ledger verification failed.' }
Write-Output "Fresh25-fit self-financing experiment saved to $Output; development/exploratory only."
