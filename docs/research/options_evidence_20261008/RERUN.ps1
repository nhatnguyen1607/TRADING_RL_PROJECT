param([string]$Output = ('artifacts/options_evidence_replay_' + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
$evidenceRepo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
Set-Location -LiteralPath $evidenceRepo
if (Test-Path -LiteralPath $Output) { throw 'Use a fresh output namespace; preserve partial/completed runs.' }
if (git status --porcelain) { throw 'Clean worktree required; no automatic stash.' }
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
New-Item -ItemType Directory -Path $Output | Out-Null
python -m unittest tests.repair.test_options_positive_evidence tests.repair.test_options_evidence tests.repair.test_options_v2 tests.repair.test_options_cap_study tests.repair.test_options_cap_contract tests.repair.test_options_assumed tests.repair.test_protocol
if ($LASTEXITCODE -ne 0) { throw 'Software gate failed.' }
$evidenceDiagnostic = Join-Path $Output 'diagnostic'
$evidenceDiagnosticLock = 'docs/research/options_evidence_20261008/DIAGNOSTIC_LOCK.json'
$evidenceCandidateLock = 'docs/research/options_evidence_20261008/CANDIDATE_LOCK.json'
python -m training.repair.options_evidence --output $evidenceDiagnostic --lock $evidenceDiagnosticLock
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic failed; retain output.' }
python -m training.repair.options_evidence_verify --output $evidenceDiagnostic --lock $evidenceDiagnosticLock
if ($LASTEXITCODE -ne 0) { throw 'Checkpoint/action replay failed.' }
python -m training.repair.options_evidence_tables --diagnostic $evidenceDiagnostic --output (Join-Path $Output 'derived_tables')
if ($LASTEXITCODE -ne 0) { throw 'Derived diagnostic tables failed.' }
# Candidate uses the exact original diagnostic streams hashed in its preregistration.
# The fresh diagnostic above independently reproduces/checks that pipeline.
# Original frozen inputs/checkpoints/artifacts are required locally; no data download.
python -m training.repair.options_positive_evidence --output (Join-Path $Output 'candidate') --diagnostic artifacts/options_evidence_20261008/diagnostic --lock $evidenceCandidateLock
if ($LASTEXITCODE -ne 0) { throw 'Candidate replay failed.' }
python -m training.repair.options_evidence_finalize --output $Output --lock $evidenceCandidateLock
if ($LASTEXITCODE -ne 0) { throw 'Final accounting/preservation verification failed.' }
Write-Output "Saved development-only replay to $Output. No training, new selection grid, holdout access or push."
