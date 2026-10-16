param([string]$Output = ('artifacts/options_signal_audit_' + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..')))
if (Test-Path -LiteralPath $Output) { throw 'Choose a fresh directory; never overwrite historical analysis.' }
python -m unittest docs.research.options_signal_audit_20261016.TEST_AUDIT
if ($LASTEXITCODE -ne 0) { throw 'Audit tests failed.' }
python -m docs.research.options_signal_audit_20261016.DIAGNOSE --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Saved-log diagnostics failed.' }
python -m docs.research.options_signal_audit_20261016.INVENTORY --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Inventory failed.' }
python -m docs.research.options_signal_audit_20261016.ENRICH_INVENTORY --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Date-column provenance check failed.' }
# No candidate entrypoint exists or is invoked by this audit.
