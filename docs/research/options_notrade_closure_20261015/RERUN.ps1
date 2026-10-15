param([string]$Output = ('artifacts/options_notrade_closure_' + (Get-Date -Format 'yyyyMMddTHHmmss')))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..')))
if (Test-Path -LiteralPath $Output) { throw 'Use a fresh output directory; do not overwrite completed analysis.' }
python -m unittest docs.research.options_notrade_closure_20261015.TEST_ANALYZE
if ($LASTEXITCODE -ne 0) { throw 'Analysis tests failed.' }
python -m docs.research.options_notrade_closure_20261015.ANALYZE --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Analysis checks failed.' }
