# Run from D:/trading_rl_project using the Anaconda Python recorded in receipts.
# Commit source first. Every output directory must be NEW; no automatic overwrite.
$python = 'C:/Users/ADMIN/anaconda3/python.exe'
$run = 'artifacts/prospective_repair/core48_recheck'
$gate = 'artifacts/prospective_repair/software_recheck'
& $python -m scripts.run_prospective_repair test --root $gate
if ($LASTEXITCODE -ne 0) { throw 'Software gate failed' }
& $python -m scripts.run_prospective_repair prepare --root $run --software-receipt "$gate/SOFTWARE_GATE.json"
if ($LASTEXITCODE -ne 0) { throw 'Data/protocol freeze failed' }
& $python -m scripts.run_prospective_repair pilot --root $run
if ($LASTEXITCODE -ne 0) { throw 'Training pilot failed' }
& $python -m scripts.run_prospective_repair execute --root $run --workers 4
if ($LASTEXITCODE -ne 0) { throw 'Execution failed; preserve attempts and inspect receipts' }
# Separate feature-only build. UNKNOWN delivery remains ineligible for trading.
& $python -m scripts.run_prospective_repair options --root artifacts/prospective_repair/options_recheck --chunksize 500000
if ($LASTEXITCODE -ne 0) { throw 'Options builder failed' }

# Independent software and completed-result evidence. Use fresh output paths.
& $python -m scripts.check_repair_mutations --output artifacts/prospective_repair/mutations_recheck
if ($LASTEXITCODE -ne 0) { throw 'Mutation detection failed' }
& $python -m scripts.check_repair_real_prefix --root $run --output artifacts/prospective_repair/prefix_recheck
if ($LASTEXITCODE -ne 0) { throw 'Real-input prefix check failed' }
& $python -m scripts.verify_prospective_repair --root $run --output artifacts/prospective_repair/verification_recheck
if ($LASTEXITCODE -ne 0) { throw 'Completed-result verification failed' }
