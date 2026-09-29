# Reproduce into NEW directories from repository root (PowerShell)
# Existing paths are rejected; change the suffix for each rerun.
& "C:\Users\ADMIN\anaconda3\python.exe" -m scripts.audit_manuscript_reproducibility --manuscript "D:\Downloads\RL_Financial_Allocation_Manuscript_Final (1).docx" --output docs/research/manuscript_audit_recheck --runtime-root artifacts/manuscript_audit_recheck --timing-pilot

# Narrow tests; historical replay writes only fresh UUID directories.
& "C:\Users\ADMIN\anaconda3\python.exe" -m unittest tests.v1.test_manuscript_audit tests.v1.test_core tests.v1.test_legacy tests.v1.test_registry_stats -v

# Outer overlay replay only: explicit historical overrides, fresh output path.
& "C:\Users\ADMIN\anaconda3\python.exe" scripts/run_meta_ensemble.py --baseline-log results/ensemble_current/ENSEMBLE_trade_log.csv --options-log results/options_ensemble_current/ENSEMBLE_trade_log.csv --results-dir artifacts/manuscript_meta_replay_new --strategy adaptive_blend --adaptive-window 20 --adaptive-temperature 1.0 --min-options-weight 0 --max-options-weight .15 --max-weight-delta .05 --transaction-cost .001

# No full-retraining command is certified: causal options panel/selection identity is blocked.
# Do not run legacy main.py to pretend to resolve that gate; it fits validation scaling
# and can write results/latest_run.txt. See REPORT.md for the exact unblock sequence.
