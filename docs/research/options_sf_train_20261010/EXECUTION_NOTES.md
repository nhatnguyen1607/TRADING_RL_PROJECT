# Execution notes

The original dispatcher was interrupted without its completion receipt. On 2026-10-11, the 23 completed fits were verified and retained. Only SAC seed 44 (after epoch 17) and seed 55 (after epoch 11) resumed. All production fits completed exactly 20 epochs. No historical checkpoint filled a missing fit.

A metadata-only export initially called `.tolist()` on a Python list. That export was corrected without changing training/evaluation policy source. The first evaluation invocation then stopped at the clean-worktree preflight, after registry creation but BEFORE OPEN.json or new evaluation metrics. EVALUATION_PREFLIGHT_ABORT.json records the event. The identical registry was reused after committing documentation. The successful opening receipt and exact Git SHA are in COMPLETION_LINEAGE.json. There was no configuration selection after evaluation.

CURRENT_APPLIED_CONFIG.json describes the actual SelfFinancingEnv and active model/optimizer settings. APPLIED_CONFIG.json in the data snapshot is explicitly retained as the original architecture reference. Its old environment name/Git SHA must not be mistaken for this run's environment or execution commit.

Recorded fit times are cumulative across completed epoch work and exclude abandoned partial epochs and startup integrity checks. The completed resumed dispatcher took 861.3946078 seconds. The original dispatcher's exact wall duration is UNKNOWN; no total elapsed training duration is fabricated. RUNTIME.json separates these quantities.

The technical verdict is PASS_WITH_LIMITATIONS and the registered PositiveEvidence15 selection verdict is NO_CANDIDATE. Conditional development bootstrap intervals do not override the failed cost gate, prior period exposure or missing vendor delivery/revision receipts. No further beta search or independent-test claim follows.
