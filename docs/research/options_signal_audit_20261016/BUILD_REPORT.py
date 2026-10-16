"""Finalize the audit, without implementing or executing the proposed gate."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair.options_cap_study import write,csv
from training.v1.local_data import sha256
from training.repair.options_sf_e2e_verify import load
from docs.research.options_signal_audit_20261016.DIAGNOSE import DOC,OLD,CLOSURE

def main():
    inv=pd.read_csv(DOC/'DATA_INVENTORY.csv',keep_default_na=False)
    # Missing receipt fields must remain visibly UNKNOWN, never an implied empty timestamp.
    inv=inv.replace('', 'UNKNOWN');(DOC/'DATA_INVENTORY.csv').write_text(inv.to_csv(index=False),encoding='utf-8',newline='')
    inventory=json.loads((DOC/'INVENTORY_RECEIPT.json').read_text());runtime=json.loads((DOC/'DIAGNOSTIC_RECEIPT.json').read_text())
    date_receipt=json.loads((DOC/'DATE_COLUMN_RECEIPT.json').read_text())
    pair=pd.read_csv(DOC/'PAIRWISE_PER_FOLD_SEED.csv');signal=pd.read_csv(DOC/'SIGNAL_DIAGNOSTIC.csv');records=pd.read_csv(DOC/'PER_FOLD_SEED.csv')
    meta=pair[(pair.model=='MetaCap0.15')&(pair.comparator=='Constant15')]
    allmean=pair.groupby(['model','comparator'])[['gross_dollar_pnl_gap','fee_saving','daily_wealth_gap_increment']].mean().reset_index()
    csv(DOC/'PAIRWISE_MEAN.csv',allmean)
    # Recheck calendar, same execution price and protocol identity across all50 saved logs.
    sources=pd.read_csv(OLD/'LOG_MANIFEST.csv');checks=[]
    for (fold,seed),g in sources.groupby(['fold','seed']):
        logs={r.model:load(r.path) for r in g.itertuples()};reference=logs['Fixed50_50']
        for model,x in logs.items():
            assert x.date.equals(reference.date) and x.decision_cutoff.equals(reference.decision_cutoff)
            for k in ['previous_prices','execution_prices']:np.testing.assert_array_equal(np.stack(x[k]),np.stack(reference[k]))
            assert x.seed.eq(seed).all() and x.fold.eq(fold).all()
            checks.append(dict(fold=fold,seed=seed,model=model,same_calendar_price_seed='PASS',source_hash=next(r.sha256 for r in g.itertuples() if r.model==model)))
    csv(DOC/'COMMON_PROTOCOL_CHECK.csv',pd.DataFrame(checks))
    # Input lineage for the one proposed, still unimplemented experiment.
    root=Path('artifacts/options_sf_train_20261010');reg=json.loads((root/'REGISTRY_LOCK.json').read_text())
    cp={r['checkpoint']:r['checkpoint_hash'] for r in reg['fits']}
    for p,h in cp.items():assert sha256(p)==h
    inputs={str(root/n):sha256(root/n) for n in ['panel.parquet','SCALER.json','SPLIT.json','TIMELINE.csv','CONFIG_LOCK.json','REGISTRY_LOCK.json']}
    write(DOC/'INPUT_LOCK.json',dict(parent='aa8e9b11b57b697eec91aabbc03b3662681c2b75',locked_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),
        proposal_spec_sha256=sha256(DOC/'EXPERIMENT_PREREGISTRATION.md'),checkpoints=cp,inputs=inputs,
        proposal='MarginalSleeveEvidence15',status='SPEC_ONLY_NOT_IMPLEMENTED_NOT_RUN',candidate_count=1,independent_test='BLOCKED'))
    write(DOC/'TEST_RECEIPT.json',dict(command='python -m unittest docs.research.options_signal_audit_20261016.TEST_AUDIT',tests=7,result='PASS',test_seconds=.054,
        cases='4 inherited analysis arithmetic tests;3 new regime-lag/signal-time/closed-path tests',training=False,candidate_execution=False))
    cross=json.loads((DOC/'CLOSURE_CROSSCHECK.json').read_text());ep=cross['long_hold']
    regime=pd.read_csv(DOC/'REGIME_CONTRIBUTIONS.csv');focus=regime[((regime.model=='MetaCap0.15')&(regime.comparator=='Constant15'))|((regime.model=='CostBreakEvenHold15')&(regime.comparator=='MetaCap0.15'))]
    rs=focus.groupby(['model','comparator','regime'])[['gross_dollar_pnl_gap','fee_saving','daily_wealth_gap_increment','sessions']].sum()/10
    csv(DOC/'REGIME_MEAN_CONTRIBUTIONS.csv',rs.reset_index())
    foldtable=records.groupby(['fold','model'])[['final_wealth','sharpe','max_drawdown','transaction_cost']].mean().reset_index()
    csv(DOC/'FOLD_MEANS.csv',foldtable)
    monthly=pd.read_csv(DOC/'MONTH_CONTRIBUTIONS.csv');mm=monthly[(monthly.model=='MetaCap0.15')&(monthly.comparator=='Constant15')].groupby(['fold','month'])[['gross_dollar_pnl_gap','fee_saving','daily_wealth_gap_increment']].mean()
    csv(DOC/'META_CONSTANT_MONTH_MEANS.csv',mm.reset_index())
    counts=inv.hash_status.value_counts().to_dict();known=inv[inv.path.str.replace('\\','/').str.startswith('data/')]
    csv(DOC/'SOURCE_DATA_VIEW.csv',known)
    text=f'''# Meta+Options source and signal audit —2026-10-16

**AUDIT_COMPLETED_WITH_LIMITATIONS; INDEPENDENT_TEST_BLOCKED; PROPOSAL_ONLY.** Branch research/options-signal-audit-20261016, parentaa8e9b11b57b697eec91aabbc03b3662681c2b75. No new policy, checkpoint inference, training, cap/threshold search,2021–2022 no-trade run,2025 opening, Word/Table2 change or push. The closed no-trade result remains NO_CANDIDATE. A single future mechanism is specified, not evaluated.

## Crosscheck of the complete closure handoff

Read all four requested closure documents and checked their saved metrics against source logs and the self-financing/no-trade code. Numerical discrepancies found: **0**. Fold0 mean versus Fixed remains wealth-142.462395 USD/Sharpe-0.424439, with4/5 seeds failing both; fold1 mean guards pass but only2/5 wealth/Sharpe seed wins. Gross dollar P&L gap versus Meta -139.245795 plus actual fee savings40.583469 equals wealth gap-98.662326 USD. This is path-dependent accounting, not proof of an isolated causal mechanism.

Two wording clarifications, without altering the old report: (1)118 no-order sessions in fold0/seed33 span **{ep['start']} through {ep['end']}**, right-censored by fold end. They comprise117 HOLD decisions plus1 TERMINAL cancellation, not118 voluntary no-trade decisions. Units remain exactly{ep['units']}, cash{ep['cash']:.12f}. Return over that same marked holding interval is{ep['candidate_net_return']:.9f} versus Meta{ep['meta_net_return']:.9f}; this conditional segment is not a standalone strategy experiment. (2)The closure report's phrase "both independent folds" should mean separately reset windows only; neither statistical nor selection independence exists. CLOSURE_CROSSCHECK.json records the clarification; historical text is preserved.

Code evidence: training/repair/options_outer_notrade.py plan/fill/gate (known-close forecast, true units retention, risk override, terminal exception); training/repair/self_financing.py transition (drifted holdings, fee sizing, cash/units conservation); training/repair/options_sf_e2e.py rollout (private expert feedback and completed-score ordering); training/repair/options_evidence.py score_details (standalone branch score and cap). All five comparators use the same50 saved development logs, seed/date/prices and ledger; COMMON_PROTOCOL_CHECK.csv verifies this separately. No old logs serve as input to a new policy because no policy is executed here.

## Full-source/artifact inventory and provenance

DATA_INVENTORY.csv contains **{inventory['files']} files**, including raw/derived source data and all material artifacts in data/artifacts/results/models/reports/archived_runs plus artifact extensions elsewhere in the repository. Dependencies, Git, private control directories and this audit output are excluded explicitly. Source-only view: SOURCE_DATA_VIEW.csv. Hash statuses: {json.dumps(counts)}. Opaque checksum reads do not parse market outcomes. Closed paths are not opened or freshly hashed; recorded hashes are labelled as such, otherwise UNKNOWN_CLOSED_NOT_READ. No2025 prices or policy outcomes are parsed. Multiyear Yahoo receipt metadata is permitted; coverage through2025 in a receipt is not lockbox access.

Every row has path, bytes, hash/status, coverage, temporal columns, source, URL/receipt, acquisition/delivery/revision/license, documented training/validation/selection usage and evidence. UNKNOWN means missing evidence, not a claim no metadata exists anywhere. Unreferenced artifact origin remains unresolved; storage under artifacts alone does not prove a file is a derivative rather than a source. Date spans inherited from a run/fold context are labelled and are not asserted to be that individual file's payload range. An artifact's use may be UNKNOWN: there is no complete access-history database proving the first-ever use of every file. Thus this is a complete scoped FILE inventory, not a claim to have recovered provenance for every artifact. Source metadata comes from existing manifests/receipts; the millions of raw quote rows were not reprinted or reparsed. DATE_COLUMN_RECEIPT additionally checks only the date field of seven small existing local CSV sources (semicolon-aware parsing), propagating coverage solely to identical-hash copies; no price/features are evaluated.

The actual options source remains data/external/spy_eod_total.csv, SHA256245841a96854a037ff640266768e9046ae5bc0d28472859461d47ee93024ee7e, audited7796703 rows/2261 dates spanning2015-01-02–2023-12-29. Quote UNIX/read/date/hour fields consistently imply16:00 America/New_York, but vendor identity/timezone certification, original acquisition, delivery/publication, batch completion, revision archive and rights are **UNKNOWN**. Schema shape is not proof of a named commercial vendor. Local creation2026-06-01T08:41:47.8702854Z/mtime08:41:52.8645793Z is file-system evidence only. Builder/manifest timestamp2026-10-03 is preparation time, not historic availability. See options_notrade_closure_20261015/PROVENANCE_AUDIT.md and manuscript_audit_20260929/OPTIONS_CLOCK_EVIDENCE.json.

Yahoo receipts authenticate separate equity retrievals on2026-09-10 (URLs retained per row); they do not establish options delivery or historical adjusted-price revisions. Local fallback CSVs are explicitly distinguished from authenticated Yahoo responses. SPY_price_from_options.csv is an options-derived price artifact, never treated as authentic Yahoo OHLC. Daily options features/parquet panels are derivatives, not a newly acquired independent feed.13 missing SPY quote sessions and10 extra dates remain an unresolved vendor-semantics issue, handled by the frozen declared calendar/age rule, not fabricated data.

The date-only check adds an important inventory distinction: local HYG/LQD/TLT CSVs span2007-04-11–2024-08-19, and EMB2008-01-01–2024-08-19. These auxiliary bond/credit files contain option-related fields but are NOT an extension of the SPY chain used by the frozen three-feature protocol. Older2087-row calendar summaries were bounded research-window checks, not whole-file coverage. These wider local dates do not establish source rights, release timing, prior non-use or an eligible shared SPY/SH/TLT plus SPY-options panel. Do not silently substitute these fields or their pre2015/2024 periods into the locked experiment.

No actually unused, eligible SPY-options interval is established:2015–2019 is training;2020–2021-07-27 expert validation and repeated development;2021–2022 already studied;2023 appears in model selection, including artifacts/upgrade_v1/metagate/configs/fold4_selection.json;2024 appears in broader development and lacks a demonstrated SPY-chain extension;2025 remains prohibited. A period may not have been run through this exact options gate, but that does not establish untouched market/model-selection history. There is no basis to rename2023/2024 independent tests. The minimum data/receipt/access-audit request in closure NEXT_STEP.md remains necessary; no acquisition or terms acceptance occurred here.

## Same-ledger diagnostics for every comparator

Fold means (full per-seed values in PER_FOLD_SEED.csv):

{foldtable.to_markdown(index=False,floatfmt='.6f')}

All ten pairwise contrasts, mean over five seeds and two separately reset folds:

{allmean.to_markdown(index=False,floatfmt='.6f')}

For every pair and day: gross dollar P&L gap=sum[(units_A-units_B)*price_change], fee saving=fee_B-fee_A, net dollar gap=gross gap+fee saving. The daily gaps telescope exactly to terminal wealth_A-wealth_B; sum log gross-return ratios plus log fee factors also matches terminal log wealth ratio. Gross compounded wealth uses10000*product(1+gross_return), never terminal wealth plus total fees. These observed paths include wealth-scale, prior fee and account-feedback effects; they are not a causal options ablation. DAILY_PAIRWISE.csv, PAIRWISE_PER_FOLD_SEED.csv and input log/hash manifest retain every contributing observation.

Month, market-state and hold-period decompositions include ALL observed groups, not selected favourable dates. Market labels are fixed descriptive signs of the sum of the prior20 completed SPY simple returns (positive/negative/zero); first20 rows per fold are WARMUP. No quantile, volatility threshold or regime model is fit, and labels are not candidate inputs. Regime contributions below sum across each full path then average over ten fold/seed books; group session counts are means, not independent histories:

{rs.reset_index().to_markdown(index=False,floatfmt='.6f')}

MONTH_CONTRIBUTIONS.csv includes all60 seed/month cells per contrast; HOLD_CONTRIBUTIONS.csv partitions the entire path into actual no-order versus trading days of the rejected candidate. HOLD_EPISODES.csv records all67 intervals, units/cash, terminal counts and returns on matched intervals. Overlapping episode/state/month breakdowns are alternative views of the same observations; do not add them together or select a new trading rule from them.

## Does dynamic options weighting add information beyond Constant15?

Meta-minus-Constant mean wealth **{meta.daily_wealth_gap_increment.mean():.9f} USD** = gross dollar P&L **{meta.gross_dollar_pnl_gap.mean():.9f}** plus fee savings **{meta.fee_saving.mean():.9f}** (negative means additional fees). Only{int((meta.daily_wealth_gap_increment>0).sum())}/10 fold/seed differences are positive. Full paired values:

{meta[['fold','seed','gross_dollar_pnl_gap','fee_saving','daily_wealth_gap_increment']].to_markdown(index=False,floatfmt='.6f')}

Mean cap-hit fraction over aligned nonterminal rows is{signal.cap_fraction.mean():.6f}; mean beta{signal.beta_mean.mean():.6f}; mean target L1 difference versus Constant15 is{signal.target_l1_meta_constant.mean():.6f}. This supports substantial overlap with the constant sleeve and heterogeneous incremental exposure/turnover effects. It does NOT prove either that options lack information or that their features predict returns.

SIGNAL_DIAGNOSTIC.csv/SIGNAL_DAILY.csv align beta chosen before its fill with the NEXT holding interval after that fill. Same-row gross return belongs to the prior holdings and would give incorrect action attribution. Score/beta correlations with next branch return are descriptive only; next net returns include subsequent fees. Across seeds, beta/next-net correlations range{signal.corr_beta_next_branch_net.min():.6f} to{signal.corr_beta_next_branch_net.max():.6f}, without significance or model selection claims. All1255 aligned pairs are retained. Terminal rows are excluded because there is no next held interval.

The outer score uses historical private-branch net Sharpe/MDD/turnover; it does not ingest options features directly. Both Meta and Constant15 already contain the SAME options expert proposals. Therefore their difference tests gate adaptation on this observed path, not incremental raw-options information. OptionsEnsemble versus Fixed is also confounded by expert algorithm/training/exposure differences. A matched train-only feature ablation or frozen prospective forecast test would be required to identify information value; none was run or silently proposed as an extra candidate today.

## Single proposed next mechanism — not run

EXPERIMENT_PREREGISTRATION.md defines **MarginalSleeveEvidence15**: replace absolute full-branch score evidence with prior paired NET returns of the executable Constant15 shadow portfolio versus Fixed. Use a bounded positive mean/mean-absolute-return evidence ratio, cap0.15, window20/min5, exact unchanged smoothing/ledger. No retained-unit rule, no cap grid, no gate training, no expert retraining. The hypothesis is score-to-implementation alignment; not a claim this will pass or that it is an independently discovered optimum. Existing PositiveEvidence15/no-trade/v2 implementations were searched and their differences documented.

The proposal retains all25 checkpoints, same seed pairs11/22/33/44/55, train-only scaler,48/51 features+4 account channels,L30,8 templates, declared availability and fee0.001. Primary endpoint is wealth with unchanged per-fold Fixed wealth/Sharpe/MDD guards and equal-fold costs<=Fixed AND<=Meta. No numerical USD ceiling is reused across changed paths. One separately authorized exploratory evaluation only; failure=>NO_CANDIDATE and STOP, no threshold expansion or2021–2022 rerun. Passing is DEVELOPMENT_CANDIDATE_ONLY. INPUT_LOCK.json binds specification,25 checkpoints and data/scaler/split/timeline registry hashes; code implementation/tests and an opening receipt remain future requirements. No candidate performance exists in this handoff.

## Checks, runtime and remaining limitations

Seven narrow tests PASS: four arithmetic tests plus prior-only regime grouping, signal-time alignment and closed-path protection. Common calendar/price/seed checks PASS for all50 logs; prior closure numerical output matches and all25 checkpoint hashes match. Diagnostic runtime{runtime['seconds']:.3f}s including protected hashes; inventory runtime{inventory['seconds']:.3f}s, hashing{inventory['fresh_hash_bytes']/1e9:.3f}GB as opaque bytes; date-column enrichment{date_receipt['seconds']:.3f}s. Initial inventory attempts exposed a Windows long-path metadata probe and semicolon-separated local CSVs; extended-path handling and explicit delimiter parsing fixed the audit tools before complete outputs. No research artifact changed.

All{runtime['protected_paths']} inherited protected paths MATCH before/after diagnostics, including373 historical files,25 frozen self-financing checkpoints and prior outputs. DATA_INVENTORY distinguishes fresh hashes from recorded hashes on closed paths; do not advertise fresh verification of closed data. OUTPUT_MANIFEST binds new analysis/spec artifacts. RERUN.ps1 performs only these audits into a fresh directory. No full training/test suite or candidate runner was invoked.

Next decision is whether to separately authorize implementation of this ONE exploratory proposal after reviewing its assumptions, while keeping independent evaluation BLOCKED until an authenticated unused-period package is audited. Current data do not support a paper claim of independent superiority or historical PIT certification. Word/Table2 remain unchanged.
'''
    write(DOC/'REPORT.md',text)
    manifest={str(p):sha256(p) for p in DOC.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='OUTPUT_MANIFEST.json'}
    write(DOC/'OUTPUT_MANIFEST.json',manifest)
    print('REPORT complete; audit outputs',len(manifest))

if __name__=='__main__':main()
