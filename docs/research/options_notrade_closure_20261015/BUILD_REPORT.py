"""Assemble closure evidence from completed analysis and existing research receipts."""
import json,subprocess,sys
from pathlib import Path
import pandas as pd
from training.repair.options_cap_study import write,csv
from training.v1.local_data import sha256
from docs.research.options_notrade_closure_20261015.ANALYZE import DOC,OLD,NAME

def main():
    tests=subprocess.run([sys.executable,'-m','unittest','docs.research.options_notrade_closure_20261015.TEST_ANALYZE'],capture_output=True,text=True)
    write(DOC/'TEST_RECEIPT.json',dict(returncode=tests.returncode,stdout=tests.stdout,stderr=tests.stderr,scope='4 analysis-only tests; no full suite/training/policy replay'))
    assert tests.returncode==0
    g=pd.read_csv(DOC/'GUARD_DIAGNOSTIC_PER_SEED.csv');a=pd.read_csv(DOC/'ALLOCATION_PER_FOLD_SEED.csv');m=pd.read_csv(DOC/'ALL_MONTHS_MEAN.csv')
    dd=pd.read_csv(DOC/'DRAWDOWN_EPISODES.csv');receipt=json.loads((DOC/'CHECK_RECEIPT.json').read_text());avg=a.mean(numeric_only=True)
    # Also check the already-published per-seed equal-fold averages, independently of fold results.
    rec=pd.read_csv(DOC/'RECALCULATED_METRICS.csv');old=pd.read_csv(OLD/'PER_SEED.csv');cols=['final_wealth','sharpe','sortino','max_drawdown','turnover','transaction_cost']
    recalculated=rec.groupby(['model','seed'])[cols].mean().sort_index();published=old.set_index(['model','seed'])[cols].sort_index()
    import numpy as np
    np.testing.assert_allclose(recalculated,published,atol=1e-9,rtol=1e-10)
    csv(DOC/'GUARD_FOLD_MEANS.csv',g.groupby('fold').mean(numeric_only=True).reset_index())
    history=[
        ['Cap0.30','options_cap_validation_20261005/PREREGISTRATION.md','68a93c4bf96a7c2f8e0cc1cc12c75a0db759cf8c','395 validation sessions2020-01-02..2021-07-27; baseline360 sessions2021-2022 diagnosed','Legacy target-change ledger; frozen original25','cost168.54 > incumbent166.57 by1.97439 USD; other mean guards pass; cheaper than Fixed170.75','REJECTED; retain0.15; no candidate2021-2022 run'],
        ['Cap0.50','options_cap_validation_20261005/PREREGISTRATION.md','68a93c4bf96a7c2f8e0cc1cc12c75a0db759cf8c','Same reused395 validation and baseline diagnostics','Legacy target-change ledger; frozen original25','cost179.53 > incumbent166.57 by12.96222 USD; other mean guards pass','REJECTED; retain0.15; no candidate2021-2022 run'],
        ['V2 H5/H20 (existing earlier study)','options_v2_20261007/PREREGISTRATION.md','fa3295e40007cb604ecb1f39da4c5f9f6ce4bb12','Two2020 development folds; checkpoints selected using2020-2021 validation','Legacy ledger; original25 frozen','Both fail Sharpe/MDD and Fixed-cost guard; fold1 wealth also fails','BOTH_REJECTED; no extra grid or independent evaluation'],
        ['PositiveEvidence15 original','options_evidence_20261008/CANDIDATE_SPEC.md','b1ef6a16fe4a30c0e95db4c6b95d6be667c46954','Two2020 folds, reused expert validation; historical baseline diagnostics already seen','Legacy ledger; original25 frozen','cost53.565262 > Meta52.895581; both fold wealth/Sharpe/MDD pass','NO_CANDIDATE; stopped'],
        ['PositiveEvidence15 frozen-decision SF accounting control','options_self_financing_20261008/REPORT.md','848628bce43a5bfd080b8870e1e13350699658fa','Same two2020 folds','New SF ledger, old targets/beta held fixed; NOT re-query/retraining','cost55.695988 > Meta54.408565; wealth/Sharpe/MDD pass','NO_CANDIDATE; accounting evidence retained'],
        ['PositiveEvidence15 SF checkpoint re-query','options_sf_e2e_20261008/REPORT.md','ceef8aabf2d70bce809f04e7af5a83f44e03072f','Same two2020 folds','Original25 re-queried with private SF books; NOT retrained','cost55.695893 > Meta54.407186; wealth/Sharpe/MDD pass','NO_CANDIDATE; stopped'],
        ['Self-financing retraining / PositiveEvidence15 check','options_sf_train_20261010/PREREGISTRATION.md','17c69b8 (protocol);10745dcb6df08a88de71a5054573f093c87788a9 (evaluation);25e5e99 (handoff)','Train2015-03-31..2019-12-31; validation2020-01-02..2021-07-27; two2020 folds;360-session2021-07-28..2022-12-29 descriptive evaluation','25 NEW fits x20 epochs; SF train/validation/replay','Positive cost58.268527 > same-run Meta55.331689; all fold performance guards pass','TRAINING_COMPLETED; integration PASS_WITH_LIMITATIONS; candidate rejected, not a rejected ledger correction'],
        ['Outer CostBreakEvenHold15','options_outer_notrade_20261011/CANDIDATE_SPEC.md','d334345f472a8be579e82e89253e34102297308b (lock/run);85b9d85e4924c79b376eab9709bfdded8487c410 (handoff)','Only two2020 candidate folds; prior baseline2021-2022 diagnosis','25 newly SF-trained checkpoints frozen; SF ledger','Fold0 mean wealth -142.462395 USD and Sharpe -0.424439 versus Fixed; both cost guards pass','NO_CANDIDATE; closed;2021-2022 candidate NOT_RUN'],
    ]
    hist=pd.DataFrame(history,columns=['direction','spec_or_report','execution_commit','data_used','accounting_checkpoint_scope','failed_guard','status']);csv(DOC/'DEVELOPMENT_HISTORY.csv',hist)
    write(DOC/'DEVELOPMENT_HISTORY.md','# Development history — evidence, not a new selection exercise\n\n'+hist.to_markdown(index=False)+'\n\nPaths are relative to docs/research. Every row refers to a completed run evidenced by its REPORT and opening/lock receipts. The cap study used its own locked mean validation criterion; later gates have per-fold criteria. Do not retroactively apply one study’s criterion to another. Ledger regimes, checkpoint generations and validation windows differ: dollar metrics across rows are not a controlled ranking. Self-financing is an accounting correction with successful technical integration; its associated candidate rejection does not invalidate that correction.\n\nThe two2020 folds have repeatedly informed development and were already part of expert checkpoint selection. They are neither independent tests nor clean out-of-fold validation.2023 selection and2024 broader development are documented elsewhere; no independent candidate run is claimed. Unrun items: no-trade2021–2022 after gate failure; independent post2023 options evaluation; any new threshold/candidate or training in this closure.\n')
    provenance=[
        ['Vendor and acquisition','UNKNOWN','OPTIONS_CLOCK_EVIDENCE.json:110; source audit source_vendor=UNRECOVERED','CSV identity/schema does not establish vendor, purchase/download date or rights'],
        ['Raw file identity','EVIDENCED','data/external/spy_eod_total.csv; SHA256245841a96854a037ff640266768e9046ae5bc0d28472859461d47ee93024ee7e','SPY is inferred from filename; underlying ticker field absent in audited schema'],
        ['Quote clock / coverage','EVIDENCED_WITH_LIMITATION','OPTIONS_CLOCK_EVIDENCE.json:6-112;7796703 rows,2261 dates,2015-01-02..2023-12-29;QUOTE_UNIXTIME/READTIME/DATE/TIME_HOURS','16:00 clock consistent with America/New_York across audited file; timezone inferred, not vendor-certified; quote time is observation, not delivery'],
        ['Local file timestamps','EVIDENCED_NOT_ACQUISITION','Creation2026-06-01T08:41:47.8702854Z;mtime2026-06-01T08:41:52.8645793Z (filesystem metadata inspected2026-10-15)','Copy/extraction/modification may reset times; no authenticated acquisition or historical delivery inferred'],
        ['Options delivery/publication/batch completion','UNKNOWN','OPTIONS_CLOCK_EVIDENCE.json:45; options_assumed_20261003/SOURCES.json:58-80','No vendor available_at or publication receipt'],
        ['Revision/vintage archive','UNKNOWN','options_assumed_20261003/SOURCES.json:64','No per-record revision effective time; present snapshot is not historical PIT archive'],
        ['Builder/manifest time','EVIDENCED_NOT_HISTORICAL_AVAILABILITY','options_assumed_20261003/MANIFEST.json:2 created_at2026-10-03T06:18:54.569770+00:00','Local preparation timestamp does not establish when historical data could be known'],
        ['Assumed availability','ASSUMPTION_NOT_VENDOR_EVIDENCE','options_assumed_20261003/SOURCES.json:56-80; outer CANDIDATE_SPEC.md','Previous quote session; assumed23:00 NY completion, next SPY session00:00 eligible;23:30 decision; following-close execution;max age7days'],
        ['Calendar discrepancies','EVIDENCED; CAUSE_UNKNOWN','options_assumed_20261003/CALENDAR_AUDIT.json;CALENDAR_DECISIONS.csv','13 missing SPY quote sessions and10 extra dates; explicit exclusions/backward-only carry; no quote fabrication; vendor explanation unrecovered'],
        ['License/entitlement','UNKNOWN','OPTIONS_CLOCK_EVIDENCE.json:57','No research/publication/redistribution entitlement; LICENSED_DATA_NOT_AVAILABLE label does not mean raw2023 quotes absent'],
        ['Yahoo price snapshots','EVIDENCED_RETRIEVAL_ONLY','options_assumed_20261003/SOURCES.json:1-53;SPY2026-09-10T08:37:12.580672Z;SH08:37:14.071107Z;TLT08:37:14.809328Z','Separate Yahoo receipts do not authenticate options vendor or historical price revisions; no2025 response parsed'],
        ['Independent options evaluation set','NOT_ESTABLISHED','options_v2_20261007/POST2023_AUDIT.json;INDEPENDENT_TEST_AUDIT.md;options_cap_validation_20261005/HOLDOUT_AUDIT.md','Raw known through2023;2023 selected on,2024 used in broader development/no options extension;2025 closed'],
    ]
    prov=pd.DataFrame(provenance,columns=['field','status','evidence','interpretation']);csv(DOC/'PROVENANCE_AUDIT.csv',prov)
    inventory=sorted(str(p) for p in Path('data').rglob('*') if p.is_file());oldinventory=json.loads(Path('docs/research/options_outer_notrade_20261011/METADATA_RECEIPT.json').read_text())['inventory']
    assert inventory==oldinventory
    sources=[Path('docs/research/manuscript_audit_20260929/OPTIONS_CLOCK_EVIDENCE.json'),Path('artifacts/upgrade_v1/data_provenance/OPTIONS_SOURCE_AUDIT.json'),Path('docs/research/options_assumed_20261003/SOURCES.json'),Path('docs/research/options_assumed_20261003/MANIFEST.json'),Path('docs/research/options_assumed_20261003/CALENDAR_AUDIT.json'),Path('docs/research/options_v2_20261007/POST2023_AUDIT.json'),Path('docs/research/options_cap_validation_20261005/HOLDOUT_AUDIT.md')]
    write(DOC/'PROVENANCE_RECEIPT.json',dict(inventory=inventory,unchanged_inventory=True,evidence_hashes={str(p):sha256(p) for p in sources},scope='Existing metadata/docs and file stat only; no raw quote parsing, download, terms acceptance or2025 opening'))
    write(DOC/'PROVENANCE_AUDIT.md','# Options provenance audit —2026-10-15\n\n'+prov.to_markdown(index=False)+'\n\nEvidence paths lacking a prefix are under docs/research. Existing source audits were read, not rerun across millions of rows. Protected hash validation binds them and the underlying source. The unchanged41-file data inventory supplies no new options extension. No inference about datasets outside this repository is made. No download or license acceptance was performed. See NEXT_STEP.md for a concrete metadata/data request.\n')
    foldmean=g.groupby('fold').mean(numeric_only=True)
    count=g.groupby('fold')[['wealth_pass','sharpe_pass','mdd_pass']].sum()
    text=f'''# Closure of outer no-trade —2026-10-15

**NO_CANDIDATE — direction closed under its preregistered rule.** Analysis only from commit85b9d85e4924c79b376eab9709bfdded8487c410, branch analysis/options-notrade-closure-20261015. No policy replay, training, threshold search, new method,2021–2022 no-trade run,2025 access, Word/Table2 edit or push.

## Locked guards and consistency

The formal wealth/Sharpe/MDD guards apply to five-seed MEANS separately in each fold. Costs apply to equal-fold/seed means versus BOTH Fixed and MetaCap0.15, tolerance1e-12. Individual-seed pass columns below diagnose consistency; they are NOT additional or replacement acceptance conditions. Recalculation matches the frozen COST_GATE.json exactly.

{g.to_markdown(index=False,floatfmt='.6f')}

Fold0 mean candidate-minus-Fixed wealth **{foldmean.loc[0,'wealth_delta']:.6f} USD**, Sharpe **{foldmean.loc[0,'sharpe_delta']:.6f}**: both FAIL. Four of five seeds fail BOTH; seed33 alone passes. Mean signed MDD improves {foldmean.loc[0,'signed_mdd_delta']:.6f}, so that guard passes despite seeds11/44 individually worsening. Fold1 mean wealth +{foldmean.loc[1,'wealth_delta']:.6f}, Sharpe +{foldmean.loc[1,'sharpe_delta']:.6f}, signed MDD +{foldmean.loc[1,'signed_mdd_delta']:.6f}: official fold guards pass, but only2/5 seeds individually improve wealth/Sharpe and only2/5 pass MDD. This is not broad seed consistency.

Equal-fold mean wealth difference -47.084035 USD and Sharpe -0.141019 remain negative. Averaging does NOT turn rejection into acceptance, but materially dilutes fold0 losses (-142.462395/-0.424439) with fold1 gains. Reporting only the two-fold average would conceal which fold failed and the sparse fold1 seed support. Do not average away the mandatory fold guard. Candidate cost14.748220 <=Fixed59.342458 and <=Meta55.331689; costs pass without any reinterpretation. NO_CANDIDATE remains final.

## All-path accounting versus MetaCap0.15

Each saved log is checked using H_pre=units_before*execution_price, V_pre=cash_before+sum(H_pre), V_previous=cash_before+sum(units_before*previous_price), traded_dollars=(units_after-units_before)*execution_price, fee=0.001*sum(abs(traded_dollars)), cash_after=cash_before-sum(traded_dollars)-fee, equity=cash_after+sum(units_after*execution_price). Gross return=V_pre/V_previous-1; net return=equity/V_previous-1. Actual orders also satisfy post-fee target sizing. This reads logged holdings; it never generates new policy decisions.

Gross compounded wealth is10000*product(1+gross_return). It is NOT terminal net wealth plus sum(cost). Nor is it a new zero-fee policy simulation: observed holdings already depend on earlier fees/decisions. Mean gross wealth: candidate{avg.candidate_gross_wealth:.6f}, Meta{avg.meta_gross_wealth:.6f}; net wealth{avg.candidate_net_wealth:.6f} versus{avg.meta_net_wealth:.6f}. Mean compounded fee drag{avg.candidate_compounded_fee_drag:.6f} versus{avg.meta_compounded_fee_drag:.6f}, distinct from actual dollar cost{avg.candidate_cost:.6f} versus{avg.meta_cost:.6f}.

Exact observed-dollar decomposition: sum over days/assets [(candidate units-Meta units)*price_change] + sum(Meta fee-candidate fee) = final wealth gap. Mean **gross P&L gap {avg.gross_pnl_gap:.6f} + fee savings {avg.fee_saving:.6f} = net wealth gap {avg.wealth_gap:.6f} USD**. Different wealth scale and past decisions are included in the units term, so this is an accounting identity, not a controlled causal treatment effect. DAILY_ACCOUNTING.csv also verifies log(1+gross) and log(1-cost_fraction) contributions to the terminal wealth ratio.

Trade/allocation diagnostics for EVERY seed/fold:

{a[['fold','seed','candidate_adjustments','meta_adjustments','candidate_mean_turnover','meta_mean_turnover','candidate_cost','meta_cost','mean_risky_l1_gap','max_hold_sessions']].to_markdown(index=False,floatfmt='.6f')}

An adjustment means actual risky traded notional >1e-8 USD (numerical reporting tolerance, not a policy threshold). Candidate mean20.2 adjustments versus125.5 Meta, total202 versus1255. Mean daily turnover0.011595 versus0.043047. Mean risky allocation L1 deviation0.169625; with cash included0.273042. These are sums of absolute fractional-weight differences, not percent portfolio lost. Actual weight fractions still drift on no-trade days: mean125.5 between-row weight-change days despite20.2 trades. HOLD means unchanged cash/units, NOT constant fractions. All67 no-order runs are listed in HOLD_EPISODES.csv; pooled median7 sessions, maximum118 (fold0 seed33), with right-censor flags. This long-hold seed happens to pass fold0 individual guards, so duration alone does not prove harmfulness.

## Calendar-wide contribution and drawdown

Every calendar month is included below; no favourable-session selection. Values are seed-mean contributions in USD, each fold resets capital. Sum each fold's monthly net gaps to its terminal candidate-minus-Meta gap. Do not sum both independent folds and call it continuous yearly wealth.

{m[['fold','month','net_dollar_gap','gross_dollar_gap','fee_saving','spy_pnl_gap','sh_pnl_gap','tlt_pnl_gap','candidate_min_dd','meta_min_dd']].to_markdown(index=False,floatfmt='.6f')}

Fold0 February/March/April contribute -88.984291/-128.752511/-99.238138 USD net relative to Meta; May/June partly offset with +67.171129/+34.774952. April SPY dollar P&L difference is -155.519448, partially offset by SH +52.415174. These are logged exposure/scale associations, not an oracle assertion that a particular unexecuted trade should have been chosen. Fold1 September–November are negative, July/August/December positive. All60 seed/month rows and all1265 daily rows are exported.

Global drawdown peak/trough pairs, recomputed with initial10000 equity included:

{dd[['fold','seed','model','peak_date','trough_date','mdd']].to_markdown(index=False,floatfmt='.6f')}

DRAWDOWN_EPISODES.csv includes recovery or UNRECOVERED_WITHIN_FOLD and the other policy's drawdown on the same trough date. Monthly minima use each policy's running peak since fold start; they are not additive drawdown contributions. Four/five fold0 candidate troughs are March18; seed33 instead troughs June5. Fold1 troughs occur September23, October30 or November10. Mean MDD can improve while wealth/Sharpe worsen, and troughs/peaks need not align between policies. No causal attribution of MDD by simply summing daily drawdowns is valid.

## Interpretation and closure

Observation: large fee reduction coexists with different exposures/long holds, lower gross P&L and lower net wealth/Sharpe, especially fold0. Hypothesis only: the one-session past-mean break-even forecast and retained exposures may miss useful reallocations during changing regimes. This study does not isolate forecast error, holding duration, cash exposure or individual trade suppression as the cause. We do not turn the bad months into a new regime rule or threshold. The existing negative result closes this registered outer no-trade direction; it does not prove every conceivable no-trade rule fails.

DEVELOPMENT_HISTORY.md/CSV separates old cap tests, PositiveEvidence15 ledger stages, fresh self-financing training and this candidate. The same2020 folds were reused repeatedly and for expert checkpoint selection. No independent test claim is warranted. PROVENANCE_AUDIT.md/CSV retains vendor/acquisition/delivery/revision/license UNKNOWN and distinguishes genuine source clocks from modeled availability.

## Verification and handoff

Only4 new arithmetic-analysis tests ran (gross compounding, exact dollar/log attribution, corrupted fee/calendar detection, all hold-run enumeration). No full research tests/train/replay.50 saved logs and1265 candidate days validated; published per-fold and per-seed metrics match. Runtime{receipt['seconds']:.3f}s including before/after hashes. All{receipt['protected_paths']} protected/input paths match, covering original373, frozen25 checkpoints, CORE48 and prior no-trade outputs. CHECK_RECEIPT.json, INPUT_MANIFEST.json, TEST_RECEIPT.json and OUTPUT_MANIFEST.json record evidence. RERUN.ps1 regenerates analysis into a fresh directory. Historical artifacts stay in place.

Next action: obtain and review the specific provenance/unused-period package in NEXT_STEP.md, without opening strategy outcomes or accepting terms. No new candidate is justified by these logs alone; require an independently motivated hypothesis and a genuinely sealed evaluation protocol before separately authorizing another experiment. INDEPENDENT_TEST_BLOCKED remains.
'''
    write(DOC/'REPORT.md',text)
    files={str(p):sha256(p) for p in DOC.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='OUTPUT_MANIFEST.json'}
    write(DOC/'OUTPUT_MANIFEST.json',files)

if __name__=='__main__':main()
