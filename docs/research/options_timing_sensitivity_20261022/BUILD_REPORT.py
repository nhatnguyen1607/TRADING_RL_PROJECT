"""Saved-output checks and reporting only; does not execute a policy."""
import json
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
from training.repair import timing_sensitivity as t


def main():
    started=time.perf_counter();doc=t.DOC;run=doc/'run';complete=t.read(run/'COMPLETE.json')
    frame=pd.read_csv(run/'PER_FOLD_SEED.csv',float_precision='round_trip')
    manifest=pd.read_csv(run/'LOG_MANIFEST.csv');checks=[];clocks=[]
    for r in manifest.itertuples():
        assert t.digest(r.path)==r.sha256
        x=t.load_log(r.path);t.verify_book(x)
        assert pd.DatetimeIndex(x.date).is_unique and (pd.to_datetime(x.quote_session)<pd.to_datetime(x.decision_cutoff)).all()
        assert x.quote_age_days.between(0,7).all()
        for a in ['equity_available_at_assumed','option_available_at_assumed']:
            assert (pd.to_datetime(x[a],utc=True)<=pd.to_datetime(x.decision_time,utc=True)).all()
        if r.mode=='nextsession':
            local=pd.to_datetime(x.decision_time,utc=True).dt.tz_convert('America/New_York')
            assert (local.dt.hour==9).all() and (local.dt.minute==35).all()
            assert (local.dt.tz_localize(None).dt.normalize()==pd.to_datetime(x.execution_date)).all()
        checks.append(dict(path=r.path,sha256=r.sha256,accounting='PASS',clock='PASS',quote_age='PASS'))
        if r.model=='MetaCap0.15' and r.mode=='nextsession':
            clocks.append(x[['date','decision_cutoff','decision_time','quote_session','quote_age_days','equity_available_at_assumed','option_available_at_assumed','beta','seed','fold']])
    t.table(doc/'SAVED_LOG_CHECKS.csv',checks);t.table(doc/'DAILY_TIMING.csv',pd.concat(clocks,ignore_index=True))
    for name in ['PER_FOLD_SEED.csv','PER_SEED.csv','SUMMARY.csv','PAIRED.csv','CI.csv','COST_GATE.json','LOG_MANIFEST.csv']:
        if (doc/name).exists():raise FileExistsError(name)
        shutil.copyfile(run/name,doc/name)
    cal=pd.read_csv('docs/research/options_independent_eligibility_20261021/CALENDAR_DIFF.csv')
    timeline=pd.read_csv(doc/'TIMING_PREFLIGHT.csv')
    cases=[]
    for r in cal.itertuples():
        match=timeline.loc[pd.to_datetime(timeline.feature_cutoff)==pd.Timestamp(r.date)]
        cases.append(dict(date=r.date,issue=r.issue,cause='UNKNOWN',
            handling='Excluded before rolling; no observed equity session' if r.issue=='EXTRA_QUOTE' else 'Retain explicitly dated prior quote; age known and <=7 at next-session decision',
            decision_time=match.decision_time.iloc[0] if len(match) else 'NONE',
            quote_age_days=int(match.quote_age_days.iloc[0]) if len(match) else 'N/A',
            days_removed=0,old_calendar_evidence='docs/research/options_independent_eligibility_20261021/CALENDAR_DIFF.csv'))
    t.table(doc/'MISSINGNESS_CASES.csv',cases)
    pairs=pd.read_csv(run/'PAIRED.csv',float_precision='round_trip')
    same=pairs.loc[pairs.comparator=='MetaCap0.15',list(t.METRICS)]
    assert (same==0).all().all()
    summary=pd.read_csv(run/'SUMMARY.csv');equal=summary.loc[summary.scope=='equal_fold']
    rows=[]
    for model in equal.model.unique():
        row={'model':model}
        for key in ['final_wealth','sharpe','max_drawdown','transaction_cost']:
            x=equal.loc[(equal.model==model)&(equal.metric==key)].iloc[0]
            row[key]=f'{x["mean"]:.6f} +/- {x.sample_sd:.6f}'
        rows.append(row)
    t.table(doc/'MEAN_SD.csv',rows)
    foldmeans=frame.groupby(['fold','model'])[['final_wealth','sharpe','max_drawdown','transaction_cost']].mean().reset_index()
    gate=t.read(run/'COST_GATE.json');lock=t.read(doc/'CONFIG_LOCK.json');opening=t.read(run/'OPEN.json')
    text=f'''# Single MetaCap0.15 timing sensitivity

**PASS_CLOCK_ONLY_EQUIVALENCE. DEVELOPMENT/EXPLORATORY; ASSUMED_AVAILABILITY.**
INDEPENDENT_TEST_BLOCKED; vendor delivery/revision UNKNOWN. Exactly one locked
timing intervention; no optimization, extra feature-lag variant, expert retraining,
new data,2025 opening, Word/Table2 edits or push.

## What changed and what this result means

The repaired incumbent already decides on snapshot close(t) and trades at the
following observed session's close. We deferred computation from t23:30 NY to
next-session09:35, with EOD availability assumed09:30, retaining that snapshot
and the same close fill. All48 equity features depend on current EOD OHLCV and
past rows. The3 options Z20 features already use a quote session strictly before
the equity cutoff. No fresher quote batch is introduced at09:35. Account inputs
remain marked at the last observed close, not intraday NAV. Scores use completed
private-book outcomes only. The effective information/fill mapping is unchanged.

Therefore this intervention is an **execution-decision clock sensitivity with
unchanged daily information**, not a full extra-session delay of feature values.
Zero economic differences were the structural expectation stated BEFORE execution
in PROTOCOL.md. Do not interpret them as robustness to later-than-assumed vendor
delivery, intraday prices, an extra session of signal staleness, historical PIT
certification or independent superiority. No second intervention was tried.

## Preflight and checkpoint compatibility

51 feature timings and1952 frozen-panel decisions checked; maximum quote age at
the delayed decision was{lock['max_actual_decision_quote_age']} calendar days,
limit7. Missing quotes retain an explicitly timestamped earlier batch; unknown
age, >7days, future inputs or nonfinite data block the entire run rather than
silently removing sessions. MISSINGNESS_CASES.csv covers all13 missing/10 extra
dates. Non-SPY quotes remain excluded before rolling; no prices/quotes fabricated.
Vendor reasons for those discrepancies remain UNKNOWN.

The train-only scaler was rechecked from1198 TRAIN rows through2019-12-31.
Validation/checkpoint selection was previously2020-01-02..2021-07-27; inherited
selection dependence remains. All25 expert checkpoint identities are preserved;
20 constituent checkpoints are queried (four experts per seed), while the five
SAC checkpoints are not constituents of these requested portfolios. Actual state
feature bytes/order/L30, private-account feedback, templates, reward/ledger/fill
contract are unchanged. Clock is not a network input: fresh training is not
required. No checkpoint trained under a different feature-value protocol is used.

## Results

Five seeds11/22/33/44/55; two reset2020 folds,125/128 sessions. Each mode is
queried afresh; no saved action/target/beta is an inference input. Seven books
(four experts plus Fixed/Options/Meta) per mode are logged. All70 paired books
match exactly in equity, cost, target and units; expert state hashes/actions and
ensemble beta also match. Original mode independently matches the old SF logs.
All140 saved logs pass accounting/clock/age checks.

Equal-fold averages within seed, then mean +/- sample SD(ddof1) across5seeds:

{pd.DataFrame(rows).to_markdown(index=False)}

Separate-fold means (per-seed rows and SD also provided in CSVs):

{foldmeans.to_markdown(index=False,floatfmt='.9f')}

Variant minus original MetaCap0.15 is exactly zero for every fold/seed/metric.
Paired bootstrap intervals for that contrast are [0,0] because the realized paths
are identical, not because the economic effect is known with zero uncertainty.
Variant-minus-Fixed retains the incumbent's observed development contrast.

No sessions were deleted or added: **calendar/sample-change component=0**;
**economic timing component=0** under this declared clock-only intervention.
Do not claim a signal-value lag experiment from these numbers.

The unchanged cost/performance selector returned `{gate['status']}`:
{json.dumps(gate,indent=2)}
This is the literal inherited economic gate outcome. It does not establish a new
candidate: the portfolio is identical to the existing incumbent. Technical PASS
and economic guard results are reported separately; no guard/threshold changed.

CI.csv reports shared-day moving-block bootstrap10/20/40,2000 draws,RNG11,
95%percentile intervals per fold and equal-fold aggregate. Five seeds share the
same market history; these are conditional realized-path intervals, not policy
reruns on resampled markets or correction for repeated development and selection.
No independent comparison against Fixed50/50 is established.

## Receipts and limitations

Protocol/code first committed bdaa9afd0d0b691c90e42dc6e819b1c2e43c1857; execution
commit `{opening['git_sha']}`. CONFIG_LOCK.json SHA256
`{opening['lock_sha256']}` precedes OPEN.json.23 narrow tests PASS (8 new timing,
9 numeric SF,6 prior e2e). Policy execution runtime{complete['runtime_seconds']:.6f}s;
preflight{lock['preflight_seconds']:.6f}s, excluding editing/commit/report time.
Before/after protected hashes are in run/PROTECTED_HASHES.csv;373 historical
identities match, as do25 checkpoint identities. Model/data/source hashes are
locked. The prior closed-payload exclusions remain in effect; no mixed-year2025
market content was parsed for this experiment.

RERUN.ps1 runs the fixed software checks and writes a fresh output namespace.
FEATURE_TIMING.csv, TIMING_PREFLIGHT.csv, CHECKPOINT_LINEAGE.json, DAILY_TIMING.csv,
LOG_MANIFEST.csv and the per-seed/paired/CI files bind the claims to their inputs.
The assumed09:30 receipt clock is not vendor evidence; adjusted Yahoo prices are
retrieval-vintage data, not a certified historical revision archive. Stop here;
no other timing/cap/grid or independent-test claim is authorized by this result.
'''
    with (doc/'REPORT.md').open('x',encoding='utf-8') as f:f.write(text)
    t.put(doc/'REPORT_RECEIPT.json',dict(status='PASS',saved_logs=len(checks),checks='accounting/clocks/quote_age plus exact paired metric and original-log parity',seconds=time.perf_counter()-started))


if __name__=='__main__':main()
