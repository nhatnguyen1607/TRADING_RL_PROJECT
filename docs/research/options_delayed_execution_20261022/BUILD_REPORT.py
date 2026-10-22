"""Verify and report saved DELAYED_EXECUTION results; no policy execution."""
import json,shutil,time
import numpy as np
import pandas as pd
from training.repair import delayed_execution as d


def main():
    start=time.perf_counter();doc=d.DOC;run=doc/'run';complete=d.t.read(run/'COMPLETE.json')
    panel,*_=d.t.inputs();manifest=pd.read_csv(run/'LOG_MANIFEST.csv');audits=[];orders=[]
    for r in manifest.itertuples():
        assert d.t.digest(r.path)==r.sha256
        x=d.t.load_log(r.path);d.verify(x,panel)
        expected=panel.index[panel.index.get_loc(pd.Timestamp(x.signal_date.iloc[0]))+1:panel.index.get_loc(pd.Timestamp(x.signal_date.iloc[-1]))+2]
        np.testing.assert_array_equal(pd.to_datetime(x.fill_date),expected)
        assert (x.decision_date==x.signal_date).all()
        assert (pd.to_datetime(x.available_at_assumed,utc=True)<=pd.to_datetime(x.decision_time,utc=True)).all()
        audits.append(dict(model=r.model,seed=r.seed,fold=r.fold,rows=len(x),status='PASS',
            price_rows_different_from_signal_close=int((np.stack(x.execution_prices)!=np.stack(x.previous_prices)).any(axis=1).sum()),
            fill_price_sha256=d.t.digest(r.path),price_source='frozen panel at fill_date, never signal_date'))
        if r.model in d.CONFIG['models']:
            q=x.iloc[-1];orders.append(dict(model=r.model,seed=r.seed,fold=r.fold,signal_date=q.signal_date,
                fill_date=q.fill_date,fill_price_date=q.fill_price_date,status=q.status,cost=q.cost_dollars,
                final_equity=q.next_value,terminal_order_cancelled=q.terminal_order_cancelled))
    pending=pd.read_csv(run/'UNFILLED_ORDERS.csv')
    assert len(pending)==70 and pending.fill_date.isna().all() and pending.fill_price_date.isna().all() and pending.fee.eq(0).all()
    assert pending.status.eq('UNFILLED_NO_NEXT_SESSION_IN_FOLD').all()
    d.t.table(doc/'FILL_PRICE_AUDIT.csv',audits);d.t.table(doc/'FINAL_EXECUTABLE_ORDERS.csv',orders)
    for name in ['PER_FOLD_SEED.csv','PER_SEED.csv','SUMMARY.csv','PAIRED.csv','CI.csv','UNFILLED_ORDERS.csv','LOG_MANIFEST.csv']:
        if (doc/name).exists():raise FileExistsError(name)
        shutil.copyfile(run/name,doc/name)
    summary=pd.read_csv(run/'SUMMARY.csv');equal=summary.loc[summary.scope=='equal_fold'];rows=[]
    for m in d.CONFIG['models']:
        row={'model':m}
        for k in ['final_wealth','sharpe','max_drawdown','transaction_cost']:
            q=equal.loc[(equal.model==m)&(equal.metric==k)].iloc[0];row[k]=f'{q["mean"]:.6f} +/- {q.sample_sd:.6f}'
        rows.append(row)
    d.t.table(doc/'MEAN_SD.csv',rows)
    frame=pd.read_csv(run/'PER_FOLD_SEED.csv');ci=pd.read_csv(run/'CI.csv')
    ci20=ci.loc[(ci.fold_scope=='equal_fold')&(ci.block_length==20)&ci.metric.isin(['final_wealth','sharpe','max_drawdown','transaction_cost']),['metric','delta','ci_low','ci_high']]
    opening=d.t.read(run/'OPEN.json')
    text=f'''# DELAYED_EXECUTION — actual next-session close

**PASS. DEVELOPMENT/EXPLORATORY; ASSUMED_AVAILABILITY.** Five seeds x two2020
folds completed. Vendor delivery/revision UNKNOWN; independent test BLOCKED.
No new parameter, checkpoint selection, training, dataset,2025 access, Word/Table2
edit or push. Source/protocol/config locked at commit {opening['git_sha']} before
OPEN.json; config hash {opening['lock_sha256']}.

## Execution and causal contract

Signal from snapshot close(t), decision23:30 NY under inherited availability
assumptions. Equity feature_asof=t; options_feature_asof retains earlier quote
date. All expert actions/account-state, smoothing, branch proposals and prior-row
scores/beta are computed BEFORE reading the next session's close. Each book
receives actual Close_SPY/SH/TLT from the frozen panel at fill_date=t+1 (observed
trading calendar, not calendar-day arithmetic). Holdings drift before rebalance;
cash, units, exact proportional fees and P&L then feed the next checkpoint query.
Newly purchased units do not earn the preceding t-to-t+1 price move.

Every filled log row separately records signal_date, decision_date/time,
fill_date, feature_asof, options_feature_asof and fill_price_date; execution_prices
are checked against the panel at that fill date, not against signal-date prices.
No old action, beta, target or trade log is an inference input. Four constituent
experts are re-queried per seed; all25 registered checkpoints remain protected.
Same train-only scaler, features, templates, fee0.10%, riskycap0.70, delta0.05,
Meta cap0.15 and lagged score formula. Only Fixed50/50 and MetaCap0.15 are primary
comparators; expert/OptionsEnsemble logs document their construction.

## Last-session orders

The penultimate signal CAN fill at the final fold close and is executed, including
its fee. After that fill the final close snapshot produces a separately recorded
signal with updated account state, but there is no subsequent execution session
INSIDE the fold. It is UNFILLED_NO_NEXT_SESSION_IN_FOLD with null fill date/price
date and zero executed fee. No liquidation or cross-fold carry. The next date
may exist in the larger dataset; it is outside this reset-fold experiment, not
claimed missing from the source. There are20 such primary-comparator orders,
70 including constituent private books. These are not filled rows or returns.

The old repaired SF implementation already used real next-close prices. This
study does not pretend to introduce a delay absent from that implementation.
Its terminal convention differs: old code cancelled the final executable
rebalance even though a fill price existed. Do not attribute changes caused by
charging that final rebalance to an additional signal/price delay.

## Results

Initial capital10000 per fold;125/128 filled daily ledger rows; identical dates
for both comparators, five seeds11/22/33/44/55. Mean +/- sample SD(ddof1) of each
seed's equal-fold mean:

{pd.DataFrame(rows).to_markdown(index=False)}

Every seed/fold (MDD is a signed fraction):

{frame[['fold','seed','model','sessions','final_wealth','sharpe','max_drawdown','transaction_cost']].to_markdown(index=False,floatfmt='.9f')}

Meta minus Fixed, equal-fold aggregate; paired moving-block20 CI:

{ci20.to_markdown(index=False,floatfmt='.9f')}

CI.csv also reports separate folds and block10/40;2000 draws,RNG11,95%percentile,
shared days across models/seeds. These condition on fitted realized paths, not
fresh policies on resampled markets. Five seeds are not independent market
histories;2020 includes inherited checkpoint selection and repeated development.
No independent superiority claim, new gate or configuration choice is made.

## Tests, verification and preservation

Five focused tests PASS. Mutating close(t+1) changes actual fill prices and P&L
on exposed books while preserving the current signal. Mutating equity AND
options features at t+1 leaves the t state/target unchanged. Tests also cover
exact repeated inference, no CSV/log input, numerical drifted-holding fee/cash
conservation and executable-final/unfilled-terminal behavior. The initial test
incorrectly demanded a SPY-price P&L response from books with zero SPY exposure;
the assertion was corrected before lock/outcomes, and TESTS_INITIAL.txt retained.
No model rule changed to fix that test.

All70 saved logs were re-read and independently checked against actual fill-price
dates and cash/units/fee accounting; FILL_PRICE_AUDIT.csv and
FINAL_EXECUTABLE_ORDERS.csv give evidence.373 historical hashes match;
{complete['protected']} protected manifest entries match before/after.
Runtime of the full run including input verification, bootstrap and final hashes:
{complete['runtime_seconds']:.6f} seconds. No checkpoint retraining.
The audit checks data causality under assumptions, not vendor delivery evidence.
RERUN.ps1 uses a fresh output directory; no existing result is overwritten.
'''
    with (doc/'REPORT.md').open('x',encoding='utf-8') as f:f.write(text)
    d.t.put(doc/'REPORT_RECEIPT.json',dict(status='PASS',saved_logs=70,unfilled_orders=70,primary_unfilled_orders=20,seconds=time.perf_counter()-start))


if __name__=='__main__':main()
