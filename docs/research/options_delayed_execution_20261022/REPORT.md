# DELAYED_EXECUTION — actual next-session close

**PASS. DEVELOPMENT/EXPLORATORY; ASSUMED_AVAILABILITY.** Five seeds x two2020
folds completed. Vendor delivery/revision UNKNOWN; independent test BLOCKED.
No new parameter, checkpoint selection, training, dataset,2025 access, Word/Table2
edit or push. Source/protocol/config locked at commit 3a76b77f228f6480b9fd3f3c26e4d3c323a12776 before
OPEN.json; config hash d7f968bc4e604a4d1b40859b6c3e38b8670a60e2e9aa53cd1c9fb448ec8e7264.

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

| model       | final_wealth                | sharpe                | max_drawdown           | transaction_cost       |
|:------------|:----------------------------|:----------------------|:-----------------------|:-----------------------|
| Fixed50_50  | 10334.667615 +/- 177.002607 | 0.921795 +/- 0.523173 | -0.046224 +/- 0.013392 | 59.804407 +/- 9.627216 |
| MetaCap0.15 | 10386.284954 +/- 163.143272 | 1.080323 +/- 0.448806 | -0.044029 +/- 0.013084 | 55.754591 +/- 8.885214 |

Every seed/fold (MDD is a signed fraction):

|   fold |   seed | model       |   sessions |    final_wealth |       sharpe |   max_drawdown |   transaction_cost |
|-------:|-------:|:------------|-----------:|----------------:|-------------:|---------------:|-------------------:|
|      0 |     11 | Fixed50_50  |        125 | 10855.303866316 |  2.400573542 |   -0.028158240 |       66.947412308 |
|      0 |     11 | MetaCap0.15 |        125 | 11062.763045226 |  2.593862510 |   -0.033741788 |       62.217880293 |
|      0 |     22 | Fixed50_50  |        125 | 10402.205490721 |  1.122151782 |   -0.055885676 |       55.148201776 |
|      0 |     22 | MetaCap0.15 |        125 | 10438.392342165 |  1.286050078 |   -0.051040947 |       50.473022083 |
|      0 |     33 | Fixed50_50  |        125 | 10048.901350282 |  0.161652954 |   -0.071654972 |       65.404058458 |
|      0 |     33 | MetaCap0.15 |        125 | 10167.770240050 |  0.498201482 |   -0.058138037 |       62.767553888 |
|      0 |     44 | Fixed50_50  |        125 | 10755.985809168 |  1.524636018 |   -0.058849134 |       66.026848527 |
|      0 |     44 | MetaCap0.15 |        125 | 10772.587759908 |  1.589242908 |   -0.055813589 |       59.880636499 |
|      0 |     55 | Fixed50_50  |        125 | 10578.431779657 |  1.385076641 |   -0.060174651 |       56.047961960 |
|      0 |     55 | MetaCap0.15 |        125 | 10587.884034175 |  1.389205873 |   -0.064525453 |       53.965488154 |
|      1 |     11 | Fixed50_50  |        128 |  9812.657422940 | -1.585296446 |   -0.031415412 |       59.869097733 |
|      1 |     11 | MetaCap0.15 |        128 |  9831.656076564 | -1.325631228 |   -0.029565781 |       56.330929929 |
|      1 |     22 | Fixed50_50  |        128 | 10199.449435098 |  1.596640281 |   -0.014322475 |       39.426896233 |
|      1 |     22 | MetaCap0.15 |        128 | 10208.439471725 |  1.690124925 |   -0.013216989 |       38.284481484 |
|      1 |     33 | Fixed50_50  |        128 | 10069.901508403 |  0.466289830 |   -0.025460008 |       76.346694573 |
|      1 |     33 | MetaCap0.15 |        128 | 10092.924080482 |  0.626692831 |   -0.023587835 |       70.533317508 |
|      1 |     44 | Fixed50_50  |        128 | 10194.275993674 |  0.737431386 |   -0.058853181 |       63.767339360 |
|      1 |     44 | MetaCap0.15 |        128 | 10248.611718559 |  0.941211888 |   -0.057032706 |       58.653478955 |
|      1 |     55 | Fixed50_50  |        128 | 10429.563494220 |  1.408793216 |   -0.057466448 |       49.059555849 |
|      1 |     55 | MetaCap0.15 |        128 | 10451.820771023 |  1.514269020 |   -0.053623634 |       44.439118101 |

Meta minus Fixed, equal-fold aggregate; paired moving-block20 CI:

| metric           |        delta |       ci_low |      ci_high |
|:-----------------|-------------:|-------------:|-------------:|
| final_wealth     | 51.617338940 | 26.482936665 | 93.874947176 |
| sharpe           |  0.158528108 |  0.061156152 |  0.263474826 |
| max_drawdown     |  0.002195344 |  0.000487871 |  0.003791612 |
| transaction_cost | -4.049815988 | -5.339442166 | -2.555636467 |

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
4315 protected manifest entries match before/after.
Runtime of the full run including input verification, bootstrap and final hashes:
62.265003 seconds. No checkpoint retraining.
The audit checks data causality under assumptions, not vendor delivery evidence.
RERUN.ps1 uses a fresh output directory; no existing result is overwritten.
