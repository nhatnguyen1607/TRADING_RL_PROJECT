"""Presentation only: run after completed training, evaluation and saved verification."""
import json
import shutil
from pathlib import Path
import pandas as pd
from training.repair.options_sf_train import ROOT,DOC,o,sha256
from training.v1.local_data import write_once

PRIMARY=['DQN','AC','SAC','Fixed50_50','OptionsEnsemble','MetaCap0.15','Constant15','PositiveEvidence15']
METRICS=['final_wealth','sharpe','sortino','max_drawdown','turnover','transaction_cost']

def save(name,frame):write_once(DOC/name,frame.to_csv(index=False))
def copy(source,name):
    target=DOC/name
    if target.exists():assert sha256(source)==sha256(target)
    else:shutil.copyfile(source,target)

def main():
    out=ROOT/'evaluation';complete=json.loads((out/'COMPLETE.json').read_text());verified=json.loads((ROOT/'SAVED_VERIFICATION.json').read_text())
    assert complete['fits']==25 and verified['status']=='PASS'
    gate=json.loads((out/'COST_GATE.json').read_text());lock=json.loads((ROOT/'CONFIG_LOCK.json').read_text())
    per=[];pairs=[];cis=[];summaries=[];folds=[]
    for group in lock['config']['eval_groups']:
        p=pd.read_csv(out/group/'PER_SEED.csv');p=p[p.model.isin(PRIMARY)].copy();p.insert(0,'group',group);per.append(p)
        f=pd.read_csv(out/group/'PER_FOLD_SEED.csv');folds.append(f[f.model.isin(PRIMARY)])
        paired=pd.read_csv(out/group/'PAIRED_COMPARISONS.csv').groupby(['model','comparator','seed'])[METRICS].mean().reset_index()
        paired.insert(0,'group',group);pairs.append(paired)
        ci=pd.read_csv(out/group/'CI.csv');ci.insert(0,'group',group);cis.append(ci)
        summary=pd.read_csv(out/group/'SUMMARY.csv');summary=summary[summary.model.isin(PRIMARY)].copy();summary.insert(0,'group',group);summaries.append(summary)
    per=pd.concat(per,ignore_index=True);paired=pd.concat(pairs,ignore_index=True);ci=pd.concat(cis,ignore_index=True);summary=pd.concat(summaries,ignore_index=True)
    assert len(per)==80 and len(pd.concat(folds))==120 and len(paired)==50
    save('PER_SEED.csv',per);save('PER_FOLD_SEED.csv',pd.concat(folds,ignore_index=True));save('PAIRED_COMPARISONS.csv',paired);save('PAIRED_CI.csv',ci);save('SUMMARY.csv',summary)
    for name,source in [('CHECKPOINT_AUDIT.csv',out/'CHECKPOINT_AUDIT.csv'),('LOG_MANIFEST.csv',out/'LOG_MANIFEST.csv'),
        ('REPLAY_RECEIPT.csv',out/'REPLAY_RECEIPT.csv'),('REGISTRY_LOCK.json',ROOT/'REGISTRY_LOCK.json'),
        ('COST_GATE.json',out/'COST_GATE.json'),('SAVED_VERIFICATION.json',ROOT/'SAVED_VERIFICATION.json'),
        ('SAVED_LOG_CHECKS.csv',ROOT/'SAVED_LOG_CHECKS.csv'),('VALIDATION_REPLAY_CHECKS.csv',ROOT/'VALIDATION_REPLAY_CHECKS.csv'),
        ('RESUME_STATE_CHECKS.csv',ROOT/'RESUME_STATE_CHECKS.csv')]:copy(source,name)
    def table(group):
        rows=[];s=summary[summary.group==group].set_index(['model','metric'])
        for m in PRIMARY:
            row={'model':m}
            for metric in METRICS:
                r=s.loc[(m,metric)];digits=2 if metric in ['final_wealth','transaction_cost'] else 5
                row[metric]=f'{r["mean"]:.{digits}f} +/- {r["sample_sd"]:.{digits}f}'
            rows.append(row)
        return pd.DataFrame(rows).to_markdown(index=False)
    dispatch=[json.loads(p.read_text()) for p in (ROOT/'dispatch').glob('*/COMPLETE.json')]
    assert dispatch and all(r['exit_code']==0 for r in dispatch[-1]['results'])
    runtime=dict(pilot=json.loads((ROOT/'PILOT_RECEIPT.json').read_text()),
        dispatch_wall_seconds=sum(r['seconds'] for r in dispatch),sum_fit_wall_seconds=complete['training_seconds'],
        evaluation_seconds=complete['evaluation_seconds'],saved_verification_seconds=verified['seconds'],
        interrupted_dispatch_wall_seconds=None,total_dispatch_wall_seconds=None,
        scope='Completed resumed dispatcher only; original dispatcher was interrupted without completion receipt. Fit seconds preserve completed epoch work, excluding any abandoned partial epoch and startup hash checks.')
    write_once(DOC/'RUNTIME.json',json.dumps(runtime,indent=2))
    costs=per[per.group=='development'].groupby('model').transaction_cost.mean()
    paired_mean=paired.groupby(['group','model','comparator'])[METRICS].mean().reset_index()
    text=f'''# Fresh self-financing training and evaluation — started2026-10-10, resumed2026-10-11

**{gate['status']} / INDEPENDENT_TEST_BLOCKED. Technical PASS_WITH_LIMITATIONS.** All25 NEW expert fits completed20 epochs each (500 epochs,584000 training transitions), selected solely by validation. All eight requested comparator rows ran with matching seeds, dates, self-financing books and fees. No beta grid, historical checkpoint substitution, Word/Table2 edit, push or2025 evaluation.

Branch research/options-self-financing-train-20261010; parent8d88fbe116c8a6b826a8aac69b838ed9470c5845. Policy/config source commit17c69b8; launch receipt commit a1f80d7. Later verifier/reporting commits do not change any CONFIG_LOCK source hashes. Final handoff SHA is supplied separately. See EXECUTION_LINEAGE.json, CONFIG_LOCK.json and REGISTRY_LOCK.json.

## Part A: prior re-query versus frozen-target replay

PART_A_FOLD_SEED.csv preserves unrounded deltas by fold/seed. Nonterminal Meta beta changes341 at1e-12,298 at1e-6,21 at1e-3; Positive483/381/13. Max absolute beta changes0.00218642361445498 and0.0014522813074666577; pooled medians including zeros are0. Actual nonterminal target/execution changes343 and491; cancelled terminal proposals are separated from terminal holdings drift.

Equal-fold/seed mean cost changes are-0.0013791633840299401 USD (Meta) and-0.000094907871747969971 USD (Positive). Average absolute daily-difference totals are0.024557986024128901 and0.012752091546609159 USD: signs cancel, and small beta changes act on branch differences with smoothing. Hence old/new mean costs round to the same54.41 and55.70, despite true changes. Wealth changes+0.0279295155993168 and+0.0062840015227266111 USD. Individual fold costs need not match cents; see PART_A.md. No old-log policy-input bug was found and no old run was overwritten.

## What changed in this experiment

The25 old checkpoints remain immutable. THIS experiment initializes all25 experts afresh. Training, validation and inference use cash/units and drifted execution-price holdings. Target fractions refer to post-fee equity; fees equal0.001 times actual risky buy/sell notional. Cash plus marked units equals equity. State uses decision-known close/account, proposals and scores precede reading next close; terminal orders are cancelled. Delta0.05 is measured from decision-known allocation, not an oracle of the next fill's drifted weights. All comparators use risky target cap0.70 and the same smoothing/ledger; cancelled terminal holdings may drift above target caps. CURRENT_APPLIED_CONFIG.json records the actual SelfFinancingEnv, state shapes, modules and optimizer settings. The copied, unchanged APPLIED_CONFIG.json is only the ORIGINAL architecture reference, not the current environment/Git receipt.

Train1198 rows2015-03-31–2019-12-31, L30 and1168 transitions/episode; validation395 sessions2020-01-02–2021-07-27. A NEW train-only scaler was fit in the new namespace; its parameters equal the original train-only scaler but lineage differs. Features48/51 plus four account fractions; states30x52/30x55, three assets SPY/SH/TLT and eight fixed templates. GRU64, original AdamW/network/algorithm settings,20 epochs,teacher0. AC online TD and options categorical PPO are separate. Selected checkpoint maximizes net validation Sharpe, earliest exact tie. Optimizer selected-epoch state is saved; RESUME carries final epoch20 replay/RNG, not selected-epoch replay.

Fixed50/50 is predefined. Meta cap0.15 and PositiveEvidence15 formula/admission rule are unchanged. Gate fee forecast holds decision-known prices constant; realized fees use next observed close. Registry was locked after all25 fits and before evaluation opening. Complete history, selection/hash checks, deterministic replay and full-validation checkpoint replay are saved.

## Two2020 folds — already-seen development

125 and128 sessions, each resets10000 USD. Average the two fold metrics within seed, then mean +/- sample SD(ddof1) over five seeds; this is not a continuous annual portfolio.

{table('development')}

## 2021–2022 — already-seen exploratory window

Common360 sessions2021-07-28–2022-12-29. This separately preregistered descriptive evaluation cannot override a failed development gate and is not independent confirmation.

{table('exploratory_2021_2022')}

## Unchanged cost gate and paired comparisons

The exact original candidate.select function tests PositiveEvidence15 on the two2020 folds: each fold seed-mean candidate wealth>Fixed, Sharpe>=Fixed and signed MDD>=Fixed; equal-fold/seed mean dollars<=Fixed AND<=MetaCap0.15, tolerance1e-12. MetaCap0.15 remains the incumbent, not a substitute candidate promoted after viewing results. No old USD ceiling is used. Fresh costs: Positive {costs['PositiveEvidence15']:.17g}, Fixed {costs['Fixed50_50']:.17g}, Meta {costs['MetaCap0.15']:.17g}, Constant15 {costs['Constant15']:.17g}. Gate receipt:

```json
{json.dumps(gate,indent=2)}
```

Paired mean differences (per-seed values in PAIRED_COMPARISONS.csv):

{paired_mean.to_markdown(index=False)}

PAIRED_CI.csv supplies95% shared-day paired moving-block intervals, block lengths10/20/40,2000 repetitions, RNG seed11. Every comparator and training seed uses the same sampled dates within each fold. The bootstrap resamples realized return/cost series; it does not retrain or re-query policy feedback on synthetic paths. It conditions on selected policies and reused histories and does not correct model/period selection. Five seeds are not five independent histories. Point improvements or conditional intervals do not waive the gate or establish independent superiority. No further grid is opened.

## Verification and runtime

66 tests PASS, plus3 final narrow tests after matching account arithmetic. Tests cover numeric drifted-fee examples, self-financing invariants, train/validation/inference parity, resume equivalence for all five algorithms, causal prefix/quote availability, scaler/splits, calendar, actions, smoothing and beta. Full new-run saved verification PASS: {verified['logs']} logs; two identical checkpoint-inference passes and direct environment parity for expert books. All25 selected checkpoints replay their395-session validation metrics. Selected/final optimizer update counts, replay lengths, sampled training windows, RNG and resume identities were checked. See CHECKPOINT_AUDIT.csv, RESUME_STATE_CHECKS.csv, VALIDATION_REPLAY_CHECKS.csv, REPLAY_RECEIPT.csv and SAVED_LOG_CHECKS.csv.

Original373-file preservation receipt: {json.dumps(complete['historical'])}. All25 old checkpoints and {complete['protected']} protected paths match their original hashes, including CORE48 and prior experiments. New artifacts live only under artifacts/options_sf_train_20261010 and this report namespace.

Pilot: five algorithms x one epoch plus validation, seed11, never production checkpoints. Pilot first-epoch serial estimate2.6725 hours for25 fits was approximate (buffer growth/concurrency overhead excluded). The original dispatcher was interrupted without a completion receipt; its exact wall duration and total all-attempt dispatch duration are UNKNOWN. On2026-10-11,23 complete fits were retained; SAC44 resumed after epoch17 and SAC55 after epoch11. Completed RESUMED dispatcher wall time {runtime['dispatch_wall_seconds']:.3f}s; summed per-fit recorded wall times {complete['training_seconds']:.3f}s overlap and exclude abandoned partial epochs/startup hash checks, so are not total wall time. Evaluation {complete['evaluation_seconds']:.3f}s; saved verification {verified['seconds']:.3f}s. Exact pilot details and environment are in RUNTIME.json, PILOT_RECEIPT.json and ENVIRONMENT.json. CPU, one Torch thread/fit, initially three concurrent fits and two on resume.

## Limits and manuscript use

Vendor delivery/revision remains UNKNOWN. Prior-session completion/eligibility and quote age<=7 days are declared assumptions, not historical PIT certification. Adjusted-price simulation units, no separate dividends/cash interest/spread/impact, and retrieval-vintage prices remain limitations. Turnover is mean daily risky buy/sell notional/pretrade equity; cost is total dollars; Sharpe uses dailySD(ddof0), inherited Sortino negative-observation SD, MDD includes initial capital. Neither2020 nor2021–2022 is independent.

Keep historical Table2. A separate exploratory table may report these eight fresh-training rows with the above caveats; do not attribute them to old checkpoints or historical Meta+Options. MANUSCRIPT_NOTES.md gives wording boundaries. No Word edit was performed. RERUN.ps1 creates a fresh namespace; use sf_train_dispatch on the existing namespace only for explicit same-lock resume.
'''
    write_once(DOC/'REPORT.md',text)
    write_once(DOC/'RESULT_WORDING.md',f'''New self-financing training completed25 validation-selected expert fits across five seeds. The preregistered development verdict was {gate['status']}. Results on the two2020 folds and360-session2021–2022 window are exploratory, with assumed options availability and unknown vendor delivery/revision timestamps. They do not establish independent superiority and do not replace historical Table2. See REPORT.md for numerical estimates and conditional intervals.\n''')

if __name__=='__main__':main()
