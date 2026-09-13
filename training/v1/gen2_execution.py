"""Execution-only Gen2 runner helpers. Frozen learner and preregistration are untouched."""
import json
import inspect
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from agents.dqn_agent import DQNAgent
from .gen2_dqn import ROOT, REGULARIZER, fit_dqn, create_run
from .metagate_pipeline import (ROOT as V1_ROOT, SEEDS, ENV, PANEL_HASH, FOLD_PATH,
    inputs, completed, load_log, scaled_frame, environment, expert_features, fail, digest)
from .experts import ExpertConfig, evaluate_agent
from .registry import RunRegistry, canonical_json
from .local_data import sha256, write_once
from .lockbox import guard_dates
from .accounting import ledger_metrics
from .metagate import evaluate_gate

MANIFEST = ROOT / 'EXPERIMENT_MANIFEST.json'
PREREG = Path('docs/research/GEN2_DQN_PREREGISTRATION.md')
DESIGN = Path('docs/research/GEN2_DQN_DESIGN.md')
AUDIT = Path('artifacts/upgrade_v1/gen2_dqn/execution_preflight_20260913/EXPERT_REUSE_AUDIT.json')
FROZEN_SHA = '2b33b3e783dda7e211fc991c3216aae7077960f5'
CANDIDATES = {'A': .0005, 'B': .001}
CLASSICAL = ('BuyHold', 'EqualWeight', 'RiskParity', 'MinVariance', 'VolTarget')
RULE = dict(control_lambda=0, control_eligible=False, candidates=CANDIDATES,
    ranking='MEDIAN_PAIRED_VALIDATION_SHARPE', tie_tolerance=.02,
    tie_break='SMALLER_LAMBDA_THEN_ID',
    no_feasible_status='NO_FEASIBLE_GEN2_CANDIDATE',
    no_feasible_purpose='DIAGNOSTIC_ONLY',
    overall_success_requires_all_folds_feasible=True, fallback_to_control=False)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def git_blob(revision, path):
    return git('rev-parse', revision+':'+Path(path).as_posix())


def source_receipt(path):
    path = Path(path)
    meta = RunRegistry.verify(path)
    if meta['status'] != 'COMPLETE':
        raise ValueError('Source not complete: ' + str(path))
    return dict(path=str(path), completion_hash=sha256(path/'completion.json'),
                config_hash=meta['config_hash'], git_sha=meta['git_sha'])


def verify_source(record):
    path = Path(record['path'])
    if sha256(path/'completion.json') != record['completion_hash']:
        raise ValueError('Source receipt changed')
    meta = RunRegistry.verify(path)
    if meta['status'] != 'COMPLETE' or meta['config_hash'] != record['config_hash']:
        raise ValueError('Source identity changed')
    return path


def frozen_manifest():
    value = read(MANIFEST)
    if sha256(MANIFEST) != (ROOT/'EXPERIMENT_MANIFEST.sha256').read_text().strip():
        raise ValueError('Manifest hash mismatch')
    if value['selection_rule'] != RULE or value['candidates'] != CANDIDATES:
        raise ValueError('Frozen selection interpretation changed')
    if git('rev-parse', 'HEAD') != value['git_sha'] or git('status', '--porcelain'):
        raise ValueError('Manifest requires exact clean execution commit')
    for path, expected in value['frozen_files'].items():
        if sha256(path) != expected:
            raise ValueError('Frozen file changed: ' + path)
    if value['FINAL_LOCKBOX_2025'] != 'CLOSED' or value['strategy_metric_access_count'] != 0:
        raise ValueError('Lockbox not closed')
    return value


def freeze():
    if MANIFEST.exists():
        return frozen_manifest()
    if git('branch', '--show-current') != 'research/adaptive-meta-upgrade-v1' or git('status', '--porcelain'):
        raise ValueError('Wrong branch or dirty worktree')
    panel, folds, active = inputs()
    audit = read(AUDIT)
    if audit['status'] != 'SOURCE_CODE_DATA_CONFIG_SCALER_CHECKPOINT_IDENTITY_PASS':
        raise ValueError('Reuse audit not passed')
    if audit['DQN_sources'] != 50 or audit['AC_sources'] != 50:
        raise ValueError('Exact expert reuse audit incomplete')
    if audit['panel_hash'] != PANEL_HASH or audit['manifest_hash'] != active['manifest_sha256']:
        raise ValueError('Reuse data identity mismatch')
    protected = [str(PREREG), str(DESIGN), 'training/v1/gen2_dqn.py',
        'agents/dqn_agent.py', 'agents/ac_agent.py', 'models/dqn_net.py',
        'models/research_layers.py', 'training/v1/experts.py', 'training/v1/environment.py',
        'training/v1/accounting.py', 'training/v1/data.py', 'training/v1/seeds.py',
        'training/v1/statistics.py', 'training/v1/classical.py', 'training/v1/metagate.py',
        'envs/trading_env.py']
    for p in protected:
        if git_blob(FROZEN_SHA,p) != git_blob('HEAD',p):
            raise ValueError('Frozen method changed: '+p)
    experts = {}
    for r in audit['records']:
        p = Path(r['path']); m = RunRegistry.verify(p)
        if r['identity_checks'] != 'PASS' or sha256(p/'checkpoint.pt') != r['checkpoint_hash'] or sha256(p/'scaler.json') != r['scaler_hash']:
            raise ValueError('Checkpoint reuse audit mismatch')
        experts[f"{r['outer_fold']}_{r['model']}_{r['seed']}"] = dict(source_receipt(p),
            checkpoint_hash=r['checkpoint_hash'], scaler_hash=r['scaler_hash'])
    if set(experts) != {f'{k}_{model}_{seed}' for k in range(5) for model in ('AC','DQN') for seed in SEEDS}:
        raise ValueError('Missing or duplicate expert identities')
    sources = {}
    for f in folds:
        k = f['fold_id']; prefix = int(f['train_end'][:4])
        guard_dates([f[c] for c in ('train_start','train_end','validation_start','validation_end','test_start','test_end')], fitting=True)
        for partition in ('validation', 'test'):
            year = int(f[partition+'_start'][:4])
            for seed in SEEDS:
                for model in ('AC', 'DQN'):
                    p = completed(V1_ROOT/'expert_streams'/f'{model}_prefix{prefix}_predict{year}_seed{seed}')
                    if p is None: raise ValueError('Missing verified control stream')
                    m = RunRegistry.verify(p); cfg = m['config']; e = experts[f'{k}_{model}_{seed}']
                    if (cfg['checkpoint_hash'] != e['checkpoint_hash'] or
                        Path(cfg['expert_run']).resolve() != Path(e['path']).resolve() or
                        cfg['environment'] != ENV or cfg['dataset_hash'] != PANEL_HASH or
                        m['dataset_manifest_hash'] != active['manifest_sha256']):
                        raise ValueError('Control stream identity mismatch')
                    # Validate dates and provenance, without inspecting performance for selection.
                    log = load_log(p); guard_dates(log.date)
                    expected = panel.loc[f[partition+'_start']:f[partition+'_end']].index
                    if not pd.DatetimeIndex(log.date).equals(expected): raise ValueError('Stream calendar mismatch')
                    sources[f'{k}_{partition}_{model}_{seed}'] = source_receipt(p)
        for model in ('DQN', 'G0', *CLASSICAL):
            for seed in (SEEDS if model in ('DQN', 'G0') else [42]):
                suffix = f'seed{seed}' if model in ('DQN','G0') else 'deterministic'
                p = completed(V1_ROOT/'test'/f'fold{k}_{model}_{suffix}')
                if p is None: raise ValueError('Missing baseline source')
                m = RunRegistry.verify(p)
                if (m['config']['environment'] != ENV or m['config']['dataset_hash'] != PANEL_HASH or
                    m['dataset_manifest_hash'] != active['manifest_sha256'] or m['fold'] != f):
                    raise ValueError('Baseline identity mismatch')
                if model in CLASSICAL and m['config']['classical'] != dict(lookback=60,min_observations=20,shrinkage=.1,ridge=1e-6,target_daily_vol=.01):
                    raise ValueError('Classical definition mismatch')
                if model in ('DQN','G0'):
                    expected_refs=[Path(sources[f'{k}_test_{name}_{seed}']['path']).resolve() for name in ('AC','DQN')]
                    if [Path(x).resolve() for x in m['config']['expert_refs']] != expected_refs:
                        raise ValueError('Baseline expert references mismatch')
                sources[f'{k}_baseline_{model}_{seed}'] = source_receipt(p)
    tracked = protected + ['training/v1/gen2_execution.py', 'training/v1/gen2_reporting.py',
        'scripts/run_gen2_dqn.py', str(FOLD_PATH), str(AUDIT), str(active['manifest_path'])]
    value = dict(git_sha=git('rev-parse','HEAD'), frozen_implementation_sha=FROZEN_SHA,
        ORIGINAL_RESEARCH_HEAD_SHA='40da5866d145765e2d21c0c2dbfde036a1bc9fff',
        preregistration_hash=sha256(PREREG), design_hash=sha256(DESIGN),
        preregistration_amended=False, selection_interpretation_source='USER_CLARIFICATION_2026_09_13',
        label='POST_PHASE5_DEVELOPMENT_EVIDENCE_NOT_INDEPENDENT_CONFIRMATION',
        frozen_files={p:sha256(p) for p in tracked}, dataset_hash=PANEL_HASH,
        dataset_manifest_hash=active['manifest_sha256'], folds=folds, seeds=SEEDS,
        environment=ENV, expert_config=asdict(ExpertConfig(episodes=100)), features=expert_features(panel),
        dqn_architecture='EXISTING_GRU_64_DUELING_DOUBLE_DQN',
        dqn_constructor_signature=str(inspect.signature(DQNAgent)),
        dqn_optimizer=dict(name='AdamW',lr=.0003,weight_decay=.0001,replay_capacity=20000,target_tau=.01,gradient_clip=1.),
        runtime_versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__),
        candidates=CANDIDATES, selection_rule=RULE, expert_sources=experts, sources=sources,
        accounting_version='v1_causal', regularizer=REGULARIZER,
        reward='r_base - 100 * lambda * P; after base clip; training only',
        statistics=dict(block_length=20,samples=1000,seed=42,equal_fold_weight=True),
        action_diagnostic_high_distance_threshold=.70,
        expected_new_fits=100, DQN_V1_fits_reused=50, AC_fits_reused=50,
        FINAL_LOCKBOX_2025='CLOSED', strategy_metric_access_count=0,
        interpreter=r'C:\Users\ADMIN\anaconda3\python.exe')
    write_once(MANIFEST, canonical_json(value))
    write_once(ROOT/'EXPERIMENT_MANIFEST.sha256', sha256(MANIFEST)+'\n')
    return value


def select_validation(records, control):
    """Pure preregistered A/B choice. Control never enters the ranking."""
    if set(records) != set(CANDIDATES): raise ValueError('Exactly A/B required')
    names = ['sharpe','turnover','transaction_cost','max_drawdown']
    def checked(rows):
        t = pd.DataFrame(rows).set_index('seed').sort_index()
        if len(t) != 10 or t.index.duplicated().any() or set(t.index) != set(SEEDS):
            raise ValueError('Incomplete matched seeds')
        if not np.isfinite(t[names].to_numpy()).all(): raise ValueError('Nonfinite validation')
        return t
    base = checked(control); results = {}
    for c, rows in records.items():
        t = checked(rows); delta = float((t.sharpe-base.sharpe).median())
        checks = dict(turnover=bool(t.turnover.median()<base.turnover.median()),
            cost=bool(t.transaction_cost.median()<base.transaction_cost.median()),
            sharpe=bool(delta>0), drawdown=bool(t.max_drawdown.abs().median()<=base.max_drawdown.abs().median()+.01))
        results[c] = dict(lambda_change=CANDIDATES[c], median_paired_validation_sharpe=delta,
                          feasibility=checks, feasible=all(checks.values()))
    feasible = [c for c in results if results[c]['feasible']]
    eligible = feasible or list(CANDIDATES)
    best = max(results[c]['median_paired_validation_sharpe'] for c in eligible)
    tied = [c for c in eligible if best-results[c]['median_paired_validation_sharpe']<=.02 or
            np.isclose(best-results[c]['median_paired_validation_sharpe'],.02,rtol=0,atol=1e-14)]
    chosen = min(tied, key=lambda c:(CANDIDATES[c],c))
    return dict(selected_candidate=chosen, selected_lambda=CANDIDATES[chosen], candidates=results,
        feasible_candidates=feasible, rejected_candidates=[c for c in results if c not in feasible],
        FOLD_SELECTION_STATUS='FEASIBLE_GEN2_CANDIDATE' if feasible else 'NO_FEASIBLE_GEN2_CANDIDATE',
        SELECTION_PURPOSE='CANDIDATE_EVALUATION' if feasible else 'DIAGNOSTIC_ONLY',
        overall_success_eligible=bool(feasible), control_eligible=False)


def key_fit(k, c, seed): return f'fit_fold{k}_{c}_seed{seed}'
def selection_path(k): return ROOT/f'GEN2_FOLD_{k}_SELECTION.json'


def existing(key):
    path = ROOT/key
    if list(path.glob('*/run.json')):
        found = completed(path)
        if found is None: raise RuntimeError('Prior attempt requires explicit technical failure audit: '+str(path))
        return found
    return None


def train(k,c,seed):
    torch.set_num_threads(1)
    m = frozen_manifest(); f = m['folds'][k]
    key = key_fit(k,c,seed); found = existing(key)
    if found: return str(found)
    panel,_,_ = inputs(); prefix=panel.loc[f['train_start']:f['train_end']]
    source = verify_source(m['expert_sources'][f'{k}_DQN_{seed}'])
    snapshot = read(source/'scaler.json')
    cfg = dict(expert=m['expert_config'], environment=ENV, dataset_hash=PANEL_HASH,
        scaler_hash=sha256(source/'scaler.json'), preregistration_hash=m['preregistration_hash'],
        design_hash=m['design_hash'], experiment_manifest_hash=sha256(MANIFEST),
        scaler_source=str(source), features=m['features'], stage='FIXED_FINAL_EPOCH_PREFIX_FIT',
        torch_threads=1, device='CPU')
    run = create_run(key, fold=f, seed=seed, lambda_change=CANDIDATES[c],
                     dataset_manifest_hash=m['dataset_manifest_hash'],config=cfg)
    try:
        run.write_json('scaler.json',snapshot)
        frame=scaled_frame(prefix,snapshot)
        env=environment(frame,frame.index[30],frame.index[-1],seed,k,run.run_id)
        def progress(epoch,steps):
            if epoch==1 or epoch%10==0: print(f'Fold {k} {c} seed {seed}: epoch {epoch}/100',flush=True)
        fold=SimpleNamespace(fold_id=k,train_start=prefix.index[0],train_end=prefix.index[-1])
        print(f'START fit fold{k} {c} seed{seed}; lambda={CANDIDATES[c]}; checkpoint={run.path}',flush=True)
        agent,history,shaping=fit_dqn(env,fold,ExpertConfig(**m['expert_config']),CANDIDATES[c],progress=progress)
        provenance=dict(agent.v1_provenance,git_sha=m['git_sha'],dataset_hash=PANEL_HASH,
            config_hash=run.metadata['config_hash'],scaler_hash=sha256(run.path/'scaler.json'),
            expert_train_start=f['train_start'],expert_train_end=f['train_end'])
        run.save_checkpoint('checkpoint.pt',dict(state_dict=agent.policy_net.state_dict(),
            target_state_dict=agent.target_net.state_dict(),optimizer=agent.optimizer.state_dict(),provenance=provenance))
        run.write_json('training.json',dict(history=history,provenance=provenance))
        run.write_csv('training_shaping.csv',pd.DataFrame(shaping));run.complete()
        print(f'COMPLETE fit fold{k} {c} seed{seed}',flush=True)
        return str(run.path)
    except Exception as exc: fail(run,exc);raise


def evaluate(k,c,seed,partition):
    torch.set_num_threads(1);m=frozen_manifest();f=m['folds'][k]
    if partition not in ('validation','test'): raise ValueError('Development only')
    if partition=='test':
        choice=read(selection_path(k))
        if choice['selected_candidate']!=c or choice['manifest_hash']!=sha256(MANIFEST):
            raise ValueError('Unselected test candidate')
    key=f'{partition}_fold{k}_{c}_seed{seed}';found=existing(key)
    if found:return str(found)
    expert=existing(key_fit(k,c,seed))
    if expert is None:raise ValueError('Expert not complete')
    cfg=dict(stage=partition,checkpoint_hash=sha256(expert/'checkpoint.pt'),expert_path=str(expert),
        environment=ENV,dataset_hash=PANEL_HASH,manifest_hash=sha256(MANIFEST),lambda_change=CANDIDATES[c])
    if partition=='test':cfg['selection_hash']=sha256(selection_path(k))
    run=RunRegistry(ROOT/key,model='DQN_V2_'+c,config=cfg,fold=f,seed=seed,dataset_manifest_hash=m['dataset_manifest_hash'])
    try:
        panel,_,_=inputs();snapshot=read(expert/'scaler.json')
        frame=scaled_frame(panel.loc[:f[partition+'_end']],snapshot)
        env=environment(frame,f[partition+'_start'],f[partition+'_end'],seed,k,run.run_id)
        agent=DQNAgent(state_dim=env.observation_space.shape,action_dim=env.action_space.n,encoder_type='gru')
        ck=torch.load(expert/'checkpoint.pt',map_location='cpu',weights_only=False)
        agent.policy_net.load_state_dict(ck['state_dict']);log=evaluate_agent(env,agent,'DQN')
        prefix=int(f['train_end'][:4]);year=int(f[partition+'_start'][:4])
        for name,value in dict(expert_name='DQN',expert_train_start=f['train_start'],expert_train_end=f['train_end'],
            checkpoint_hash=cfg['checkpoint_hash'],scaler_hash=sha256(expert/'scaler.json'),dataset_hash=PANEL_HASH,
            transaction_cost=.001,expert_stage=f'PREFIX_{prefix}',inner_block=year,expert_run=str(expert),git_sha=m['git_sha']).items():log[name]=value
        log['prediction_date']=log.decision_cutoff
        run.write_csv('trades.csv',log);run.write_json('metrics.json',ledger_metrics(log));run.complete()
        return str(run.path)
    except Exception as exc:fail(run,exc);raise


def select_fold(k):
    m=frozen_manifest();records={};refs={};control=[]
    for seed in SEEDS:
        p=verify_source(m['sources'][f'{k}_validation_DQN_{seed}'])
        control.append(dict(read(p/'metrics.json'),seed=seed));refs[f'control_{seed}']=source_receipt(p)
    for c in CANDIDATES:
        records[c]=[]
        for seed in SEEDS:
            p=existing(f'validation_fold{k}_{c}_seed{seed}')
            if p is None:raise ValueError('Validation incomplete')
            records[c].append(dict(read(p/'metrics.json'),seed=seed));refs[f'{c}_{seed}']=source_receipt(p)
    result=dict(select_validation(records,control),fold=m['folds'][k],validation_metrics=records,
        control_metrics=control,source_receipts=refs,manifest_hash=sha256(MANIFEST),
        preregistration_hash=m['preregistration_hash'],selection_rule=RULE)
    write_once(selection_path(k),canonical_json(result))
    return result


def ensemble(k,c,seed):
    m=frozen_manifest();f=m['folds'][k];choice=read(selection_path(k))
    if choice['selected_candidate']!=c:raise ValueError('Unselected ensemble expert')
    key=f'test_fold{k}_G0V2_seed{seed}';found=existing(key)
    if found:return str(found)
    dp=existing(f'test_fold{k}_{c}_seed{seed}')
    ap=verify_source(m['sources'][f'{k}_test_AC_{seed}'])
    if dp is None:raise ValueError('DQN test stream incomplete')
    cfg=dict(expert_refs=[source_receipt(ap),source_receipt(dp)],environment=ENV,dataset_hash=PANEL_HASH,
        manifest_hash=sha256(MANIFEST),selection_hash=sha256(selection_path(k)),alpha=.5)
    run=RunRegistry(ROOT/key,model='G0_V2',config=cfg,fold=f,seed=seed,dataset_manifest_hash=m['dataset_manifest_hash'])
    try:
        ac,dqn=load_log(ap),load_log(dp);panel,_,_=inputs()
        panel.attrs['feature_cols']=expert_features(panel)
        env=environment(panel,f['test_start'],f['test_end'],seed,k,run.run_id)
        # Fixed G0 does not consume learned or market context, only aligned rows.
        context=pd.DataFrame(index=pd.DatetimeIndex(ac.decision_cutoff))
        log=evaluate_gate(env,ac,dqn,context,variant='G0')
        run.write_csv('trades.csv',log);run.write_json('metrics.json',ledger_metrics(log));run.complete()
        return str(run.path)
    except Exception as exc:fail(run,exc);raise


def fold_index(k):
    m=frozen_manifest();choice=read(selection_path(k));c=choice['selected_candidate'];rows=[]
    for model in ('DQN_V1','DQN_V2','G0_V1','G0_V2',*CLASSICAL):
        for seed in (SEEDS if model not in CLASSICAL else [42]):
            if model=='DQN_V2':p=existing(f'test_fold{k}_{c}_seed{seed}')
            elif model=='G0_V2':p=existing(f'test_fold{k}_G0V2_seed{seed}')
            else:
                source={'DQN_V1':'DQN','G0_V1':'G0'}.get(model,model)
                p=verify_source(m['sources'][f'{k}_baseline_{source}_{seed}'])
            if p is None:raise ValueError('Test incomplete')
            rows.append(dict(model=model,fold=k,seed=seed,**source_receipt(p)))
    write_once(ROOT/f'fold{k}_test_index.json',canonical_json(rows))
    return rows
