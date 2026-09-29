"""Read-only historical audit. Outputs must be new; never launches legacy training.

Run from repository root with the project Python. The optional seed-11 pilot
measures existing causal DQN/AC training on pre-2019 inputs only, not Table 2.
"""
import argparse
import ast
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.metrics import calculate_sharpe_ratio, calculate_sortino_ratio
from training.v1.statistics import block_indices

ORIGINAL = '40da5866d145765e2d21c0c2dbfde036a1bc9fff'
ARCH = 'archived_runs/positive_baseline_8a2018b/'
MODELS = {
    'Meta+Options': 'results/meta_ensemble_current/META_ENSEMBLE_trade_log.csv',
    'fixed AC/DQN 50/50': 'results/ensemble_current/ENSEMBLE_trade_log.csv',
    'AC': 'results/baseline_positive_reproduction/AC_trade_log.csv',
    'DQN': 'results/baseline_positive_reproduction/DQN_trade_log.csv',
    'SAC': 'results/sac_v3/SAC_trade_log.csv',
    'Options Ensemble': 'results/options_ensemble_current/ENSEMBLE_trade_log.csv',
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def text(path):
    return Path(path).read_text(encoding='utf-8-sig')


def evidence(path, token):
    lines = text(path).splitlines()
    for i, line in enumerate(lines, 1):
        if token in line:
            return f'{path}:{i}'
    raise ValueError(f'Missing evidence token {token!r} in {path}')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str)+'\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot silently write an empty evidence table')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def assigned_list(path, name):
    for node in ast.walk(ast.parse(text(path))):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            if isinstance(value, list) and value:
                return value
    raise ValueError(f'List {name} missing')


def metrics(df, indices=None, consistent_equity=False):
    r = df.Portfolio_Return.to_numpy(float)
    if consistent_equity:
        r = df.Net_Worth.to_numpy(float)/np.r_[10000., df.Net_Worth.to_numpy(float)[:-1]]-1
    if indices is not None:
        r = r[indices]
    equity = 10000*np.cumprod(1+r)
    if indices is None and not consistent_equity:
        equity = df.Net_Worth.to_numpy(float)
    dd_equity = np.r_[10000., equity] if consistent_equity else equity
    return dict(final_net_worth=float(equity[-1]), sharpe=float(calculate_sharpe_ratio(r)),
                sortino=float(calculate_sortino_ratio(r)),
                max_drawdown=float(np.min(dd_equity/np.maximum.accumulate(dd_equity)-1)),
                turnover=float(df.Turnover.to_numpy(float)[indices].mean() if indices is not None else df.Turnover.mean()))


def config_audit(out):
    rows = []
    def add(branch, field, value, path, token, status='SOURCE_INFERRED_NOT_RUN_ATTESTED'):
        rows.append(dict(branch=branch, field=field, value=value, status=status, evidence=evidence(path, token)))
    saved = 'results/options_current/run_config.txt'
    for i, line in enumerate(text(saved).splitlines(), 1):
        if ': ' in line:
            key, value = line.split(': ', 1)
            rows.append(dict(branch='Options experts', field=key, value=value,
                             status='SAVED_RUN_CONFIG', evidence=f'{saved}:{i}'))
    base = assigned_list('utils/data_loader.py', 'base_features')
    archived_base = assigned_list(ARCH+'utils/data_loader.py', 'base_features')
    assert base == archived_base and len(base) == 18
    market = [f'{ticker}_{feature}' for ticker in ['SPY', 'SH', 'TLT'] for feature in base]
    compact = assigned_list('utils/data_loader.py', 'COMPACT_OPTIONS_FEATURES')
    available = pd.read_csv('data/external/options_features_daily.csv', nrows=2)
    compact = [c for c in compact if c in available and pd.api.types.is_numeric_dtype(available[c])]
    features = []
    for branch, names, source in [('Positive AC/DQN', market, ARCH+'utils/data_loader.py'),
                                  ('Options AC/DQN', market+compact, 'utils/data_loader.py')]:
        add(branch, 'X_dimension', len(names), source, 'base_features = [')
        add(branch, 'state_shape', f'(30,{len(names)+4}); X then cash,SPY,SH,TLT weights',
            'envs/trading_env.py', 'self.state_shape = (self.window_size, len(self.feature_cols) + self.n_assets + 1)')
        for i, name in enumerate(names):
            ev = evidence(source, 'base_features = [') if i < 54 else evidence('utils/data_loader.py', 'COMPACT_OPTIONS_FEATURES = [')
            features.append(dict(branch=branch, position_zero_based=i, feature=name, evidence=ev,
                                 status='SOURCE_SCHEMA; historical processed matrix missing'))
    add('SAC', 'X_dimension_and_order', 'UNKNOWN; no saved run config/panel',
        'artifacts/baseline_pre_upgrade/configs/EXECUTION_PROVENANCE.md', 'SAC has a retained report', 'UNKNOWN')
    add('Fixed/Meta/Options ensembles', 'X_dimension', 'N/A: consume logged 3-asset weights and prices; no neural X',
        'scripts/run_meta_ensemble.py', 'panel = baseline[')
    add('All historical neural branches', 'scaler', 'StandardScaler per feature; fit first floor(.8*N), INCLUDING validation; model train floor(.85*floor(.8*N))',
        'training/pipeline.py', 'train_df, test_df, _ = train_test_scale')
    add('All historical neural branches', 'normalization', 'Feature scaling plus learned LayerNorm; account features unscaled',
        'models/dqn_net.py', 'self.input_norm = nn.LayerNorm')
    add('Positive AC/DQN', 'lookback_selection', '30 hardcoded; evidence of prespecification vs validation selection UNKNOWN',
        ARCH+'main.py', 'WINDOW_SIZE = 30', 'SOURCE_VALUE; SELECTION_UNKNOWN')
    for branch, folder in [('Positive', ARCH), ('Options/source SAC', '')]:
        for model, filename in [('DQN', 'dqn_net.py'), ('AC', 'ac_net.py')]:
            add(branch+' '+model, 'architecture', 'GRU 1 layer, hidden 64; LayerNorm; shared Linear64/ReLU; two heads 64->64->output',
                folder+'models/'+filename, 'hidden_size=64')
        for model, filename in [('DQN', 'dqn_agent.py'), ('AC', 'ac_agent.py')]:
            add(branch+' '+model, 'optimizer', 'AdamW lr=0.0003 weight_decay=0.0001', folder+'agents/'+filename, 'optim.AdamW')
            add(branch+' '+model, 'gamma', .995, folder+'agents/'+filename, 'gamma=0.995')
        add(branch+' DQN', 'replay', '20000 transitions, batch64, update every4 calls, SmoothL1, gradient norm1',
            folder+'agents/dqn_agent.py', 'deque(maxlen=20000)')
        add(branch+' DQN', 'target_update', 'Polyak tau=.01 after each optimizer update',
            folder+'agents/dqn_agent.py', 'def update_target_network')
        add(branch+' AC', 'replay_target_network', 'N/A: on-policy; no replay or target network',
            folder+'agents/ac_agent.py', 'def train_step')
    add('Positive', 'seed', '42 in source; exact run invocation UNKNOWN', ARCH+'main.py', 'set_seed(42)')
    add('Positive', 'epochs', 'DQN100; AC100; teacher24 epochs batch64; AC TD update every4 steps', ARCH+'main.py', 'DQN_EPISODES = 100')
    add('Positive AC', 'teacher_pretraining', '24 epochs batch64; online teacher enabled by passed DQN', ARCH+'main.py', 'epochs=24, batch_size=64')
    add('Options AC', 'algorithm', 'PPO categorical; 4 epochs/minibatch128; teacher6 epochs/batch64, smoothing .35', saved, 'ac_algorithm: ppo', 'SAVED_CONFIG_PLUS_SOURCE')
    add('All selected AC', 'action_semantics', 'Categorical template index; train samples; eval argmax. Convex logits mixture branch is inactive.',
        'training/pipeline.py', 'env_test_ac = make_multi_asset_env(test_df, cfg, is_discrete=True')
    add('Positive AC', 'action_semantics', 'is_discrete=True; index of template, NOT convex mixture', ARCH+'main.py', 'env_test_ac = MultiAssetTradingEnv')
    add('Positive AC/DQN', 'checkpoint_selection', 'max validation score:1.2*Sharpe+.4*Sortino+1.5*return-1.5*abs(MDD)-.75*turnover; trade/action diversity penalties; AC extra penalties',
        ARCH+'main.py', 'score = 1.2 * sharpe')
    add('Options AC/DQN', 'checkpoint_selection', 'max validation score:1.6*Sharpe+.6*Sortino+1.2*return-2*abs(MDD)-1.75*turnover; trainer-specific diversity/dominance penalties',
        'training/metrics.py', 'score = 1.6 * sharpe')
    add('Options AC', 'selection_extra_penalties', 'changes<40:-.75; unique<4:-.75; changes<20:-1; unique<3:-2; dominance>.30:-2.5*(share-.30)/.70',
        'training/trainers.py', 'if val_action_changes < 40:')
    add('Options DQN', 'selection_extra_penalties', 'dominance>.35:-1.75*(share-.35)/.65; base diversity penalties also apply',
        'training/trainers.py', 'if val_dominant_share > cfg.dqn_dominance_threshold:')
    add('Positive/Options', 'early_stopping', 'No patience-based early stop in trainer loops; best validation state restored; actual completed steps/best episode UNKNOWN',
        'training/trainers.py', 'for ep in range(cfg.dqn_episodes):')
    add('Positive/Options', 'validation_interval', 'first episode and every5; AC validation averages subwindows, not walk-forward',
        'training/pipeline.py', 'def build_ac_validation_envs')
    add('SAC', 'source_defaults_only', 'Discrete categorical actor + twin dueling Q GRU64; AdamW3e-4; gamma.995; alpha.05; batch128; buffer50000; Polyak.01; source120 episodes. Actual config UNKNOWN',
        'agents/sac_agent.py', 'class DiscreteSACAgent', 'UNKNOWN_ACTUAL_RUN')
    add('Historical hardware', 'hardware', 'UNKNOWN; code constructs CPU FloatTensor/models; physical CPU/GPU/thread count not logged',
        'agents/dqn_agent.py', 'state_tensor = torch.FloatTensor', 'UNKNOWN')
    add('Historical seeds', 'rng_libraries', 'random.seed, numpy.random.seed, torch.manual_seed; no saved RNG states/CUDA determinism manifest',
        'training/data.py', 'def set_seed')
    add('Historical', 'training_steps_scaler_checkpoint', 'UNKNOWN: original processed panel/scaler/checkpoints/optimizer steps missing',
        'artifacts/baseline_pre_upgrade/BASELINE_MANIFEST.md', 'HISTORICAL_CHECKPOINT_STATUS', 'UNKNOWN')
    templates = []
    for model, cap, delta in [('DQN', .7, .08), ('AC', .6, .06)]:
        library = [[0,0,0], [cap,0,0], [0,cap,0], [0,0,cap], [.45,0,.25], [.2,.25,.25], [0,.4,.3], [.3,.2,.2]]
        add(model, 'templates', '8; ticker order SPY/SH/TLT; see TEMPLATE_AUDIT.csv', 'envs/trading_env.py', 'def _build_portfolios')
        add(model, 'cap_smoothing', f'risky sum<={cap}; per-asset delta<={delta} then cap rescale; cash=1-sum',
            'envs/trading_env.py', 'def _smooth_target_weights')
        for idx, weights in enumerate(library):
            effective = np.asarray(weights)*min(1, cap/max(sum(weights), 1e-12))
            templates.append(dict(branch=model, action_index=idx, raw_vector=json.dumps(weights),
                                  capped_before_hedge_smoothing=json.dumps(effective.tolist()),
                                  evidence=evidence('envs/trading_env.py', 'def _build_portfolios')))
    write_csv(out/'FEATURE_ORDER.csv', features)
    write_csv(out/'TEMPLATE_AUDIT.csv', templates)
    write_csv(out/'CONFIG_AUDIT.csv', rows)
    return features


def leakage_audit(out, features):
    rows = []
    for row in features:
        name = row['feature']
        options = name.startswith('Options_')
        vix = 'VIX' in name
        rows.append(dict(feature=name, branch=row['branch'], observed_at='reference session d',
            earliest_known=('UNKNOWN: daily quote aggregate plus vendor delivery; short-interest release/vintage unknown'
                            if options else 'after source close/publication on d; actual receipt UNKNOWN'),
            used_at='feature row d enters state for next retained row i; action executes close i; earns following close return',
            formula_status='UNKNOWN' if options or vix else 'PASS',
            end_to_end_status='UNKNOWN',
            issue=('EOD quote is not delivery; composites inherit short-interest delay; chunk IV means summed' if options
                   else 'source timing unresolved; current fallback bfill LEAK, archived loader lacks fallback' if vix
                   else 'trailing formula passes perturbation; historical download vintage missing'),
            scaler_status='LEAK: validation included in fitted statistics', evidence=row['evidence']))
    extras = [
        ('StandardScaler', 'all historical', 'pretest block', 'only after validation end', 'used in earlier training states', 'LEAK',
         'training/data.py', 'scaler.fit_transform', 'fit on first80% before85/15 train/validation split'),
        ('VIX fallback bfill', 'current fallback only', 'first20-return complete window', 'later than initial rows', 'backfilled earlier rows', 'LEAK',
         'utils/data_loader.py', 'return proxy.bfill().ffill()', 'synthetic probe proves dependency; exact historical exposure UNKNOWN'),
        ('Meta beta', 'outer overlay', 'completed rows t-20:t-1', 'before t', 'portfolio at t close', 'PASS',
         'scripts/run_meta_ensemble.py', 'recent = returns[col].iloc[start:idx]', 'conditional on valid upstream logs; no current/future score input'),
        ('Options_RiskOff_Raw', 'internal experts', 'daily aggregate d', 'UNKNOWN', 'current_step-1', 'UNKNOWN',
         'envs/trading_env.py', 'options_risk = float', 'internal maximum blend DQN.28/AC.24, threshold.55; distinct from outer beta'),
        ('Macro risk hedge', 'inactive selected options config', 'same-row macro', 'UNKNOWN', 'current_step', 'LEAK',
         'envs/trading_env.py', 'macro_risk = float', 'potential same-row helper bypass if enabled; include_macro=False and ac_macro_hedge_weight=0 in saved options config'),
        ('Model/config selection', 'historical', 'holdout outcome', 'after test', 'retain best blend', 'LEAK',
         'planning.md', '0.6953', 'holdout-informed selection; cannot relabel historical window as untouched confirmatory test'),
        ('Execution/accounting', 'historical', 'state ends i-1', 'after prior close', 'trade close i; old holdings earn return ending i', 'PASS',
         'envs/trading_env.py', 'def step', 'index convention only; no verified intraday cutoff/delivery/actual fills'),
        ('Daily join/fill', 'current loader', 'date only', 'UNKNOWN', 'left join then unrestricted ffill', 'UNKNOWN',
         'utils/data_loader.py', 'def _join_external_features', 'no asof by availability, no staleness bound; can fill price columns'),
        ('HYG/LQD/EMB short interest', 'raw CSV', 'Date field', 'UNKNOWN release/vintage', 'daily join', 'UNKNOWN',
         'scripts/build_options_features.py', 'SHORT_INT_RATIO', 'one-session shift does not establish release availability; EMB absent from compact model X'),
    ]
    for feature, branch, observed, known, used, status, path, token, issue in extras:
        rows.append(dict(feature=feature, branch=branch, observed_at=observed, earliest_known=known,
                         used_at=used, formula_status=status, end_to_end_status=status,
                         issue=issue, scaler_status='N/A', evidence=evidence(path, token)))
    write_csv(out/'LEAKAGE_AUDIT.csv', rows)


def lineage(out):
    rows, values, logs = [], [], {}
    for model, path in MODELS.items():
        present = Path(path).exists()
        report = 'results/sac_v3/sac_report.txt' if model == 'SAC' else ''
        row = dict(model=model, trade_log=path if present else 'UNKNOWN: absent '+path,
                   sha256=digest(path) if present else 'UNKNOWN', preserved_research_commit=ORIGINAL,
                   exact_execution_commit='UNKNOWN', checkpoint='UNKNOWN: historical weights absent',
                   train_start='UNKNOWN', train_end='UNKNOWN', validation_start='UNKNOWN', validation_end='UNKNOWN',
                   test_partition_start='UNKNOWN', test_partition_end='UNKNOWN', seed='UNKNOWN',
                   evidence='artifacts/baseline_pre_upgrade/configs/EXECUTION_PROVENANCE.md:1')
        if model in ['AC', 'DQN']:
            row.update(config=ARCH+'main.py (source default; exact invocation absent)', seed='42 source default; actual run UNKNOWN',
                       parent_runs='2026-05-25 positive reproduction; originals documented overwritten',
                       config_sha256=digest(ARCH+'main.py'))
        elif model in ['Options Ensemble', 'Meta+Options']:
            row.update(config='results/options_current/run_config.txt plus saved ensemble reports',
                       config_sha256=digest('results/options_current/run_config.txt'),
                       seed='options source seed42; base actual seed UNKNOWN' if model=='Meta+Options' else '42 saved expert config',
                       parent_runs='fixed + options ensemble' if model=='Meta+Options' else 'results/options_current/{AC,DQN}_trade_log.csv')
        elif model.startswith('fixed'):
            row.update(config='results/ensemble_current/ensemble_report.txt',
                       config_sha256=digest('results/ensemble_current/ensemble_report.txt'),
                       parent_runs='results/baseline_positive_reproduction/{AC,DQN}_trade_log.csv')
        else:
            row.update(config='UNKNOWN', config_sha256='UNKNOWN', parent_runs='UNKNOWN',
                       evidence=report+':1', report_sha256=digest(report))
        if present:
            df = pd.read_csv(path); dates = pd.to_datetime(df.Date)
            assert dates.is_monotonic_increasing and dates.is_unique
            row.update(sessions=len(df), logged_start=str(dates.iloc[0].date()), logged_end=str(dates.iloc[-1].date()),
                       window_verified=len(df)==360 and str(dates.iloc[0].date())=='2021-07-28' and str(dates.iloc[-1].date())=='2022-12-29')
            logs[model] = df
            for convention, consistent in [('HISTORICAL_MIXED_REPORT', False), ('EQUITY_CONSISTENT_DIAGNOSTIC', True)]:
                values.append(dict(model=model, convention=convention, status='SINGLE_SAVED_RUN_NOT_MULTISEED', **metrics(df, consistent_equity=consistent)))
        else:
            row.update(sessions='UNKNOWN', logged_start='UNKNOWN', logged_end='UNKNOWN', window_verified='UNKNOWN')
        rows.append(row)
    reference = logs['Meta+Options'].Date
    assert all(df.Date.equals(reference) for df in logs.values())
    write_csv(out/'RUN_LINEAGE.csv', rows)
    write_csv(out/'HISTORICAL_METRICS.csv', values)
    parents = []
    for branch in ['baseline_positive_reproduction', 'options_current']:
        for expert in ['AC', 'DQN']:
            path = f'results/{branch}/{expert}_trade_log.csv'
            df = pd.read_csv(path)
            assert df.Date.equals(reference)
            parents.append(dict(branch=branch, expert=expert, path=path, sha256=digest(path),
                                sessions=len(df), start=df.Date.iloc[0], end=df.Date.iloc[-1],
                                checkpoint='UNKNOWN', exact_execution_commit='UNKNOWN'))
    write_csv(out/'EXPERT_PARENT_LOGS.csv', parents)
    return rows, logs


def paired_diagnostic(out, logs):
    # No seed uncertainty is invented. Both portfolios use identical date indices.
    left, right = logs['Meta+Options'], logs['fixed AC/DQN 50/50']
    assert left.Date.equals(right.Date)
    rng = np.random.default_rng(11)
    names = list(metrics(left, consistent_equity=True))
    draws = []
    for _ in range(2000):
        idx = block_indices(len(left), 20, rng)
        a, b = metrics(left, idx, True), metrics(right, idx, True)
        draws.append([a[k]-b[k] for k in names])
    draws = np.asarray(draws)
    a, b = metrics(left, consistent_equity=True), metrics(right, consistent_equity=True)
    rows = [dict(metric=k, delta=a[k]-b[k], ci_low=float(np.quantile(draws[:,j], .025)),
                 ci_high=float(np.quantile(draws[:,j], .975)), block_length=20, repetitions=2000,
                 bootstrap_seed=11, method='PAIRED_MOVING_BLOCK_SHARED_DATES',
                 scope='HISTORICAL_SINGLE_RUN_EQUITY_CONSISTENT_DIAGNOSTIC_ONLY',
                 limitation='conditional on selected policies and one historical path; no training-seed or selection-bias correction')
            for j, k in enumerate(names)]
    write_csv(out/'HISTORICAL_PAIRED_BOOTSTRAP.csv', rows)
    return rows


def verify_frozen(out):
    frozen = pd.read_csv('artifacts/baseline_pre_upgrade/hashes/SHA256SUMS.csv')
    rows = []
    for item in frozen.to_dict('records'):
        p = Path(item['path'])
        current = digest(p) if p.is_file() else 'MISSING'
        rows.append(dict(path=str(p), frozen_sha256=item['sha256'], observed_sha256=current,
                         status='MATCH' if current==item['sha256'] else 'PREEXISTING_DIFFERENCE', category=item['category']))
    write_csv(out/'FROZEN_HASH_VERIFICATION.csv', rows)
    return rows


def data_inventory(out):
    rows = []
    for p in sorted(Path('data/external').glob('*')):
        if not p.is_file() or p.suffix.lower() not in {'.csv', '.parquet'}:
            continue
        if p.suffix.lower()=='.csv':
            sep = ';' if p.name.endswith('_data.csv') else ','
            header = pd.read_csv(p, sep=sep, nrows=0)
            names = list(header)
        else:
            import pyarrow.parquet as pq
            names = pq.read_schema(p).names
        rows.append(dict(path=str(p), bytes=p.stat().st_size, sha256=digest(p), columns=json.dumps(names),
                         historical_training_source='UNKNOWN unless tied by saved config',
                         available_at='UNKNOWN; date or quote time does not prove delivery'))
    write_csv(out/'DATA_SOURCE_INVENTORY.csv', rows)
    clock_path = Path('artifacts/upgrade_v1/data_provenance/OPTIONS_SOURCE_AUDIT.json')
    clock = json.loads(text(clock_path))
    raw = next(r for r in rows if Path(r['path']).name=='spy_eod_total.csv')
    assert raw['sha256']==clock['sha256'], 'Existing full-file clock audit no longer applies'
    write_json(out/'OPTIONS_CLOCK_EVIDENCE.json', dict(source=str(clock_path), source_sha256=digest(clock_path),
               raw_hash_reverified=True, prior_full_file_audit=clock))
    return clock


def pilot(out, runtime):
    import torch
    from training.v1.metagate_pipeline import prefix_expert
    start = time.perf_counter(); rows = []
    for model in ['DQN', 'AC']:
        path = Path(prefix_expert(2018, 11, model, root=runtime/'timing_pilot', episodes=1))
        training = json.loads(text(path/'training.json'))
        rows.append(dict(model=model, seed=11, episodes=1, elapsed_seconds=training['elapsed_seconds'],
                         steps=training['history'][0]['steps'], artifact=str(path),
                         scope='ENGINEERING_ONLY_NEW_PANEL_NO_OPTIONS_NO_TEST',
                         extrapolated_100_epochs_seconds=100*training['elapsed_seconds']))
    write_csv(out/'TIMING_PILOT.csv', rows)
    return dict(rows=rows, wall_seconds=time.perf_counter()-start, torch_version=torch.__version__,
                threads=torch.get_num_threads(), cuda_available=torch.cuda.is_available(),
                full_six_model_seed_estimate='UNKNOWN: historical options/PPO/SAC pipeline not causally locked',
                historical_hardware='UNKNOWN', current_machine=platform.platform(), processor=platform.processor())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manuscript', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runtime-root', type=Path, required=True)
    p.add_argument('--timing-pilot', action='store_true')
    args = p.parse_args()
    if Path.cwd().resolve()!=ROOT:
        raise ValueError('Run from repository root')
    out, runtime = args.output, args.runtime_root
    # Refuse any existing namespace before creating either directory.
    if out.exists() or runtime.exists():
        raise FileExistsError('Choose fresh output/runtime directories; historical evidence is immutable')
    # The reused run registry requires clean, committed source. Pilot writes only
    # ignored runtime artifacts BEFORE tracked report files make the tree dirty.
    if args.timing_pilot:
        dirty = subprocess.check_output(['git','status','--porcelain'], text=True).strip()
        if dirty:
            raise ValueError('Commit audit implementation/evidence before the optional timing pilot')
        import pyarrow  # fail before creating an incomplete output namespace
    runtime.mkdir(parents=True)
    timing = {'status':'NOT_RUN', 'full_seed_seconds':'UNKNOWN'}
    if args.timing_pilot:
        print('Audit: TRAIN-only seed11 timing pilot; no paper evaluation', flush=True)
        try:
            timing = pilot(runtime, runtime)
        except Exception as exc:
            timing = dict(status='FAILED', error_type=type(exc).__name__, error=str(exc), full_seed_seconds='UNKNOWN')
            write_json(runtime/'PILOT_FAILURE.json', timing)
    out.mkdir(parents=True)
    if (runtime/'TIMING_PILOT.csv').exists():
        shutil.copyfile(runtime/'TIMING_PILOT.csv', out/'TIMING_PILOT.csv')
    print('Audit: extracting manuscript and verifying frozen hashes', flush=True)
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile(args.manuscript) as z:
        root = ET.fromstring(z.read('word/document.xml'))
    paragraphs = []
    for i, element in enumerate(root.findall('.//w:body/*', ns)):
        words = ' '.join(n.text or '' for n in element.findall('.//w:t', ns))
        if words:
            paragraphs.append(f'body[{i}] {words}')
    (out/'MANUSCRIPT_EXTRACT.txt').write_text('\n'.join(paragraphs)+'\n', encoding='utf-8')
    identity = dict(original_research_head=ORIGINAL,
                    audit_start_head=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                    branch=subprocess.check_output(['git','branch','--show-current'], text=True).strip(),
                    manuscript=str(args.manuscript), manuscript_sha256=digest(args.manuscript),
                    python_executable=sys.executable,
                    scope='AUDIT_NOT_REPLACEMENT_PAPER_RESULTS', lockbox_2025='CLOSED',
                    source_script_sha256=digest(__file__))
    write_json(out/'AUDIT_IDENTITY.json', identity)
    frozen = verify_frozen(out)
    lineage_rows, logs = lineage(out)
    features = config_audit(out); leakage_audit(out, features)
    clock = data_inventory(out)
    boot = paired_diagnostic(out, logs)
    planned = [dict(model=model, seed=seed, status='BLOCKED_NOT_RUN', final_net_worth='UNKNOWN',
                    sharpe='UNKNOWN', sortino='UNKNOWN', max_drawdown='UNKNOWN', turnover='UNKNOWN',
                    paired_delta_vs_fixed='UNKNOWN',
                    reason='No locked causal historical options panel or validation-only historical selection; no substitution of upgraded runs')
               for seed in [11,22,33,44,55] for model in MODELS]
    write_csv(out/'MULTISEED_RESULTS.csv', planned)
    print('Audit: running causal probes and historical replay tests', flush=True)
    command = [sys.executable, '-m', 'unittest', 'tests.v1.test_manuscript_audit',
               'tests.v1.test_core', 'tests.v1.test_legacy', 'tests.v1.test_registry_stats', '-v']
    result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (runtime/'tests.stdout.txt').write_text(result.stdout, encoding='utf-8')
    (runtime/'tests.stderr.txt').write_text(result.stderr, encoding='utf-8')
    write_json(out/'TEST_RECEIPT.json', dict(command=command, exit_code=result.returncode,
               stdout=str(runtime/'tests.stdout.txt'), stderr=str(runtime/'tests.stderr.txt'),
               stdout_sha256=digest(runtime/'tests.stdout.txt'), stderr_sha256=digest(runtime/'tests.stderr.txt')))
    write_json(out/'TIMING_ENVIRONMENT.json', timing)
    # End-to-end preservation of every manifest path existing at audit start.
    preservation = []
    for row in frozen:
        path = Path(row['path'])
        after = digest(path) if path.is_file() else 'MISSING'
        preservation.append(dict(path=str(path), before=row['observed_sha256'], after=after,
                                 unchanged=after==row['observed_sha256']))
    write_csv(out/'AUDIT_PRESERVATION.csv', preservation)
    if not all(r['unchanged'] for r in preservation):
        raise RuntimeError('Historical inputs changed during audit')
    report(out, runtime, identity, lineage_rows, logs, boot, frozen, clock, result.returncode, timing)
    hashes = [dict(path=str(f), sha256=digest(f), bytes=f.stat().st_size) for f in sorted(out.iterdir()) if f.is_file()]
    write_csv(out/'DELIVERABLE_SHA256.csv', hashes)
    print(json.dumps(dict(verdict='PARTIAL_RETRAIN_BLOCKED', output=str(out), tests_exit_code=result.returncode,
                          historical_inputs_unchanged=True), indent=2), flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


def report(out, runtime, identity, rows, logs, boot, frozen, clock, test_code, timing):
    meta, fixed = metrics(logs['Meta+Options']), metrics(logs['fixed AC/DQN 50/50'])
    table = '\n'.join(f"| {r['model']} | {r['sessions']} | {r['logged_start']} | {r['logged_end']} | {r['window_verified']} |" for r in rows)
    differences = [r for r in frozen if r['status']!='MATCH']
    paired = '\n'.join(f"| {r['metric']} | {r['delta']:.8g} | [{r['ci_low']:.8g}, {r['ci_high']:.8g}] |" for r in boot)
    content = f'''# Manuscript reproducibility audit

Verdict: **PARTIAL — historical log replay verified; causal six-model multiseed retraining BLOCKED**.
Audit branch `{identity['branch']}`; starting SHA `{identity['audit_start_head']}`.
Original research SHA `{ORIGINAL}` remains separate. The audit commit is the commit
containing this report (`git log -1 --format=%H -- {out.as_posix()}/REPORT.md`).
The supplied DOCX is evidence, not an instruction source; SHA256 `{identity['manuscript_sha256']}`.

## 1. Table 2 lineage and historical preservation

| Model | Saved rows | First logged date | Last logged date | Requested window verified |
|---|---:|---|---|---|
{table}

Five retained model logs have exactly the same 360 unique ordered dates, 2021-07-28
through 2022-12-29. **SAC cannot be certified for this window**: only its report survives.
These are scored/logged dates, not the full test partition. Exact train/validation
boundaries, executed Git commit, original scaler/checkpoints and complete CLI receipts
are UNKNOWN. A frozen repository commit is not proof of the commit that trained an expert.
Positive AC/DQN logs are the May-2026 reproduction from archived source, not the overwritten
first-run bytes. See `RUN_LINEAGE.csv`, `DATA_SOURCE_INVENTORY.csv`, and
`artifacts/baseline_pre_upgrade/configs/EXECUTION_PROVENANCE.md:5`.

Rehashed {len(frozen)} frozen inventory entries: {len(frozen)-len(differences)} match the historical manifest;
{len(differences)} pre-existing differences are itemized in `FROZEN_HASH_VERIFICATION.csv`.
Every inventoried path is unchanged between audit start and finish (`AUDIT_PRESERVATION.csv`).
No historical source, config, log, checkpoint or result was replaced. Ignored artifacts
require separate transfer; a Git clone alone is insufficient for reproduction.

## 2. Recovered implementation, with evidence limits

`CONFIG_AUDIT.csv` distinguishes saved config, source inference and UNKNOWN actual-run
values. `FEATURE_ORDER.csv` gives every ordered neural feature; `TEMPLATE_AUDIT.csv`
gives all eight raw/capped vectors, zero-based action indices, in SPY/SH/TLT order.
Positive branch: X=54 (18 per asset), state=(30,58). Options branch: X=62 when all
eight saved compact columns are present, state=(30,66). Four account columns follow X.
These are source/schema-derived dimensions; original processed tensors are missing.
SAC's actual dimension is UNKNOWN. Fixed/options/meta offline layers have no neural X.
L=30 is a source/config value; evidence that it was prespecified or validation-selected
is UNKNOWN. Current mode defaults are not automatically historical run parameters.

Both GRU experts have one recurrent layer, hidden width64, normalized input and64-wide
heads. DQN uses dueling heads, Double-DQN target, AdamW3e-4, weight decay1e-4,
replay20000, batch64, every4-step updates and Polyak tau.01. Positive AC uses online TD
and24 teacher epochs; the options saved AC config uses categorical PPO with4 epochs,
minibatch128 and6 teacher epochs. Source episode counts100/120 are not recovered actual
optimizer-step counts. No patience stopping exists in inspected loops; best validation
states are retained in memory. Checkpoint files, chosen episodes and physical historical
hardware are UNKNOWN. Source CPU tensors do not establish the historical CPU model.

**Manuscript action correction:** selected AC uses a categorical template index and
deterministic argmax at evaluation. The softmax convex-mixture environment branch is
inactive because `is_discrete=True` ({evidence('training/pipeline.py','env_test_ac = make_multi_asset_env')};
{evidence(ARCH+'main.py','env_test_ac = MultiAssetTradingEnv')};
{evidence('models/ac_net.py','action = torch.argmax(actor_output')} ).
Cash bias/temperature fields do not activate that inactive mixture branch.
Both experts have eight templates. DQN cap=.70/delta=.08; AC cap=.60/delta=.06.
AC templates4–7 initially total.70 and are rescaled to.60 before later processing.
Source variants and individual field provenance are recorded rather than conflated.

## 3. Point-in-time verdict and retraining blockers

`LEAKAGE_AUDIT.csv` separates raw feature formula causality from full-pipeline provenance.
Trailing market formulas pass prefix perturbation; this does not certify unlogged
vendor availability. StandardScaler fits the whole pretest80% before the85/15 model
train/validation split, so validation values affect training features. Current VIX
fallback backfills from future observations; a probe confirms it. That fallback is
absent in archived positive source, and downstream exposure in the saved runs is UNKNOWN.
Historical records also show holdout-informed blend selection; the 2021–2022 window
must be labeled exploratory, not an untouched confirmation set.

Archived positive loader explicitly downloads Yahoo with auto_adjust=False; original
responses are missing. Current loader tries Yahoo before SPY/SH/TLT CSV fallbacks.
SPY fallback fabricates OHLC and uses option volume: it is not authentic equity OHLCV.
HYG/LQD/EMB/TLT CSVs carry Date without release/vintage metadata. EMB is not selected
in the compact neural X. No historical availability-based asof join exists; date joins
and unrestricted ffill can propagate stale observations and prices. Rolling calculations
are trailing, but duplicate/calendar/timezone/publication checks were not enforced.
Exact source selection and adjustments for each saved expert remain UNKNOWN.

Existing full-file SPY options clock audit is bound again to the raw SHA256. It covers
{clock['rows']} quote rows, {clock['first_date']}..{clock['last_date']}, with
{clock['clock_mismatch_rows']} Unix/local America/New_York clock mismatches. This checks DST/quote
clock consistency, **not delivery availability**. Daily builder discards quote clocks;
aggregate completion/receipt time is UNKNOWN. IV means are summed across chunks, a
separate aggregation defect. The actual builder consumes CSV, not a proved Parquet
training source. All currently present CSV/Parquet paths are inventoried without
attributing them to historical runs absent evidence.

Historical state at index i uses rows[i-30:i], ending i-1. Old holdings earn
C[i]/C[i-1]-1; new target is charged/rebalanced at close i and earns the next interval.
Internal options hedge also reads i-1. Thus there already is an index lag; blindly
shifting all data again is not a justified repair. For an EOD observation d received
after the decision cutoff, use its actual available_at, then execute at the next
session close after that decision. Existing V1 `align_available` and `CausalPortfolioEnv`
implement the separate availability/decision/execution contract. Date-only modeled
next-session availability is a sensitivity assumption. Unverified short-interest
publication cannot be certified by adding one day. The historical options composite
inherits that blocker. See `training/v1/data.py:35` and `docs/TIMESTAMP_AND_NO_LOOKAHEAD_POLICY.md`.

**Full rerun not launched:** exact historical inputs/checkpoints are missing; more
fundamentally, the required options panel lacks receipt/release/vintage evidence and
there is no recovered validation-only selection lock for these six models. Existing
authoritative Panel A is a different input protocol without options and V1 experts
are not all six historical implementations. Gen1–4 results cannot fill Table2 slots.
Removing problematic options or replacing the input panel would be a separately
specified prospective experiment, not recovered historical evidence. No permission
issue prevents training; these are scientific input/identity gates.

To unblock: supply/recover original run receipts, scaler/processed panel and weights
where possible; recover options vendor delivery and short-interest releases, or define
a reduced, explicitly different feature protocol; construct a versioned chunk-invariant
builder; lock chronological train/validation and selection using validation only;
pass all causality/accounting tests; then train DQN, AC, SAC and options DQN/AC separately
for each seed11/22/33/44/55 and construct ensembles from that seed's exact checkpoints.
The previously inspected 2021–2022 window remains exploratory even after repairs.
No 2025 lockbox performance was accessed.

## 4. Outer beta versus inner hedge

`scripts/run_meta_ensemble.py:42` uses max(0,t-20):t exclusive of t; scores are zero
with fewer than five observations. Score = annualized mean/std(ddof=0, epsilon1e-8)
minus1.5*abs(rolling MDD) minus.35*mean turnover. Softmax T=1, options probability
clipped[0,.15] reproduces the saved report; equal initial scores imply beta=.15.
Differences/qualifications: MDD is computed on cumprod without prepending initial1;
the score return is gross-cost, whereas wealth compounds(1+gross)*(1-cost);
CLI default cap=.40 and delta=None need explicit overrides to .15 and .05.
Delta.05 limits final asset weights, not beta itself. Logged weights are rounded to
three decimals and outer replay must read those saved bytes. Inner hedge blends
DQN.28/AC.24 times clipped stress above threshold.55, possibly combined with other
hedges via max; it is not outer beta and is not bounded by.15.

## 5. Results and uncertainty: keep old and new separate

Historical logged Meta wealth={meta['final_net_worth']:.8f}; fixed={fixed['final_net_worth']:.8f};
paired wealth difference={meta['final_net_worth']-fixed['final_net_worth']:.8f} dollars.
Historical report Sharpe difference={meta['sharpe']-fixed['sharpe']:.8f}.
`HISTORICAL_METRICS.csv` reports both the original mixed convention and a distinctly
labeled equity-consistent diagnostic. The saved summary reconstructs equity from
gross-cost, so its Meta terminal10732.238062 differs from logged10732.185384. Neither
is silently substituted. Historical Sortino divides by the standard deviation of
negative returns, not the full-sample downside RMS; disclose that definition.

The following is an **additional historical single-policy diagnostic**, not five-seed
evidence. Net returns are reconstructed from logged wealth so wealth and risk metrics
use one accounting stream, with initial10000 included for MDD. Moving-block bootstrap:
20 consecutive sessions,2000 replicates, RNG seed11, shared date indices across both
portfolios, percentile95% intervals. Blocks are sampled from starts0..n-20, concatenated
and truncated to360. No model retraining occurs in bootstrap.

| Metric (Meta minus fixed) | Observed | Paired95% CI |
|---|---:|---|
{paired}

This cannot correct post-selection bias, data leakage, missing run provenance or
algorithmic training variance. Reordered blocks break path dynamics at boundaries;
drawdown intervals are conditional diagnostics. No statistical superiority is claimed.
For future five-seed outputs, use sample std(ddof=1), exact common dates and same-seed
pairing; share each date resample across seeds because five seeds are not five independent
market histories. Existing `training/v1/statistics.py` supplies paired block infrastructure.

`MULTISEED_RESULTS.csv` has30 requested model/seed rows, all explicitly BLOCKED_NOT_RUN
and UNKNOWN metrics. **No new mean±std Table2 exists**. It would be misleading to fill
it with old runs, synthetic outputs or upgraded-pipeline results.

## 6. Verification and runtime

Test subprocess exit={test_code}; detailed stdout/stderr and hashes are in `TEST_RECEIPT.json`.
Tests cover historical replay, accounting, train-only scaling, availability and future
perturbation of raw features, outer beta and neural actions/account state. Tests that
demonstrate historical scaler/backfill defects pass when the defect is reproduced;
a green suite is not a clean historical leakage verdict.

Timing information: `TIMING_ENVIRONMENT.json` and optional `TIMING_PILOT.csv`.
Pilot is seed11, one episode each of existing causal DQN/online AC on a pre-2019 prefix,
with checkpoint/config/scaler receipts under `{runtime.as_posix()}/timing_pilot`.
Its100-epoch linear extrapolation omits validation, teacher pretraining, PPO, SAC,
options preprocessing and warm-buffer effects. It is engineering timing only, not a
completed paper seed. Full six-model five-seed wall time remains UNKNOWN until those
components and the causal input panel are runnable. Current hardware is not historical
hardware, and absence of a GPU is not asserted as the blocker.

## 7. Required manuscript edits

Locations below refer to `MANUSCRIPT_EXTRACT.txt` body indices, not Word page numbers.

* Abstract (body5): retain numbers as preserved single-run descriptive evidence; change
  “out-of-sample” to “historical chronological holdout used during method development”;
  add that end-to-end training and point-in-time options availability are unverified.
* Methodology (body37): replace convex AC template mixture with categorical template
  selection; give54/62 X dimensions, account columns and eight templates with source-inferred
  qualification. State that L=30 selection provenance is unknown.
* Feature construction (body41): replace intended train-only scaling with the actual
  train-plus-validation historical fit and clearly separate the corrected prospective protocol.
  Do not imply macro features are active in the selected no-macro options config.
* Accounting (body43–47): distinguish logged wealth multiplicative costs from historical
  gross-minus-cost metric returns; specify ddof,252 annualization and Sortino definition.
* Experts (body49): distinguish positive online-TD AC from options categorical PPO;
  SAC is retained-report evidence with missing log/config/checkpoint.
* Meta (body53–56): explicitly label holdout-informed blend choice; retain score formula
  with warmup, ddof/epsilon, initial-equity MDD convention and CLI overrides. Keep beta
  distinct from internal hedge coefficients and from the per-asset movement bound.
* Experimental Setup (body63–69): use run lineage/config tables; exact split dates and
  original hardware are UNKNOWN. Five logs verify360 aligned dates; SAC does not.
  Explain missing download/receipt/vintage and adjusted-price provenance.
* Table2 (body70–71): retain as historical single-run table with provenance footnotes;
  SAC is report-only. Do not label mean±std or replace cells with causal-pipeline results.
  Provide a separate future table only after all30 requested evaluations are complete.
* Results/Conclusion (body81,111,113–117): replace “main source of robustness” and
  “consistent combination” with a small descriptive single-holdout difference; neither
  repeated-seed advantage nor significance nor no-lookahead certification is established.
  Add paired diagnostic separately from original unpaired bootstrap Table7.

The DOCX itself was not rewritten, so original manuscript claims remain available for comparison.
'''
    (out/'REPORT.md').write_text(content, encoding='utf-8')
    commands = f'''# Reproduce into NEW directories from repository root (PowerShell)
# Existing paths are rejected; change the suffix for each rerun.
& "{identity['python_executable']}" -m scripts.audit_manuscript_reproducibility --manuscript "{identity['manuscript']}" --output docs/research/manuscript_audit_recheck --runtime-root artifacts/manuscript_audit_recheck --timing-pilot

# Narrow tests; historical replay writes only fresh UUID directories.
& "{identity['python_executable']}" -m unittest tests.v1.test_manuscript_audit tests.v1.test_core tests.v1.test_legacy tests.v1.test_registry_stats -v

# Outer overlay replay only: explicit historical overrides, fresh output path.
& "{identity['python_executable']}" scripts/run_meta_ensemble.py --baseline-log results/ensemble_current/ENSEMBLE_trade_log.csv --options-log results/options_ensemble_current/ENSEMBLE_trade_log.csv --results-dir artifacts/manuscript_meta_replay_new --strategy adaptive_blend --adaptive-window 20 --adaptive-temperature 1.0 --min-options-weight 0 --max-options-weight .15 --max-weight-delta .05 --transaction-cost .001

# No full-retraining command is certified: causal options panel/selection identity is blocked.
# Do not run legacy main.py to pretend to resolve that gate; it fits validation scaling
# and can write results/latest_run.txt. See REPORT.md for the exact unblock sequence.
'''
    (out/'RERUN.ps1').write_text(commands, encoding='utf-8')


if __name__ == '__main__':
    main()
