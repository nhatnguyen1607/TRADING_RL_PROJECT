"""Anchored Gen4 gate and OOF integration. No research execution entrypoint."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from . import gen4_oof as oof
from .metagate import MARKET_FEATURES, sequential_rollout
from .data import FoldScaler, validate_index
from .registry import RunRegistry, canonical_json
from .local_data import sha256
from .lockbox import guard_dates
from .seeds import seed_everything
from .metagate_pipeline import inputs, ENV, PANEL_HASH, digest

FEATURES = tuple(MARKET_FEATURES)
OOF_MANIFEST_SHA = 'b17c2ebcb335d0ce7c609d2bdf33dd66ccd2373ee04f16eede747e6cd115e956'
OOF_RECEIPT_SHA = '5363d56d2bbf4f69640983dabc6a9039a8304c62f1b2ef2334b799940f3c0131'
OPTIMIZER = dict(lr=.01,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False)
EPOCHS = 20


def schema(context):
    if tuple(context.columns)!=FEATURES:raise ValueError('Exact seven-feature order required')
    validate_index(context.index);guard_dates(context.index,fitting=True)


class ResidualGate(nn.Module):
    """Eight parameters; previous alpha is accepted only for rollout API parity."""
    def __init__(self):
        super().__init__();self.linear=nn.Linear(7,1,dtype=torch.float64)
        nn.init.zeros_(self.linear.weight);nn.init.zeros_(self.linear.bias)

    def alpha_step(self,x,previous=None):
        if x.shape[-1]!=7 or not torch.isfinite(x).all():raise ValueError('Invalid context tensor')
        score=self.linear(x).squeeze(-1)
        alpha=.50+.10*torch.tanh(score)
        return alpha,score,alpha

    def forward(self,x):return self.alpha_step(x)[0]


def market_context(panel):
    """Exactly the frozen market block; no expert-history or relation reads."""
    guard_dates(panel.index,fitting=True);validate_index(panel.index)
    audit=['HYG','LQD','EMB','CBOE_VIX','DGS2','DGS10','DTWEXBGS']
    for name in audit:
        available=pd.to_datetime(panel[name+'_available_at'])
        if available.isna().any() or (available.to_numpy()>panel.index.to_numpy()).any():raise ValueError('Unavailable market feature: '+name)
    out=panel[['SPY_Volatility_20','SPY_Momentum_20','CBOE_VIX','DGS10_minus_DGS2']].copy()
    out['VIX_change20']=panel.CBOE_VIX.pct_change(20,fill_method=None)
    out['USD_change20']=panel.DTWEXBGS.pct_change(20,fill_method=None)
    out['credit_return20']=panel[['HYG_credit_return','LQD_credit_return','EMB_credit_return']].mean(axis=1).rolling(20,min_periods=20).mean()
    return out.loc[:,list(FEATURES)]


def paired_oof(ac,dqn,outer_end):
    for log in (ac,dqn):
        guard_dates(log.date,fitting=True);guard_dates(log.prediction_date,fitting=True)
        if log.empty or log.date.duplicated().any():raise ValueError('Empty/duplicate OOF stream')
        a=pd.to_datetime(log.expert_train_end);b=pd.to_datetime(log.prediction_date);c=pd.to_datetime(log.date)
        if not ((a<b)&(b==pd.to_datetime(log.decision_cutoff))&(b<c)&(c<=pd.Timestamp(outer_end))).all():raise ValueError('In-sample/future OOF row')
        weights=np.stack(log.executed_weights)
        if weights.shape!=(len(log),3) or not np.isfinite(weights).all() or (weights<0).any() or (weights.sum(axis=1)>.7000001).any():raise ValueError('Invalid expert proposals')
    for column in ('date','prediction_date','decision_cutoff','seed','dataset_hash'):
        if not ac[column].equals(dqn[column]):raise ValueError('Unpaired OOF '+column)


@dataclass
class Block:
    context: pd.DataFrame
    ac: pd.DataFrame
    dqn: pd.DataFrame
    returns: np.ndarray
    source_hashes: tuple = ()

    def validate(self,fold):
        schema(self.context);paired_oof(self.ac,self.dqn,fold['train_end'])
        if not self.context.index.equals(pd.DatetimeIndex(self.ac.prediction_date)):raise ValueError('Context cutoff mismatch')
        if self.returns.shape!=(len(self.context),3) or not np.isfinite(self.returns).all() or (self.returns<=-1).any():raise ValueError('Invalid arriving returns')
        if self.context.index.min()<pd.Timestamp(fold['train_start']):raise ValueError('Context before train partition')


def validate_receipt(m,r,manifest_hash=OOF_MANIFEST_SHA):
    if manifest_hash!=OOF_MANIFEST_SHA or r['manifest_sha']!=OOF_MANIFEST_SHA:raise ValueError('Wrong OOF manifest')
    required=dict(UNIQUE_FITS_COMPLETE=200,LOGICAL_REQUIREMENTS_COMPLETE=500,IN_SAMPLE_OOF_ROWS=0,DUPLICATE_COMPLETE_KEYS=0,STRICT_OOF_ASSERTION='PASS',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)
    if any(r.get(k)!=v for k,v in required.items()):raise ValueError('Incomplete/invalid OOF coverage')
    if m['FINAL_LOCKBOX_2025']!='CLOSED' or m['strategy_metric_access_count']!=0:raise ValueError('Lockbox violation')
    if len(r['requirements'])!=500 or len(m['specs'])!=200:raise ValueError('OOF matrix incomplete')


@dataclass
class Coverage:
    manifest: dict
    receipt: dict
    predictions: dict


def verify_coverage():
    """Read-only hashes/dates/identities; never calls metrics or fitting."""
    mp=oof.MANIFEST;rp=oof.ROOT/'receipts/OOF_COVERAGE_COMPLETE.json'
    if sha256(mp)!=OOF_MANIFEST_SHA or sha256(rp)!=OOF_RECEIPT_SHA:raise ValueError('Frozen OOF evidence changed')
    m=oof.read(mp);r=oof.read(rp);validate_receipt(m,r)
    for path,h in m['frozen_files'].items():
        if sha256(path)!=h:raise ValueError('OOF source identity changed: '+path)
    oof.check_final(m['final_experts'])
    groups={};logical=set();predictions={};nrows=0;gap=[]
    for row in r['requirements']:
        key=(int(row['outer_fold']),row['physical_fit_key'])
        if key in logical:raise ValueError('Duplicate logical coverage')
        logical.add(key);groups.setdefault(row['physical_fit_key'],[]).append(row)
    if set(groups)!=set(m['specs']):raise ValueError('Unmatched physical coverage')
    for pk,s in m['specs'].items():
        source=oof.source_for(s,m);rows=groups[pk];row=rows[0]
        p=Path(row['prediction_path']);meta=RunRegistry.verify(p)
        if oof.complete(oof.ROOT/'predictions'/pk)!=p:raise ValueError('Noncanonical prediction')
        if meta['status']!='COMPLETE' or meta['config']['manifest_hash']!=OOF_MANIFEST_SHA:raise ValueError('Invalid prediction registry')
        fit_hash=sha256(source/'checkpoint.pt');pred_hash=sha256(p/'predictions.csv')
        expected={(int(c['outer_fold']),c['oof_prediction_start'],c['oof_prediction_end']) for c in s['consumers']}
        actual={(int(c['outer_fold']),c['oof_prediction_start'],c['oof_prediction_end']) for c in rows}
        if expected!=actual or any(c['fit_hash']!=fit_hash or c['prediction_hash']!=pred_hash or Path(c['fit_path']).resolve()!=source.resolve() or Path(c['prediction_path']).resolve()!=p.resolve() for c in rows):raise ValueError('Coverage reference mismatch')
        log=pd.read_csv(p/'predictions.csv',float_precision='round_trip')
        gap.append(oof.validate_predictions(log,s,m))
        if not (log.checkpoint_hash==fit_hash).all() or len(log)!=row['rows']:raise ValueError('Prediction provenance mismatch')
        nrows+=len(log);predictions[pk]=dict(path=str(p),sha256=pred_hash)
    if nrows!=r['OOF_PREDICTION_ROWS'] or min(gap)!=r['MIN_TRAIN_END_TO_PREDICTION_GAP']:raise ValueError('OOF row reconciliation failed')
    return Coverage(m,r,predictions)


def read_prediction(coverage,pk):
    rec=coverage.predictions[pk];p=Path(rec['path'])/'predictions.csv'
    if sha256(p)!=rec['sha256']:raise ValueError('Prediction changed after audit')
    log=pd.read_csv(p,float_precision='round_trip');log['executed_weights']=log.executed_weights.map(json.loads)
    return log


def assemble_oof(coverage,k,seed):
    if k not in range(5) or seed not in oof.SEEDS:raise ValueError('Unregistered fold/seed')
    validate_receipt(coverage.manifest,coverage.receipt)
    panel,folds,_=inputs();context=market_context(panel);blocks=[]
    records=[r for r in coverage.receipt['requirements'] if int(r['outer_fold'])==k and r['seed']==seed]
    for year in range(2016,2019+k):
        pair={r['expert']:r for r in records if int(r['oof_prediction_start'][:4])==year}
        if set(pair)!= {'AC','DQN_V3'}:raise ValueError('Incomplete annual expert pair')
        ac=read_prediction(coverage,pair['AC']['physical_fit_key']);dq=read_prediction(coverage,pair['DQN_V3']['physical_fit_key'])
        cutoff=pd.DatetimeIndex(ac.prediction_date);execution=pd.DatetimeIndex(ac.date)
        price=panel[panel.attrs['asset_cols']]
        returns=price.loc[execution].to_numpy()/price.loc[cutoff].to_numpy()-1
        block=Block(context.loc[cutoff].copy(),ac,dq,returns,(pair['AC']['prediction_hash'],pair['DQN_V3']['prediction_hash']))
        block.validate(folds[k]);blocks.append(block)
    return blocks


class ContextScaler:
    def __init__(self,snapshot):
        self.snapshot=snapshot
        if tuple(snapshot['feature_names'])!=FEATURES:raise ValueError('Persisted feature order mismatch')
        self.hash=digest(snapshot)

    @classmethod
    def fit(cls,contexts,fold):
        for context in contexts:schema(context)
        finite=[x.loc[np.isfinite(x.to_numpy()).all(axis=1)] for x in contexts]
        joined=pd.concat(finite).sort_index();validate_index(joined.index)
        if joined.empty or joined.index.min()<pd.Timestamp(fold['train_start']) or joined.index.max()>pd.Timestamp(fold['train_end']):raise ValueError('Invalid scaler training dates')
        scaler=FoldScaler().fit(joined,joined.index.min(),joined.index.max(),fold=fold['fold_id'],run_id='GEN4_CONTEXT')
        return cls(scaler.snapshot())

    def transform(self,context,*,evaluation=False):
        schema(context)
        if evaluation and pd.Timestamp(self.snapshot['fit_end'])>=context.index.min():raise ValueError('Scaler not strictly before evaluation')
        ready=np.isfinite(context.to_numpy()).all(axis=1);x=np.zeros(context.shape,dtype=np.float64)
        x[ready]=(context.to_numpy()[ready]-np.asarray(self.snapshot['mean']))/np.asarray(self.snapshot['scale'])
        return torch.tensor(x,dtype=torch.float64),torch.tensor(ready)

    def save(self,path):
        oof.write_once(path,canonical_json(dict(snapshot=self.snapshot,sha256=self.hash)))

    @classmethod
    def load(cls,path):
        saved=oof.read(path)
        if digest(saved['snapshot'])!=saved['sha256']:raise ValueError('Scaler hash mismatch')
        return cls(saved['snapshot'])


def rollout(model,block,scaler):
    x,ready=scaler.transform(block.context)
    # Existing rollout coefficient is its first expert argument. Swap arguments
    # so Gen4 alpha is DQN-oriented; execution/accounting itself is unchanged.
    return sequential_rollout(model,x,ready,torch.tensor(np.stack(block.dqn.executed_weights),dtype=torch.float64),torch.tensor(np.stack(block.ac.executed_weights),dtype=torch.float64),torch.tensor(block.returns,dtype=torch.float64),fee=.001)


def objective(out):return -torch.log1p(out[:,0]).mean()


def fit_gate(blocks,fold,seed,*,coverage=None,synthetic=False):
    if seed not in oof.SEEDS:raise ValueError('Unregistered seed')
    if not blocks:raise ValueError('No training blocks')
    if any(a.context.index.max()>=b.context.index.min() for a,b in zip(blocks,blocks[1:])):raise ValueError('Blocks must be chronological and disjoint')
    for block in blocks:block.validate(fold)
    if synthetic:
        if any(pd.to_datetime(b.ac.date).max()>=pd.Timestamp('2015-01-01') for b in blocks):raise ValueError('Synthetic fixtures must precede research dates')
    else:
        if coverage is None:raise ValueError('Verified500/500 OOF coverage required')
        # Assemble afresh from immutable evidence rather than trust caller arrays.
        verified=verify_coverage();blocks=assemble_oof(verified,fold['fold_id'],seed)
        _,folds,_=inputs()
        if fold!=folds[fold['fold_id']]:raise ValueError('Changed research fold')
    torch.set_num_threads(1);seed_everything(seed);model=ResidualGate()
    scaler=ContextScaler.fit([b.context for b in blocks],fold)
    optimizer=torch.optim.Adam(model.parameters(),**OPTIMIZER);history=[]
    for epoch in range(EPOCHS):
        optimizer.zero_grad();losses=[]
        for block in blocks:
            loss=objective(rollout(model,block,scaler));(loss/len(blocks)).backward();losses.append(float(loss.detach()))
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite gradient')
        optimizer.step();history.append(dict(epoch=epoch+1,loss=float(np.mean(losses))))
    return model,scaler,history


def require_final_stream(log,expert_path,expert,k,seed,fold,stage):
    """Validate a future evaluation stream against frozen final expert identity."""
    if stage not in ('validation','test') or expert not in ('AC','DQN_V3'):raise ValueError('Unknown evaluation role')
    m=oof.read(oof.MANIFEST);old=oof.read(oof.prior.MANIFEST)
    if sha256(oof.MANIFEST)!=OOF_MANIFEST_SHA:raise ValueError('Manifest changed')
    expected=old['expert_sources'][f'{k}_AC_{seed}']['path'] if expert=='AC' else next(r['path'] for r in oof.read(oof.prior.ROOT/'TRAINING_COMPLETE.json')['fits'] if r['mode']=='V3_PRIMARY' and r['fold']==k and r['seed']==seed)
    if Path(expert_path).resolve()!=Path(expected).resolve():raise ValueError('Auxiliary expert cannot replace final expert')
    oof.check_final(m['final_experts']);meta=RunRegistry.verify(expert_path)
    if meta['status']!='COMPLETE' or meta['seed']!=seed or meta['fold']['train_end']!=fold['train_end']:raise ValueError('Final expert mismatch')
    guard_dates(log.date);guard_dates(log.decision_cutoff)
    start,end=fold[stage+'_start'],fold[stage+'_end']
    if str(pd.Timestamp(log.date.iloc[0]).date())!=start or str(pd.Timestamp(log.date.iloc[-1]).date())!=end:raise ValueError('Evaluation calendar mismatch')
    if not (log.checkpoint_hash==sha256(Path(expert_path)/'checkpoint.pt')).all() or not (log.seed==seed).all():raise ValueError('Evaluation checkpoint mismatch')
    if not (log.dataset_hash==PANEL_HASH).all() or not (log.transaction_cost==.001).all():raise ValueError('Evaluation data/accounting mismatch')
    validate_index(pd.DatetimeIndex(log.date))
    if not ((pd.to_datetime(log.expert_train_end)<=pd.to_datetime(log.decision_cutoff))&(pd.to_datetime(log.decision_cutoff)<pd.to_datetime(log.date))).all():raise ValueError('Future expert output')


def evaluate(env,ac,dqn,context,model,scaler,*,final_paths=None,stage=None,synthetic=False):
    """Future canonical execution adapter; only synthetic use in software gate."""
    guard_dates(env.dates);schema(context)
    if (env.transaction_cost,env.max_weight_delta,env.max_total_allocation)!=(.001,.08,.70):raise ValueError('Changed canonical execution')
    if synthetic:
        if env.score_end>=pd.Timestamp('2015-01-01'):raise ValueError('Synthetic evaluation must precede research dates')
    else:
        if final_paths is None:raise ValueError('Frozen final expert identities required')
        panel,folds,_=inputs();fold=folds[env.fold]
        expected_context=market_context(panel).loc[pd.DatetimeIndex(ac.decision_cutoff)]
        if not context.equals(expected_context):raise ValueError('Noncanonical or unavailable evaluation context')
        require_final_stream(ac,final_paths['AC'],'AC',env.fold,env.seed_value,fold,stage)
        require_final_stream(dqn,final_paths['DQN_V3'],'DQN_V3',env.fold,env.seed_value,fold,stage)
    if not context.index.equals(pd.DatetimeIndex(ac.decision_cutoff)) or not ac.date.equals(dqn.date) or not ac.decision_cutoff.equals(dqn.decision_cutoff):raise ValueError('Unpaired evaluation calendar')
    for log in (ac,dqn):
        weights=np.stack(log.executed_weights)
        if not np.isfinite(weights).all() or (weights<0).any() or (weights.sum(axis=1)>.7000001).any():raise ValueError('Invalid expert proposals')
        if not (log.seed==env.seed_value).all():raise ValueError('Wrong evaluation seed')
    x,ready=scaler.transform(context,evaluation=True)
    expected=env.dates[env.start_cutoff+1:env.end_index+1]
    if not pd.DatetimeIndex(ac.date).equals(expected):raise ValueError('Wrong execution calendar')
    env.reset()
    for i in range(len(ac)):
        with torch.no_grad():alpha,score,_=model.alpha_step(x[i])
        if not bool(ready[i]):alpha=x.new_tensor(.5)
        a=float(alpha);aw=np.asarray(ac.executed_weights.iloc[i]);dw=np.asarray(dqn.executed_weights.iloc[i])
        env.step(a*dw+(1-a)*aw)
        raw_context={name:(float(v) if np.isfinite(v) else None) for name,v in context.iloc[i].items()}
        env.rows[-1].update(alpha_DQN=a,delta=a-.5,score=float(score),alpha_warmup=not bool(ready[i]),ac_proposal=aw.tolist(),dqn_proposal=dw.tolist(),raw_context=raw_context,standardized_context=x[i].tolist(),feature_order=list(FEATURES),scaler_hash=scaler.hash,feature_available_by=str(context.index[i]))
    return pd.DataFrame(env.rows)


def parameter_record(model,scaler):
    return dict(feature_order=list(FEATURES),coefficients=model.linear.weight.detach().cpu().numpy()[0].tolist(),bias=float(model.linear.bias.detach()[0]),alpha_orientation='DQN',anchor=.50,residual_bound=.10,optimizer=OPTIMIZER,epochs=EPOCHS,scaler=scaler.snapshot,scaler_hash=scaler.hash,OOF_MANIFEST_SHA=OOF_MANIFEST_SHA,FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)


def load_final_stream(path,expert,k,seed,fold,stage):
    """Future read-only registry-backed validation/test stream loading."""
    path=Path(path);meta=RunRegistry.verify(path)
    if meta['status']!='COMPLETE':raise ValueError('Evaluation stream incomplete')
    cfg=meta['config'];expert_path=cfg.get('expert_path',cfg.get('expert_run'))
    if expert_path is None:raise ValueError('Missing final expert source path')
    log=pd.read_csv(path/'trades.csv',float_precision='round_trip')
    log['executed_weights']=log.executed_weights.map(json.loads)
    require_final_stream(log,expert_path,expert,k,seed,fold,stage)
    if cfg['checkpoint_hash']!=sha256(Path(expert_path)/'checkpoint.pt'):raise ValueError('Stream registry checkpoint mismatch')
    return log,expert_path
