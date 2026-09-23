"""Synthetic-only Gen4 method/software gate; no real research fitting."""
import copy
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from training.v1 import gen4_metagate as g
from training.v1 import gen4_reporting as r
from training.v1.metagate import evaluate_gate
from training.v1.environment import CausalPortfolioEnv
from training.v1.accounting import transition
from training.v1.gen3_hold_dqn import SEEDS
from .helpers import frame


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def context(self,index):return pd.DataFrame(np.zeros((len(index),7)),index=index,columns=g.FEATURES)

    def block(self,superior='DQN',n=40):
        dates=pd.bdate_range('2010-02-01',periods=n+1);ctx=self.context(dates[:-1]);dw=[.6,0.,0.];aw=[0.,0.,0.]
        if superior=='AC':dw,aw=aw,dw
        if superior=='SAME':aw=dw
        def stream(weights):return pd.DataFrame(dict(date=dates[1:],decision_cutoff=dates[:-1],prediction_date=dates[:-1],expert_train_end='2009-12-31',executed_weights=[weights]*n,seed=42,dataset_hash='a'*64))
        block=g.Block(ctx,stream(aw),stream(dw),np.tile([.01,0.,0.],(n,1)))
        fold=dict(fold_id=0,train_start='2010-01-01',train_end=str(dates[-1].date()))
        return block,fold

    def scaler(self,block,fold):return g.ContextScaler.fit([block.context],fold)

    def test_lower_bound_extremes(self):
        model=g.ResidualGate()
        for bias in (-1e6,-100,-10,0,10,100,1e6):
            with torch.no_grad():model.linear.bias.fill_(bias)
            a=model(torch.zeros(7,dtype=torch.float64));self.assertGreaterEqual(float(a.detach()),.4);self.assertTrue(torch.isfinite(a))

    def test_upper_bound_extremes(self):
        model=g.ResidualGate()
        for bias in (-1e6,-100,-10,0,10,100,1e6):
            with torch.no_grad():model.linear.bias.fill_(bias)
            self.assertLessEqual(float(model(torch.zeros(7,dtype=torch.float64)).detach()),.6)

    def test_zero_exact_anchor(self):self.assertEqual(float(g.ResidualGate()(torch.ones(7,dtype=torch.float64)).detach()),.5)

    def test_positive_dqn_orientation(self):
        model=g.ResidualGate()
        with torch.no_grad():model.linear.bias.fill_(1.)
        self.assertGreater(float(model(torch.zeros(7,dtype=torch.float64)).detach()),.5)

    def test_negative_ac_orientation(self):
        model=g.ResidualGate()
        with torch.no_grad():model.linear.bias.fill_(-1.)
        self.assertLess(float(model(torch.zeros(7,dtype=torch.float64)).detach()),.5)

    def test_no_accumulation_identical_context(self):
        model=g.ResidualGate();x=torch.ones(7,dtype=torch.float64)
        with torch.no_grad():model.linear.bias.fill_(.3)
        expected=model(x)
        for previous in (.1,.4,.5,.6,.9):self.assertTrue(torch.equal(model.alpha_step(x,torch.tensor(previous))[0],expected))

    def test_permuted_history_irrelevant(self):
        model=g.ResidualGate();x=torch.arange(7,dtype=torch.float64)
        with torch.no_grad():model.linear.weight.fill_(.1)
        a=model(x).detach().clone()
        for value in (.6,.4,.6,.5,.4):model.alpha_step(x*value,torch.tensor(value))
        self.assertTrue(torch.equal(a,model(x)))

    def test_one_affine_eight_parameters(self):
        model=g.ResidualGate();self.assertEqual(sum(p.numel() for p in model.parameters()),8)
        self.assertEqual([type(x) for x in model.children()],[torch.nn.Linear])

    def test_exact_seven_feature_order(self):
        self.assertEqual(g.FEATURES,('SPY_Volatility_20','SPY_Momentum_20','CBOE_VIX','VIX_change20','DGS10_minus_DGS2','credit_return20','USD_change20'))

    def test_reordered_features_rejected(self):
        b,f=self.block()
        with self.assertRaises(ValueError):g.schema(b.context.iloc[:,::-1])

    def test_expert_history_excluded(self):
        b,f=self.block();b.context['DQN_sharpe20']=0
        with self.assertRaises(ValueError):g.schema(b.context)

    def test_relations_excluded(self):
        b,f=self.block();b.context['corr_SPY_TLT']=0
        with self.assertRaises(ValueError):g.schema(b.context)

    def test_scaler_persistence_and_hash(self):
        b,f=self.block();s=self.scaler(b,f)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'scaler.json';s.save(p);loaded=g.ContextScaler.load(p)
            self.assertEqual(loaded.hash,s.hash);self.assertEqual(loaded.snapshot,s.snapshot)

    def test_scaler_future_rows_rejected(self):
        b,f=self.block();f['train_end']='2010-02-05'
        with self.assertRaises(ValueError):self.scaler(b,f)

    def test_scaler_strict_before_evaluation(self):
        b,f=self.block();s=self.scaler(b,f)
        with self.assertRaises(ValueError):s.transform(b.context,evaluation=True)

    def test_scaler_future_perturbation_does_not_change_fit(self):
        b,f=self.block();s=self.scaler(b,f);future=self.context(pd.bdate_range('2011-01-03',periods=10));future[:]=1e9
        s.transform(future,evaluation=True);self.assertEqual(s.hash,self.scaler(b,f).hash)

    def test_missing_context_anchor(self):
        b,f=self.block();s=self.scaler(b,f);b.context.iloc[3,0]=np.nan;model=g.ResidualGate()
        with torch.no_grad():model.linear.bias.fill_(2)
        out=g.rollout(model,b,s);self.assertEqual(float(out[3,3].detach()),.5);self.assertEqual(len(out),len(b.context))

    def test_oof_strict_acceptance(self):
        b,f=self.block();b.validate(f)

    def test_in_sample_rejected(self):
        b,f=self.block();b.dqn.loc[0,'expert_train_end']=str(b.context.index[0])
        with self.assertRaises(ValueError):b.validate(f)

    def test_oof_manifest_rejected(self):
        with self.assertRaises(ValueError):g.validate_receipt({}, {},'f'*64)

    def test_incomplete_coverage_rejected(self):
        m={'FINAL_LOCKBOX_2025':'CLOSED','strategy_metric_access_count':0};receipt={'manifest_sha':g.OOF_MANIFEST_SHA,'UNIQUE_FITS_COMPLETE':199}
        with self.assertRaises(ValueError):g.validate_receipt(m,receipt)

    def test_no_real_fit_without_verified_coverage(self):
        b,f=self.block()
        with self.assertRaises(ValueError):g.fit_gate([b],f,42)

    def test_synthetic_flag_cannot_accept_research_dates(self):
        b,f=self.block();b.ac['date']=pd.Timestamp('2020-01-02')
        with self.assertRaises(ValueError):g.fit_gate([b],f,42,synthetic=True)

    def test_synthetic_dqn_superior(self):
        b,f=self.block();m,s,h=g.fit_gate([b],f,42,synthetic=True)
        self.assertGreater(float(m(torch.zeros(7,dtype=torch.float64)).detach()),.5);self.assertEqual(len(h),20)

    def test_synthetic_ac_superior(self):
        b,f=self.block('AC');m,s,h=g.fit_gate([b],f,42,synthetic=True)
        self.assertLess(float(m(torch.zeros(7,dtype=torch.float64)).detach()),.5)

    def test_identical_expert_objective_invariance(self):
        b,f=self.block('SAME');s=self.scaler(b,f);m=g.ResidualGate();base=g.objective(g.rollout(m,b,s)).detach()
        for bias in (-100.,-1.,0.,1.,100.):
            with torch.no_grad():m.linear.bias.fill_(bias)
            self.assertAlmostEqual(float(g.objective(g.rollout(m,b,s)).detach()),float(base),places=14)

    def test_deterministic_optimizer(self):
        b,f=self.block();a,sa,ha=g.fit_gate([b],f,42,synthetic=True);bmodel,sb,hb=g.fit_gate([b],f,7,synthetic=True)
        self.assertEqual(ha,hb)
        for key,value in a.state_dict().items():self.assertTrue(torch.equal(value,bmodel.state_dict()[key]))

    def test_optimizer_frozen(self):
        self.assertEqual(g.OPTIMIZER,dict(lr=.01,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False));self.assertEqual(g.EPOCHS,20)

    def test_objective_no_secondary_penalties(self):
        out=torch.tensor([[.01,999.,999.,.5,0.,.5],[-.02,999.,999.,.5,0.,.5]],dtype=torch.float64)
        self.assertEqual(float(g.objective(out)),float(-torch.log1p(out[:,0]).mean()))

    def canonical(self):
        f=frame();f.index=pd.bdate_range('2010-01-01',periods=len(f));start=f.index[30];end=f.index[69]
        def env():return CausalPortfolioEnv(f,score_start=start,score_end=end,transaction_cost=.001,max_total_allocation=.7,max_weight_delta=.08,seed=42)
        def stream(w):
            e=env();e.reset()
            while not e.done:e.step(np.asarray(w))
            log=pd.DataFrame(e.rows)
            for key,val in dict(dataset_hash='a'*64,expert_stage='SYNTHETIC',expert_train_end='2009-12-31',seed=42,transaction_cost=.001).items():log[key]=val
            log['prediction_date']=log.decision_cutoff;return log
        ac=stream([.1,.2,.1]);dq=stream([.6,0.,0.]);context=self.context(pd.DatetimeIndex(ac.decision_cutoff))
        before=self.context(pd.bdate_range('2009-01-01',periods=30));sf=dict(fold_id=0,train_start='2009-01-01',train_end='2009-12-31');scaler=g.ContextScaler.fit([before],sf)
        returns=f[f.attrs['asset_cols']].loc[pd.DatetimeIndex(ac.date)].to_numpy()/f[f.attrs['asset_cols']].loc[pd.DatetimeIndex(ac.decision_cutoff)].to_numpy()-1
        return env,ac,dq,context,scaler,returns

    def test_g0_zero_residual_roundtrip_equivalence(self):
        env,ac,dq,context,scaler,_=self.canonical();old=evaluate_gate(env(),ac,dq,context,variant='G0');new=g.evaluate(env(),ac,dq,context,g.ResidualGate(),scaler,synthetic=True)
        for col in ('net_return','next_value','turnover','cost_fraction','cost_dollars'):np.testing.assert_array_equal(old[col],new[col])
        self.assertTrue((new.alpha_DQN==.5).all())

    def test_exact_blend_and_weight_validity(self):
        env,ac,dq,context,scaler,_=self.canonical();m=g.ResidualGate()
        with torch.no_grad():m.linear.bias.fill_(1.)
        log=g.evaluate(env(),ac,dq,context,m,scaler,synthetic=True)
        for i,row in log.iloc[:-1].iterrows():
            np.testing.assert_allclose(row.target_weights,row.alpha_DQN*np.asarray(dq.executed_weights.iloc[i])+(1-row.alpha_DQN)*np.asarray(ac.executed_weights.iloc[i]),rtol=0,atol=1e-15)
            self.assertLessEqual(sum(row.executed_weights),.7000001);self.assertGreaterEqual(min(row.executed_weights),0)

    def test_executed_cost_and_wealth(self):
        env,ac,dq,context,scaler,returns=self.canonical();log=g.evaluate(env(),ac,dq,context,g.ResidualGate(),scaler,synthetic=True)
        for i,row in log.iterrows():
            expected=transition(row.previous_value,row.previous_weights,row.executed_weights,returns[i],.001)
            for key in ('next_value','turnover','cost_fraction','cost_dollars'):self.assertAlmostEqual(row[key],expected[key],places=10)
        self.assertTrue(log.terminal_order_cancelled.iloc[-1]);self.assertEqual(log.turnover.iloc[-1],0)
        self.assertFalse(np.allclose(log.cost_dollars,.5*(ac.cost_dollars+dq.cost_dollars),atol=1e-12))

    def test_differentiable_rollout_matches_canonical(self):
        env,ac,dq,context,scaler,returns=self.canonical();b=g.Block(context,ac,dq,returns);m=g.ResidualGate()
        log=g.evaluate(env(),ac,dq,context,m,scaler,synthetic=True);out=g.rollout(m,b,scaler).detach().numpy()
        np.testing.assert_allclose(out[:,0],log.net_return,rtol=0,atol=1e-12);np.testing.assert_allclose(out[:,1],log.turnover,rtol=0,atol=1e-12)

    def test_final_source_path_cannot_be_auxiliary(self):
        env,ac,dq,context,scaler,_=self.canonical()
        with patch.object(g.oof,'read',side_effect=[{'final_experts':[]},{'expert_sources':{'0_AC_42':{'path':'final'}}}]),patch.object(g,'sha256',return_value=g.OOF_MANIFEST_SHA):
            with self.assertRaisesRegex(ValueError,'Auxiliary'):g.require_final_stream(ac,'auxiliary','AC',0,42,{},'test')

    def test_evaluation_identity_required(self):
        env,ac,dq,context,scaler,_=self.canonical()
        with self.assertRaises(ValueError):g.evaluate(env(),ac,dq,context,g.ResidualGate(),scaler)

    def test_2025_context_rejected(self):
        with self.assertRaises(PermissionError):g.schema(self.context(pd.bdate_range('2025-01-02',periods=2)))

    def test_feature_availability_and_future_perturbation(self):
        dates=pd.bdate_range('2010-01-01',periods=60);p=pd.DataFrame(index=dates)
        for c in ('SPY_Volatility_20','SPY_Momentum_20','CBOE_VIX','DGS10_minus_DGS2','DTWEXBGS','HYG_credit_return','LQD_credit_return','EMB_credit_return'):p[c]=np.arange(60)+1.
        for c in ('HYG','LQD','EMB','CBOE_VIX','DGS2','DGS10','DTWEXBGS'):p[c+'_available_at']=dates
        a=g.market_context(p);p.loc[dates[40]:,'CBOE_VIX']=1e9;b=g.market_context(p);pd.testing.assert_frame_equal(a.iloc[:40],b.iloc[:40]);self.assertTrue(a.VIX_change20.iloc[:20].isna().all())
        p.loc[dates[2],'CBOE_VIX_available_at']=dates[3]
        with self.assertRaises(ValueError):g.market_context(p)

    def metrics(self):
        return pd.DataFrame([dict(fold=k,seed=s,test_start='2010-01-01',test_end='2010-12-31',**{name:(-.1 if name=='max_drawdown' else 1.) for name in r.METRICS}) for k in range(5) for s in SEEDS])

    def test_success_requires_four_favorable_folds(self):
        b=self.metrics();a=b.copy();a.loc[a.fold<3,'sharpe']+=.1;self.assertFalse(r.success_gate(a,b,integrity=True,performance_retrains=0)['passed']);a.loc[a.fold==3,'sharpe']+=.1;self.assertTrue(r.success_gate(a,b,integrity=True,performance_retrains=0)['passed'])

    def test_success_drawdown_is_paired_and_per_fold(self):
        b=self.metrics();a=b.copy();a.sharpe+=.1;a.max_drawdown=-.099;a.loc[a.fold==0,'max_drawdown']=-.116
        result=r.success_gate(a,b,integrity=True,performance_retrains=0);self.assertTrue(result['criteria']['aggregate_drawdown']);self.assertFalse(result['criteria']['per_fold_drawdown'])

    def test_integrity_and_performance_retries_veto(self):
        b=self.metrics();a=b.copy();a.sharpe+=.1
        self.assertFalse(r.success_gate(a,b,integrity=False,performance_retrains=0)['passed']);self.assertFalse(r.success_gate(a,b,integrity=True,performance_retrains=1)['passed'])

    def test_equal_sharpe_fails_equal_cost_passes(self):
        b=self.metrics();result=r.success_gate(b,b,integrity=True,performance_retrains=0)
        self.assertFalse(result['passed']);self.assertTrue(result['criteria']['cost']);self.assertTrue(result['criteria']['turnover'])

    def test_bootstrap_parameters_frozen(self):
        with patch.object(r,'paired_bootstrap',return_value='synthetic') as fn:
            self.assertEqual(r.statistics({},{}),'synthetic');self.assertEqual(fn.call_args.kwargs,dict(block_length=20,samples=1000,seed=42))

    def test_float_roundtrip_and_repeat_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.csv';q=Path(tmp)/'b.csv';table=pd.DataFrame({'x':[np.nextafter(.5,1),.1,1e-19]});r.write_table(p,table);r.write_table(q,table)
            self.assertEqual(p.read_bytes(),q.read_bytes());np.testing.assert_array_equal(r.read_table(p).x,table.x)

    def test_alpha_diagnostics_terminal_and_anchor_breaks(self):
        log=pd.DataFrame(dict(date=pd.bdate_range('2010-01-01',periods=6),alpha_DQN=[.6,.6,.5,.4,.4,.6],terminal_order_cancelled=[False]*5+[True]))
        result=r.alpha_diagnostics(log);self.assertEqual(result['longest_same_side_streak'],2);self.assertEqual(result['mechanism_rows'],5);self.assertEqual(result['boundary_060_hit_rate'],.4)

    def test_reporting_2025_guard(self):
        a=self.metrics();a['test_end']='2025-01-02'
        with self.assertRaises(PermissionError):r.success_gate(a,a,integrity=True,performance_retrains=0)

    def test_classical_definitions_retained(self):self.assertEqual(r.CLASSICAL,('BuyHold','EqualWeight','RiskParity','MinVariance','VolTarget'))


    def test_parameter_record_preserves_zero_access_and_feature_order(self):
        b,f=self.block();record=g.parameter_record(g.ResidualGate(),self.scaler(b,f))
        self.assertEqual(record['strategy_metric_access_count'],0);self.assertEqual(record['FINAL_LOCKBOX_2025'],'CLOSED');self.assertEqual(tuple(record['feature_order']),g.FEATURES)
        self.assertEqual(record['coefficients'],[0.]*7);self.assertEqual(record['bias'],0.)

    def test_chronological_blocks_required(self):
        b,f=self.block()
        with self.assertRaises(ValueError):g.fit_gate([b,b],f,42,synthetic=True)

    def test_success_paired_drawdown_not_marginal_substitution(self):
        b=self.metrics();a=b.copy();a.sharpe+=.1
        for k in range(5):
            mask=b.fold==k;b.loc[mask,'max_drawdown']=[-.01,-.02,-.1,-.01,-.02,-.1,-.01,-.02,-.1,-.01]
            a.loc[mask,'max_drawdown']=[0.,-.05,-.09,0.,-.05,-.09,0.,-.05,-.09,0.]
        gate=r.success_gate(a,b,integrity=True,performance_retrains=0)
        self.assertTrue(gate['criteria']['aggregate_drawdown']);self.assertGreater(a.max_drawdown.abs().median(),b.max_drawdown.abs().median())

    def test_classical_reporting_all_five_without_primary_veto(self):
        a=self.metrics();base=a[a.seed==42].copy();base.sharpe+=10
        result=r.classical_comparisons(a,{name:base.copy() for name in r.CLASSICAL})
        self.assertFalse(result['classical_competitive']);self.assertEqual(len(result['comparisons']),5)

    def test_hierarchical_reporting_not_pooled(self):
        env,ac,dq,context,scaler,_=self.canonical();log=g.evaluate(env(),ac,dq,context,g.ResidualGate(),scaler,synthetic=True)
        result=r.summarize_runs({(0,42):log,(0,7):log,(1,42):log})
        self.assertEqual(len(result['per_run']),3);self.assertEqual(len(result['per_fold']),2);self.assertEqual(result['equal_fold_alpha_mean']['mean_alpha'],.5)

    def test_runner_no_training_or_lockbox_option(self):
        import io
        from scripts.check_gen4_metagate import main
        with patch('scripts.check_gen4_metagate.verify_coverage') as audit,patch('sys.stderr',new=io.StringIO()):
            for args in (['--audit-oof','--allow-lockbox'],['--stage','train'],['--audit-oof','--year','2025']):
                with self.assertRaises(SystemExit):main(args)
            audit.assert_not_called()


if __name__=='__main__':unittest.main()
