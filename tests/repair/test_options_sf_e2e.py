import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from training.repair.options_sf_e2e import Book,positive,scores,rollout,validate_clock,EXPERTS
from training.repair import options_assumed as o
from tests.repair.test_options_assumed import frame

def fixture():
    f=frame(100);f.attrs['core_features']=['signal']
    for c in o.OPTIONS:f[c]=0.
    t=pd.DataFrame(index=f.index);t['decision_time']=o.wall(f.index,23,30);t['quote_session']=f.index-pd.Timedelta(days=1)
    t['quote_time_min']=o.wall(f.index-pd.Timedelta(days=1),16);t['quote_time_max']=t.quote_time_min
    t['available_at_assumed']=o.wall(f.index,0)
    return f,t,dict(fold=0,start=str(f.index[30].date()),end=str(f.index[94].date()))

class Policy:
    def __init__(self,model):self.model=model
    def act(self,state,deterministic=True):
        # A deterministic, account-sensitive policy; market columns remain real fixture inputs.
        a=1 if self.model in ['DQN','SAC'] else 3
        if self.model=='DQN' and state[-1,-3]>.3:a=3
        return (a,None,None) if self.model in ['AC','OptionsPPO'] else a

def agents(model,env,seed):return Policy(model)

class EndToEndTests(unittest.TestCase):
    def test_mark_account_and_self_financing_execution(self):
        b=Book();b.cash=30.;b.units=np.array([7.,0,0]);p=np.array([11.,10,10]);a,v=b.account(p)
        np.testing.assert_allclose(a,[30/107,77/107,0,0]);self.assertEqual(v,107.)
        target=b.smooth(np.array([.7,0,0]),p);before=b.units.copy();forecast=b.preview(target,p)
        np.testing.assert_array_equal(b.units,before)
        b.execute(target,p,p,dict(terminal_order_cancelled=False))
        self.assertAlmostEqual(b.rows[-1]['cost_fraction'],forecast,14)
        self.assertAlmostEqual(b.cash+b.units@p,b.rows[-1]['next_value'],11)

    def test_positive_warmup_cap_and_cost_hurdle(self):
        b=Book();base=Book();opt=Book();p=np.ones(3)*100;bw=np.array([0,0,0]);ow=np.array([.7,0,0])
        self.assertEqual(positive(b,bw,ow,base,opt,p,{'score_gap':2})[0],0.)
        base.rows=[dict(gross_return=0.)]*20;opt.rows=[dict(gross_return=.000001)]*20
        self.assertEqual(positive(b,bw,ow,base,opt,p,{'score_gap':2})[0],0.)
        opt.rows=[dict(gross_return=.1)]*20
        beta,_=positive(b,bw,ow,base,opt,p,{'score_gap':2});self.assertGreater(beta,0);self.assertLessEqual(beta,.15)
        self.assertEqual(positive(b,bw,ow,base,opt,p,{'score_gap':0})[0],0.)

    def test_prior_score_window_and_warmup(self):
        a=Book();b=Book();self.assertEqual(scores(a,b)['beta_after_cap'],.15)
        for i in range(30):
            a.rows.append(dict(net_return=.001+(-1)**i*.0001,gross_return=.001,turnover=.01))
            b.rows.append(dict(net_return=-.001+(-1)**i*.0001,gross_return=-.001,turnover=.01))
        old=scores(a,b);self.assertLess(old['beta_after_cap'],.15)
        for row in a.rows[:10]:row['net_return']=999
        self.assertEqual(scores(a,b),old)
        b.rows[-1]['net_return']=.2;self.assertNotEqual(scores(a,b)['score_gap'],old['score_gap'])

    def test_future_quote_rejected(self):
        f,t,_=fixture();cut=f.index[40];clock=t.loc[cut].copy();validate_clock(clock,cut)
        clock['quote_session']=cut
        with self.assertRaises(ValueError):validate_clock(clock,cut)
        clock=t.loc[cut].copy();clock['available_at_assumed']=clock['decision_time']+pd.Timedelta(seconds=1)
        with self.assertRaises(ValueError):validate_clock(clock,cut)

    def test_all_plans_before_future_close_and_no_legacy_log_inputs(self):
        f,t,fold=fixture();changed=f.copy();changed.attrs=f.attrs.copy()
        changed.loc[f.index[60]:,'Close_SPY']*=2;changed.loc[f.index[60]:,'signal']=99
        with patch('training.repair.options_evidence.load_log',side_effect=AssertionError('Legacy log read')):
            a=rollout(f,t,fold,11,agents);b=rollout(changed,t,fold,11,agents)
        for model in a:
            np.testing.assert_array_equal(a[model].next_value.iloc[:30],b[model].next_value.iloc[:30])
            for col in ['decision_account','target_weights']:
                np.testing.assert_array_equal(np.stack(a[model][col].iloc[:31]),np.stack(b[model][col].iloc[:31]))
            if model in EXPERTS:np.testing.assert_array_equal(a[model].action_index.iloc[:31],b[model].action_index.iloc[:31])
            else:
                for col in ['beta','q_base','q_opt','score_gap']:
                    np.testing.assert_array_equal(a[model][col].iloc[:31],b[model][col].iloc[:31])

    def test_reproducible_private_state_lag_smoothing_and_terminal(self):
        f,t,fold=fixture();a=rollout(f,t,fold,44,agents);b=rollout(f,t,fold,44,agents)
        for m,x in a.items():
            pd.testing.assert_frame_equal(x,b[m],check_exact=True)
            target=np.stack(x.target_weights);previous=np.stack(x.previous_weights)
            self.assertLessEqual(np.max(abs(target-previous)),.05+1e-12)
            self.assertTrue((target.sum(axis=1)<=.7+1e-12).all())
            self.assertTrue((x.cash_after>=0).all())
            self.assertTrue(np.max(abs(x.cashflow_residual))<1e-8)
            self.assertTrue(np.max(abs(x.equity_residual))<1e-8)
            self.assertEqual(x.cost_dollars.iloc[-1],0.)
            if m in EXPERTS:
                account=np.stack(x.decision_account)
                np.testing.assert_allclose(account[:,1:],previous,atol=3e-8,rtol=1e-7)
            else:
                self.assertEqual(x.score_history_count.tolist(),list(range(len(x))))
                self.assertTrue((pd.to_datetime(x.score_history_end.iloc[1:]).to_numpy()<=pd.to_datetime(x.decision_cutoff.iloc[1:]).to_numpy()).all())
                if m in ['MetaCap0.15','PositiveEvidence15']:self.assertTrue(x.beta.between(0,.15).all())

if __name__=='__main__':unittest.main()
