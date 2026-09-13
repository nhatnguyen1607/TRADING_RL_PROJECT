"""Execution safeguards on synthetic evidence; no research fits."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from training.v1.gen2_execution import select_validation, SEEDS, existing, evaluate
from training.v1.gen2_reporting import success_gate, diagnostic_rows
from training.v1.statistics import METRICS
from training.v1.environment import CausalPortfolioEnv
from training.v1.accounting import ledger_frame
from .helpers import frame


def validation(sharpe=1.,turnover=.1,cost=10.,dd=-.1):
    return [dict(seed=s,sharpe=sharpe,turnover=turnover,transaction_cost=cost,max_drawdown=dd) for s in SEEDS]


class Gen2ExecutionTests(unittest.TestCase):
    def test_git_blob_uses_repository_path_separator(self):
        from training.v1.gen2_execution import git_blob, PREREG
        with patch('training.v1.gen2_execution.git',return_value='hash') as command:
            self.assertEqual(git_blob('HEAD',PREREG),'hash')
            command.assert_called_once_with('rev-parse','HEAD:docs/research/GEN2_DQN_PREREGISTRATION.md')

    def test_selection_both_one_neither_and_tie(self):
        control=validation()
        cases=[(validation(1.1,.09,9),validation(1.2,.09,9),'B',True),
               (validation(1.1,.09,9),validation(1.11,.09,9),'A',True),
               (validation(1.1,.09,9),validation(1.12,.09,9),'A',True),
               (validation(.8,.09,9),validation(1.1,.09,9),'B',True),
               (validation(1.1,.09,9),validation(1.2,.1,9),'A',True),
               (validation(.8,.11,11),validation(.81,.11,11),'A',False),
               (validation(.8,.11,11),validation(.9,.11,11),'B',False)]
        for a,b,chosen,feasible in cases:
            r=select_validation(dict(A=a,B=b),control)
            self.assertEqual(r['selected_candidate'],chosen);self.assertEqual(r['overall_success_eligible'],feasible)
            self.assertGreater(r['selected_lambda'],0);self.assertFalse(r['control_eligible'])
            if not feasible:
                self.assertEqual(r['FOLD_SELECTION_STATUS'],'NO_FEASIBLE_GEN2_CANDIDATE')
                self.assertEqual(r['SELECTION_PURPOSE'],'DIAGNOSTIC_ONLY')

    def test_strict_feasibility_and_incomplete_or_extra_candidate_rejected(self):
        control=validation();a=validation(1.1,.09,9);b=validation(1.1,.09,9)
        for field,value in [('sharpe',1.),('turnover',.1),('transaction_cost',10.),('max_drawdown',-.111)]:
            bad=copy.deepcopy(a)
            for r in bad:r[field]=value
            self.assertFalse(select_validation(dict(A=bad,B=b),control)['candidates']['A']['feasible'])
        for bad in [a[:-1],a+[a[0]],validation(float('nan'))]:
            with self.assertRaises(ValueError):select_validation(dict(A=bad,B=b),control)
        with self.assertRaises(ValueError):select_validation(dict(A=a,B=b,CONTROL=control),control)

    def test_diagnostic_fold_disqualifies_both_gates(self):
        def records(sharpe,turn,cost):
            return pd.DataFrame([dict({x:0. for x in METRICS},fold=k,seed=s,sharpe=sharpe,turnover=turn,
                transaction_cost=cost,max_drawdown=-.1) for k in range(5) for s in SEEDS])
        a,b=records(2.,.05,5.),records(1.,.1,10.)
        self.assertTrue(success_gate(a,b,validation_feasible=True)['passed'])
        self.assertFalse(success_gate(a,b,validation_feasible=False)['passed'])
        self.assertFalse(success_gate(a,b,validation_feasible=False,ensemble=True,expert_pass=False)['passed'])
        a.loc[a.fold==2,'max_drawdown']=-.13
        self.assertFalse(success_gate(a,b,validation_feasible=True)['criteria']['per_fold_drawdown'])

    def test_unfinished_attempt_never_silently_retrains(self):
        with tempfile.TemporaryDirectory() as tmp,patch('training.v1.gen2_execution.ROOT',Path(tmp)):
            p=Path(tmp)/'key'/'run';p.mkdir(parents=True);(p/'run.json').write_text('{}')
            with self.assertRaises(RuntimeError):existing('key')

    def test_outer_evaluation_requires_frozen_eligible_choice(self):
        with patch('training.v1.gen2_execution.frozen_manifest',return_value={'folds':[{}]}),patch('training.v1.gen2_execution.read',return_value={'selected_candidate':'B'}):
            with self.assertRaises(ValueError):evaluate(0,'A',42,'test')
            with self.assertRaises(ValueError):evaluate(0,'A',42,'2025')

    def test_synthetic_checkpoint_validation_test_and_fixed_ensemble(self):
        # Exercise the real execution/artifact path with an untrained synthetic
        # network; never call the research learner or read the research dataset.
        from contextlib import ExitStack
        from training.v1 import gen2_execution as x
        from training.v1.data import FoldScaler
        from training.v1.registry import RunRegistry, canonical_json
        from training.v1.experts import ExpertConfig
        from dataclasses import asdict
        from agents.dqn_agent import DQNAgent
        from training.v1.local_data import sha256, write_once
        panel=frame();f=dict(fold_id=0,train_start=str(panel.index[0].date()),train_end=str(panel.index[60].date()),
            validation_start=str(panel.index[61].date()),validation_end=str(panel.index[75].date()),
            test_start=str(panel.index[76].date()),test_end=str(panel.index[90].date()))
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)/'gen2';root.mkdir();manifest=root/'EXPERIMENT_MANIFEST.json';manifest.write_text('{}')
            stack.enter_context(patch.object(x,'ROOT',root));stack.enter_context(patch.object(x,'MANIFEST',manifest))
            stack.enter_context(patch('training.v1.gen2_dqn.ROOT',root))
            stack.enter_context(patch('training.v1.registry.subprocess.check_output',side_effect=lambda cmd,**kw: '' if 'status' in cmd else 'f'*40))
            source=RunRegistry(Path(tmp)/'source',model='DQN',config={'synthetic':True},fold=f,seed=42,dataset_manifest_hash='a'*64)
            snapshot=FoldScaler().fit(panel[['signal']],panel.index[0],panel.index[60],fold=0,run_id=source.run_id).snapshot()
            source.write_json('scaler.json',snapshot);source.complete()
            m=dict(folds=[f],expert_sources={'0_DQN_42':x.source_receipt(source.path)},sources={},
                expert_config=asdict(ExpertConfig(episodes=100)),preregistration_hash='b'*64,design_hash='c'*64,
                dataset_manifest_hash='a'*64,features=['signal'],git_sha='f'*40)
            stack.enter_context(patch.object(x,'frozen_manifest',return_value=m))
            stack.enter_context(patch.object(x,'inputs',return_value=(panel,[f],{})))
            stack.enter_context(patch.object(x,'expert_features',return_value=['signal']))
            def fake_fit(env,*args,**kw):
                agent=DQNAgent(state_dim=env.observation_space.shape,action_dim=8,encoder_type='gru')
                agent.v1_provenance={'synthetic':True}
                return agent,[],[]
            learner=stack.enter_context(patch.object(x,'fit_dqn',side_effect=fake_fit))
            fit=x.train(0,'A',42);self.assertEqual(x.train(0,'A',42),fit);self.assertEqual(learner.call_count,1)
            valid=x.evaluate(0,'A',42,'validation');self.assertEqual(RunRegistry.verify(valid)['status'],'COMPLETE')
            write_once(x.selection_path(0),canonical_json(dict(selected_candidate='A',manifest_hash=sha256(manifest))))
            test=x.evaluate(0,'A',42,'test')
            ac=RunRegistry(Path(tmp)/'ac',model='AC',config={'synthetic':True},fold=f,seed=42,dataset_manifest_hash='a'*64)
            log=pd.read_csv(Path(test)/'trades.csv',float_precision='round_trip');log['expert_name']='AC'
            ac.write_csv('trades.csv',log);ac.complete();m['sources']['0_test_AC_42']=x.source_receipt(ac.path)
            result=x.ensemble(0,'A',42)
            output=x.load_log(result)
            self.assertTrue((output.bounded_alpha==.5).all())
            self.assertEqual(RunRegistry.verify(result)['status'],'COMPLETE')

    def test_saved_action_diagnostics(self):
        f=frame();e=CausalPortfolioEnv(f,score_start=f.index[40],score_end=f.index[55])
        for i in range(16):
            if not e.done:e.step(i%8)
        log=ledger_frame(e.rows)
        # Same parser as production, normalise array-valued CSV fields.
        import json
        for col in ('target_weights','previous_weights','executed_weights'):
            log[col]=log[col].map(lambda x:json.loads(x) if isinstance(x,str) else x)
        rows=diagnostic_rows(log,'DQN_V2',0,42,.0005)
        self.assertEqual(len(rows),len(log));self.assertEqual({r['action'] for r in rows},set(range(8)))
        self.assertTrue(all(r['inference_reward_contribution']==0 for r in rows))
        self.assertEqual(rows[-1]['P'],0.)


if __name__=='__main__':unittest.main()
