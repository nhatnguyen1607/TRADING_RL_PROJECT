"""Execution-only Gen4 tests. All fitting/report fixtures are synthetic."""
import copy
import io
import tempfile
import unittest
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import pandas as pd
import torch
from training.v1 import gen4_execution as ex
from training.v1 import gen4_metagate as g
from training.v1 import gen4_research_report as rr
from training.v1.registry import RunRegistry,canonical_json
from . import test_gen4_metagate as gate_fixtures


def fakegit(args,**kwargs):return 'c'*40+'\n' if args[1:]==['rev-parse','HEAD'] else ''


class ExecutionTests(unittest.TestCase):
    def fixture(self):
        b,f=gate_fixtures.ResidualTests().block();f=dict(f,validation_end=f['train_end'],test_start='2011-01-03',test_end='2011-12-30')
        m=dict(git_sha='c'*40,seeds=list(ex.o.SEEDS),folds=[dict(f,fold_id=k) for k in range(5)],OOF_manifest_sha=g.OOF_MANIFEST_SHA,dataset_manifest_hash='a'*64,final_experts={f'{k}_{seed}':dict(AC={'path':'AC','checkpoint_hash':'a'*64},DQN_V3={'path':'DQN','checkpoint_hash':'b'*64}) for k in range(5) for seed in ex.o.SEEDS})
        return b,f,m

    def test_registry_namespace_isolated(self):
        self.assertNotEqual(ex.ROOT,ex.o.ROOT);self.assertEqual(ex._registry['ROOT'],ex.ROOT)
        self.assertIs(ex.o.begin.__globals__['ROOT'],ex.o.ROOT)
        with self.assertRaises(ValueError):ex._registry['isolated'](ex.o.ROOT/'new')

    def test_key_includes_seed_fold_and_final_identity(self):
        _,_,m=self.fixture()
        with patch.object(ex,'MANIFEST',Path(__file__)):
            a=ex.fit_key(0,42,m);self.assertNotEqual(a,ex.fit_key(1,42,m));self.assertNotEqual(a,ex.fit_key(0,7,m))
            n=copy.deepcopy(m);n['final_experts']['0_42']['DQN_V3']['checkpoint_hash']='d'*64;self.assertNotEqual(a,ex.fit_key(0,42,n))

    def test_key_includes_training_manifest(self):
        _,_,m=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'manifest';p.write_text('a')
            with patch.object(ex,'MANIFEST',p):
                a=ex.fit_key(0,42,m);p.write_text('b');self.assertNotEqual(a,ex.fit_key(0,42,m))

    def test_unknown_seed_rejected(self):
        _,_,m=self.fixture()
        with self.assertRaises(ValueError):ex.identity(0,999,m)

    def test_all50_required_before_evaluation(self):
        _,_,m=self.fixture()
        with patch.object(ex,'fit_path',return_value=None),self.assertRaises(ValueError):ex.require_fits(m)

    def test_progress_observer_does_not_change_optimization(self):
        b,f,m=self.fixture();torch.set_num_threads(1)
        a,sa,ha=g.fit_gate([b],f,42,synthetic=True)
        class Sink:
            def __init__(self):self.rows=[]
            def write_json(self,name,value):self.rows.append((name,value))
        sink=Sink()
        with patch('sys.stdout',new=io.StringIO()),ex.operational_progress(0,42,sink):z,sz,hz=g.fit_gate([b],f,42,synthetic=True)
        self.assertEqual(ha,hz);self.assertEqual(len(sink.rows),1);self.assertEqual(sink.rows[0][1]['epoch'],1)
        for name,value in a.state_dict().items():self.assertTrue(torch.equal(value,z.state_dict()[name]))

    def test_synthetic_training_checkpoint_and_complete_reuse(self):
        b,f,m=self.fixture();original=g.fit_gate
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);manifest=root/'manifest';manifest.write_text('synthetic')
            patches=[patch.object(ex,'ROOT',root),patch.dict(ex._registry,ROOT=root),patch.object(ex,'MANIFEST',manifest),patch.object(ex,'frozen',return_value=m),patch.object(ex,'coverage_reference',return_value=object()),patch.object(g,'assemble_oof',return_value=[b]),patch.object(g,'fit_gate',side_effect=lambda blocks,fold,seed,coverage:original(blocks,fold,seed,synthetic=True)),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit),patch('sys.stdout',new=io.StringIO())]
            for p in patches:stack.enter_context(p)
            path=Path(ex.train(0,42));h=ex.sha256(path/'gate.pt');self.assertEqual(RunRegistry.verify(path)['status'],'COMPLETE')
            self.assertEqual(ex.train(0,42),str(path));self.assertEqual(ex.sha256(path/'gate.pt'),h)
            ck=torch.load(path/'gate.pt',weights_only=True);self.assertEqual(ck['expert_seed'],42)
            self.assertTrue((path/ex.STEP_RECEIPT).exists());self.assertEqual(len(ex.read(path/'history.json')),20)
            self.assertEqual(g.ContextScaler.load(path/'scaler.json').snapshot['feature_names'],list(g.FEATURES))

    def test_interrupted_gate_preserved_identical_retry(self):
        _,f,m=self.fixture();cfg={'gate':'synthetic'}
        with tempfile.TemporaryDirectory() as tmp,patch.dict(ex._registry,ROOT=Path(tmp)),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit):
            path=Path(tmp)/'key';_,old=ex.begin(path,'GEN4_GATE',cfg,f,42,m);old.write_json('epoch.json',{'epoch':1})
            with patch.object(ex.o.prior,'alive',return_value=False):_,new=ex.begin(path,'GEN4_GATE',cfg,f,42,m)
            self.assertEqual(RunRegistry.verify(old.path)['status'],'FAILED');self.assertNotEqual(old.path,new.path);self.assertTrue((old.path/'epoch.json').exists())
            self.assertEqual(ex.read(new.path/'replacement.json')['RETRAINS_DUE_TO_PERFORMANCE'],0)

    def test_live_duplicate_creator_blocked(self):
        _,f,m=self.fixture()
        with tempfile.TemporaryDirectory() as tmp,patch.dict(ex._registry,ROOT=Path(tmp)),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit):
            path=Path(tmp)/'key';ex.begin(path,'GEN4_GATE',{'a':1},f,42,m)
            with self.assertRaises(RuntimeError):ex.begin(path,'GEN4_GATE',{'a':1},f,42,m)

    def test_worker_rejects_expert_training_and_lockbox(self):
        from scripts.run_gen4_research import worker
        for kind in ('expert','lockbox','train_AC'):
            with self.assertRaises(ValueError):worker((kind,0,42))

    def test_runner_rejects_lockbox_option(self):
        from scripts.run_gen4_research import main
        with patch('sys.stderr',new=io.StringIO()),self.assertRaises(SystemExit):main(['--stage','run','--allow-lockbox'])

    def test_report_refuses_before_all_fits(self):
        _,_,m=self.fixture()
        with patch.object(ex,'frozen',return_value=m),patch.object(ex,'require_fits',side_effect=ValueError('missing')):
            with self.assertRaises(ValueError):rr.build('unused')

    def test_reproducibility_mismatch_blocks_candidate_lock(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(ex,'ROOT',Path(tmp)):
            for name,value in [('report_v1',{'file':'a'}),('report_v1_repeat',{'file':'b'})]:
                p=Path(tmp)/name;p.mkdir();(p/'REPORT_HASHES.json').write_text(canonical_json(value))
            with patch.object(rr,'build',return_value={'VERDICT':'GEN4_CANDIDATE_FOR_LOCKBOX'}),self.assertRaises(ValueError):rr.repeat_report()
            self.assertFalse((Path(tmp)/'FINAL_METHOD_CANDIDATE_LOCK.json').exists())

    def test_negative_result_cannot_create_candidate_lock(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(ex,'ROOT',Path(tmp)),patch.object(ex,'MANIFEST',Path(__file__)):
            for name in ('report_v1','report_v1_repeat'):
                p=Path(tmp)/name;p.mkdir();(p/'REPORT_HASHES.json').write_text(canonical_json({'file':'same'}))
            with patch.object(rr,'build',return_value={'VERDICT':'GEN4_NEGATIVE_RESULT'}):result=rr.repeat_report()
            self.assertEqual(result['VERDICT'],'GEN4_NEGATIVE_RESULT');self.assertFalse((Path(tmp)/'FINAL_METHOD_CANDIDATE_LOCK.json').exists());self.assertTrue((Path(tmp)/'REPORT_REPRODUCIBILITY.json').exists())

    def test_synthetic_evaluation_checkpoint_to_roundtrip_ledger(self):
        fixture=gate_fixtures.ResidualTests()
        env,ac,dqn,context,scaler,_=fixture.canonical()
        _,_,m=self.fixture();f=m['folds'][0]
        f.update(test_start=str(pd.Timestamp(ac.date.iloc[0]).date()),test_end=str(pd.Timestamp(ac.date.iloc[-1]).date()))
        m['sources']={'0_AC_42':{'path':'AC'},'0_DQN_V3_42':{'path':'DQN'}}
        original=g.evaluate
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);fit=root/'fit';fit.mkdir();manifest=root/'manifest';manifest.write_text('synthetic')
            torch.save(dict(state_dict=g.ResidualGate().state_dict(),training_manifest_sha=ex.sha256(manifest)),fit/'gate.pt');scaler.save(fit/'scaler.json')
            def load(path,*args):return (ac if str(path)=='AC' else dqn),str(path)
            def evaluate(env,ac,dqn,context,model,scaler,**kwargs):return original(env,ac,dqn,context,model,scaler,synthetic=True)
            patches=[patch.object(ex,'ROOT',root),patch.dict(ex._registry,ROOT=root),patch.object(ex,'MANIFEST',manifest),patch.object(ex,'frozen',return_value=m),patch.object(ex,'require_fits',return_value=[]),patch.object(ex,'fit_path',return_value=fit),patch.object(ex,'source_path',side_effect=lambda record:Path(record['path'])),patch.object(g,'load_final_stream',side_effect=load),patch.object(ex,'inputs',return_value=(pd.DataFrame(),[],{})),patch.object(ex,'expert_features',return_value=[]),patch.object(g,'market_context',return_value=context),patch.object(ex,'environment',side_effect=lambda *args:env()),patch.object(g,'evaluate',side_effect=evaluate),patch('training.v1.registry.subprocess.check_output',side_effect=fakegit)]
            for p in patches:stack.enter_context(p)
            path=Path(ex.evaluate(0,42));saved=rr.log_at(path)
            expected=original(env(),ac,dqn,context,g.ResidualGate(),scaler,synthetic=True)
            self.assertEqual(RunRegistry.verify(path)['status'],'COMPLETE')
            self.assertEqual(saved.net_return.tolist(),expected.net_return.tolist())
            self.assertTrue((saved.alpha_DQN==.5).all())
            self.assertEqual(ex.evaluate(0,42),str(path))

    def test_short_receipt_respects_windows_path_and_registry_guard(self):
        from training.v1.registry import RunRegistry
        with tempfile.TemporaryDirectory() as tmp:
            prefix=Path(tmp)
            runpath=prefix/('x'*(239-len(str(prefix))-1))
            runpath.mkdir()
            run=object.__new__(RunRegistry);run.path=runpath
            self.assertGreater(len(str(runpath/'FIRST_OPTIMIZER_STEP.json')),260)
            self.assertLess(len(str(runpath/ex.STEP_RECEIPT)),260)
            with patch('sys.stdout',new=io.StringIO()),ex.operational_progress(0,137,run):
                v=torch.nn.Parameter(torch.tensor(1.));opt=torch.optim.Adam([v]);v.square().backward();opt.step()
            self.assertEqual(ex.read(runpath/ex.STEP_RECEIPT)['epoch'],1)

    def test_execution_patch_lineage_preserves_semantic_checks(self):
        _,f,m=self.fixture();m['technical_code_lineage']=['b'*40,m['git_sha']]
        cfg={'frozen':True};meta=dict(model='GEN4_GATE',config=cfg,fold=f,seed=42,dataset_manifest_hash=m['dataset_manifest_hash'],git_sha='b'*40)
        ex.same_identity(meta,'GEN4_GATE',cfg,f,42,m)
        for change in ({'git_sha':'d'*40},{'seed':7},{'config':{'frozen':False}}):
            with self.assertRaises(ValueError):ex.same_identity(dict(meta,**change),'GEN4_GATE',cfg,f,42,m)

    def test_patch_receipt_cannot_override_method_or_manifest(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);manifest=root/'manifest.json';manifest.with_suffix('.sha256').write_text('manifest-hash')
            old='b'*40;new='c'*40
            files={name:'old-'+name for name in ex.PATCH_FILES};files['method.py']='immutable'
            m=dict(git_sha=old,frozen_files=files,runtime_versions={},OOF_manifest_sha='oof',OOF_receipt_sha='receipt',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)
            evidence=dict(reason='WINDOWS_MAX_PATH_PROGRESS_RECEIPT',training_manifest_sha='manifest-hash',original_code_sha=old,execution_code_sha=new,files={name:dict(original_sha256=files[name],patched_sha256='new-'+name) for name in ex.PATCH_FILES})
            hashes={str(manifest):'manifest-hash',str(ex.o.MANIFEST):'oof',str(ex.o.ROOT/'receipts/OOF_COVERAGE_COMPLETE.json'):'receipt','method.py':'immutable',**{name:'new-'+name for name in ex.PATCH_FILES}}
            def git(*args):return {('rev-parse','HEAD'):new,('rev-parse','HEAD^'):old,('status','--porcelain'):'',('branch','--show-current'):'research/adaptive-meta-upgrade-v1'}[args]
            for mock in (patch.object(ex,'ROOT',root),patch.object(ex,'MANIFEST',manifest),patch.object(ex,'read',side_effect=lambda p:m if Path(p)==manifest else evidence),patch.object(ex,'sha256',side_effect=lambda p:hashes.get(str(p),'patch-hash')),patch.object(ex.o.prior,'git',side_effect=git),patch.object(ex.o,'runtime_versions',return_value={})):stack.enter_context(mock)
            result=ex.frozen();self.assertEqual(result['git_sha'],new);self.assertEqual(m['git_sha'],old)
            evidence['files']['method.py']=dict(original_sha256='immutable',patched_sha256='changed')
            with self.assertRaisesRegex(ValueError,'scope'):ex.frozen()
            del evidence['files']['method.py'];hashes['method.py']='changed'
            with self.assertRaisesRegex(ValueError,'Frozen file'):ex.frozen()
            hashes['method.py']='immutable';hashes[str(manifest)]='changed'
            with self.assertRaisesRegex(ValueError,'manifest changed'):ex.frozen()

    def test_full_synthetic_report_build_and_repeat(self):
        fixture=gate_fixtures.ResidualTests()
        env,ac,dqn,context,scaler,_=fixture.canonical()
        log=g.evaluate(env(),ac,dqn,context,g.ResidualGate(),scaler,synthetic=True)
        log['date']=log.date.astype(str)
        _,_,m=self.fixture()
        for f in m['folds']:
            f.update(test_start=str(pd.Timestamp(log.date.iloc[0]).date()),test_end=str(pd.Timestamp(log.date.iloc[-1]).date()))
        m.update(secondary_comparators=['AC'],G1_note='synthetic',EVIDENCE_LABEL='SYNTHETIC_ONLY',sources={})
        for k in range(5):
            for seed in m['seeds']:
                for name in ('G0_V3','AC'):m['sources'][f'{k}_{name}_{seed}']={'path':'synthetic'}
            for name in rr.report.CLASSICAL:m['sources'][f'{k}_{name}_42']={'path':'synthetic'}
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);fit=root/'fit';fit.mkdir();(fit/'gate.pt').write_bytes(b'synthetic')
            (fit/'parameters.json').write_text(canonical_json(g.parameter_record(g.ResidualGate(),scaler)))
            (fit/'completion.json').write_text('{}');manifest=root/'manifest';manifest.write_text('synthetic')
            original=ex.read
            def read(path):return {'final_experts':[]} if Path(path)==ex.o.MANIFEST else original(path)
            from training.v1.statistics import paired_bootstrap
            def stats(left,right):return paired_bootstrap(left,right,block_length=20,samples=2,seed=42)
            patches=[patch.object(ex,'ROOT',root),patch.object(ex,'MANIFEST',manifest),patch.object(ex,'frozen',return_value=m),patch.object(ex,'require_fits',return_value=[]),patch.object(ex,'test_path',return_value=fit),patch.object(ex,'fit_path',return_value=fit),patch.object(ex,'source_path',return_value=fit),patch.object(ex,'read',side_effect=read),patch.object(ex.o,'check_final'),patch.object(rr,'log_at',side_effect=lambda path:log.copy()),patch.object(RunRegistry,'verify',return_value=dict(dataset_manifest_hash='a'*64,protocol_version='v1_causal',cost_mode='proportional')),patch.object(rr.report,'statistics',side_effect=stats),patch('sys.stdout',new=io.StringIO())]
            for p in patches:stack.enter_context(p)
            result=rr.repeat_report()
            self.assertEqual(result['GATE_FITS'],'50/50')
            self.assertEqual(result['VERDICT'],'GEN4_NEGATIVE_RESULT')
            self.assertEqual(len(pd.read_csv(root/'report_v1/coefficients.csv')),400)
            self.assertEqual(len(result['PRIMARY_PAIRED_CI95']),8)
            self.assertFalse((root/'FINAL_METHOD_CANDIDATE_LOCK.json').exists())
            self.assertEqual(ex.read(root/'REPORT_REPRODUCIBILITY.json')['status'],'PASS')


if __name__=='__main__':unittest.main()
