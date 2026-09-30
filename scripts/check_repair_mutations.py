"""In-memory fault injection: historical files and training source stay unchanged."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
import numpy as np
import tests.repair.test_protocol as checks
import training.v1.environment as envmod
from training.v1.local_data import sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    original_fit=checks.FoldScaler.fit
    def full_fit(self,features,start,end,**kw):
        return original_fit(self,features,features.index[0],features.index[-1],**kw)
    original_features=checks.technical_features
    original_align=checks.align_events
    original_builder=checks.build_options
    def chunk_bug(*a,**kw):
        out=original_builder(*a,**kw)
        out['P_IV_mean']=out.P_IV_sum # chunk size=1: historical sum of per-chunk means
        return out
    def dependency_bug(*a,**kw):
        out=original_builder(*a,**kw)
        out['available_at']=out.source_available_at
        return out
    original_beta=checks.options_beta
    original_transition=envmod.transition
    original_obs=checks.CausalPortfolioEnv._get_obs
    def shifted_obs(self):
        out=original_obs(self);out[-1,:-4]=out[-2,:-4];return out
    mutants=[
      ('fit_train_plus_future',patch.object(checks.FoldScaler,'fit',full_fit),checks.RepairedDataTests,'test_train_only_scaler_future_mutation'),
      ('future_backfill',patch.object(checks,'technical_features',lambda bars:original_features(bars).bfill()),checks.RepairedDataTests,'test_no_backfill_and_feature_prefix'),
      ('release_backfill',patch.object(checks,'align_events',lambda *a,**kw:original_align(*a,**kw).bfill()),checks.RepairedDataTests,'test_asof_actual_availability_stale_and_missing'),
      ('chunk_mean_sum',patch.object(checks,'build_options',chunk_bug),checks.RepairedDataTests,'test_builder_chunk_invariance_and_true_count_weighted_mean'),
      ('ignore_late_rolling_dependency',patch.object(checks,'build_options',dependency_bug),checks.RepairedDataTests,'test_late_or_missing_dependency_blocks_rolling_panel'),
      ('accept_duplicate_calendar',patch.object(checks,'validate_index',lambda x:x),checks.RepairedDataTests,'test_duplicate_and_unordered_calendar'),
      ('outer_cap_point40',patch.object(checks,'options_beta',lambda *a: min(.4,original_beta(*a)+.25)),checks.RepairedModelTests,'test_beta_warmup_cap_and_future_mutation'),
      ('new_target_earns_prior_interval',patch.object(envmod,'transition',lambda value,held,target,returns,fee:original_transition(value,target,target,returns,fee)),checks.RepairedModelTests,'test_no_extra_feature_shift_and_execution_order'),
      ('unjustified_extra_shift',patch.object(checks.CausalPortfolioEnv,'_get_obs',shifted_obs),checks.RepairedModelTests,'test_no_extra_feature_shift_and_execution_order'),
    ]
    records=[]
    for name,mutation,case,test in mutants:
        stream=io.StringIO()
        with mutation:
            result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.TestSuite([case(test)]))
        file=args.output/(name+'.txt');file.write_text(stream.getvalue(),encoding='utf-8')
        records.append(dict(mutation=name,test=case.__name__+'.'+test,detected=len(result.failures)==1 and not result.errors,
                            assertion_failures=len(result.failures),errors=len(result.errors),log_sha256=sha256(file)))
    receipt=dict(scope='IN_MEMORY_SOFTWARE_FAULT_INJECTION_NOT_RESEARCH_RESULTS',
      git_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),script_sha256=sha256(__file__),
      mutations=records,all_detected=all(x['detected'] for x in records))
    (args.output/'MUTATION_RECEIPT.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))
    if not receipt['all_detected']:raise SystemExit(1)


if __name__=='__main__':main()
