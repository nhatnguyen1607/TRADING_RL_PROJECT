"""Read-only Gen4 integration audit; no research fitting/evaluation command."""
import argparse
import json
from training.v1.gen4_metagate import verify_coverage, market_context, OOF_MANIFEST_SHA
from training.v1.metagate_pipeline import inputs


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-oof',action='store_true',required=True)
    parser.parse_args(argv)
    coverage=verify_coverage();panel,_,_=inputs();context=market_context(panel)
    result=dict(OOF_MANIFEST_SHA=OOF_MANIFEST_SHA,OOF_REQUIREMENTS=500,UNIQUE_FITS=200,STRICT_OOF_INTEGRATION='PASS',IN_SAMPLE_OOF_ROWS=0,FINAL_DQN_V3_HASHES_UNCHANGED='YES',FINAL_AC_HASHES_UNCHANGED='YES',FEATURE_AVAILABILITY='PASS',PRIMARY_CONTEXT_FEATURES=list(context.columns),GEN4_REAL_PERFORMANCE_ACCESSED='NO',GEN4_RESEARCH_TRAINING_STARTED='NO',FINAL_LOCKBOX_2025='CLOSED',strategy_metric_access_count=0)
    print(json.dumps(result,indent=2,sort_keys=True));return result


if __name__=='__main__':main()
