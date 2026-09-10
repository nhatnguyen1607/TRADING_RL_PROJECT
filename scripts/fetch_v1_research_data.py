"""Fetch only explicitly approved sources; no provider fallback, no model execution."""
import argparse
from training.v1.acquisition import SYMBOLS,fetch,collect_receipts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['start','end','output']:p.add_argument('--'+name,required=True)
    p.add_argument('--source',choices=[*SYMBOLS,'all'],required=True)
    p.add_argument('--symbols',nargs='+')
    p.add_argument('--receipts',required=True)
    args=p.parse_args()
    failed=False
    for source in SYMBOLS if args.source=='all' else [args.source]:
        for symbol in args.symbols or SYMBOLS[source]:
            row=fetch(source,symbol,args.start,args.end,args.output)
            print(source,symbol,row['status'],row.get('error',''),flush=True)
            if row['status']=='FAILED':
                failed=True
                if source=='yahoo':break
    collect_receipts(args.output,args.receipts)
    if failed:raise SystemExit(1)


if __name__=='__main__':main()
