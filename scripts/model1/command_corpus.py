"""Plan whole sessions, quote measured capacity, and index the balanced corpus."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))


def main():
    from trueskate_ai.model1.trick.campaign import sessions,freeze_campaign,Benchmark,size_corpus
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    plan=sub.add_parser('plan');plan.add_argument('--total',type=int,required=True)
    plan.add_argument('--settings-note',required=True);plan.add_argument('--out',type=Path,required=True)
    quote=sub.add_parser('size');quote.add_argument('--benchmark',type=Path,required=True)
    quote.add_argument('--usable-clips-per-phone-s',type=float,required=True)
    quote.add_argument('--remaining-phone-seconds',type=float,nargs=2,required=True)
    quote.add_argument('--remaining-main-usd',type=float,default=15)
    freeze=sub.add_parser('freeze')
    for name in ('corpus','assignment','out'):freeze.add_argument('--'+name,type=Path,required=True)
    extend=sub.add_parser('extend')
    for name in ('corpus','assignment','previous','out'):extend.add_argument('--'+name,type=Path,required=True)
    extend.add_argument('--park',required=True)
    args=p.parse_args()
    if args.mode=='plan':
        result=dict(total=args.total,created_epoch_s=time.time(),settings_note=args.settings_note,
            experiment='M1-COMMAND-RECOVERY-20261027',sessions=[dict(s,root=s['session'],first_run=2000000+i*10001)
                for i,s in enumerate(sessions(args.total))])
        with args.out.open('x') as stream:json.dump(result,stream,indent=2)
        print(json.dumps(dict(total=args.total,sessions=len(result['sessions']))))
    elif args.mode=='size':
        raw=json.loads(args.benchmark.read_text())
        print(json.dumps(size_corpus(Benchmark(**{k:raw[k] for k in Benchmark.__dataclass_fields__}),
            usable_clips_per_phone_s=args.usable_clips_per_phone_s,
            remaining_phone_s=args.remaining_phone_seconds,remaining_main_usd=args.remaining_main_usd),indent=2))
    elif args.mode=='extend':
        from trueskate_ai.model1.trick.campaign import extend_campaign
        result=extend_campaign(args.corpus,args.assignment,args.previous,args.out,park=args.park)
        print(json.dumps(dict(sha256=result['sha256'],counts=result['counts'],parks=result['parks'])))
    else:
        result=freeze_campaign(args.corpus,args.assignment,args.out)
        print(json.dumps(dict(sha256=result['sha256'],counts=result['counts'])))


if __name__=='__main__':main()
