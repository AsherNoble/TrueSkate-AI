"""Approved free local head4 repair; preserves other candidates and original labels."""
import argparse
import json
from pathlib import Path
from trueskate_ai.model2.scene.local_repair import fit_local_repair


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--anchor-id',default='workshop-attempt-003-plan-00004')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--max-seconds',type=float,default=1800)
    args=p.parse_args()
    result=fit_local_repair(args.dataset,args.checkpoint,args.out,anchor_id=args.anchor_id,epochs=args.epochs,max_seconds=args.max_seconds)
    print(json.dumps({k:v for k,v in result.items() if k!='invalid'}),flush=True)
    return 0 if result['admitted'] else 2


if __name__=='__main__':raise SystemExit(main())
