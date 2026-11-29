"""Opt-in endpoint teacher comparison; writes only a new campaign output/cache.

Never changes existing labels, reviews, splits, bad verdicts or policy checkpoints.
Distances compare teachers, not either model against touch ground truth.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy',type=Path,required=True)
    p.add_argument('--endpoint-teacher',type=Path,required=True)
    p.add_argument('--sources',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--diagnostic-candidate',action='store_true',help='Compare an unadopted candidate without approving it as a Model 2 teacher')
    args=p.parse_args()
    from trueskate_ai.model2.scene.labelling import load_model1,InferenceCache,decode_recording
    from trueskate_ai.model1.trick.decoder import match
    args.out.mkdir(parents=True,exist_ok=False)
    old=load_model1(args.legacy,args.device)
    if args.diagnostic_candidate:
        from trueskate_ai.model1.trick.training import load_model
        from trueskate_ai.model1.curved.capture import file_sha256
        from trueskate_ai.model2.scene.labelling import LoadedModel
        model=load_model(args.endpoint_teacher,device=args.device)
        if model.endpoints is not True:raise ValueError('endpoint candidate architecture required')
        new=LoadedModel(model,args.endpoint_teacher.resolve(),file_sha256(args.endpoint_teacher),args.device)
    else:
        new=load_model1(args.endpoint_teacher,args.device,endpoint=True)
    cache=InferenceCache(args.out/'teacher-cache');rows=[]
    for source in args.sources:
        old_signals=cache.infer(source,old);new_signals=cache.infer(source,new)
        if not {'down_xy','up_xy'}<=new_signals.keys():raise ValueError('endpoint signals lost in inference/cache')
        a,b=decode_recording(old_signals),decode_recording(new_signals)
        paired=[]
        for before,after in match(b,a).items():
            if 'points' not in a[before] or 'points' not in b[after]:continue
            x,y=np.asarray(a[before]['points']),np.asarray(b[after]['points'])
            paired.append(dict(old=before,new=after,start_distance=float(np.linalg.norm(x[0]-y[0])),
                               end_distance=float(np.linalg.norm(x[-1]-y[-1]))))
        row=dict(source=str(source.resolve()),legacy_identity=old.checkpoint_identity,
                 endpoint_identity=new.checkpoint_identity,old_count=len(a),new_count=len(b),
                 matched_teacher_distances=paired,old_gestures=a,new_gestures=b)
        rows.append(row)
        print(json.dumps(dict(source=source.name,old_count=len(a),new_count=len(b),matched=len(paired))),flush=True)
    (args.out/'comparison.json').write_text(json.dumps(dict(
        interpretation='Model-to-model comparison; no touch ground truth or automatic label replacement',
        diagnostic_candidate=args.diagnostic_candidate,sources=rows),indent=2))


if __name__=='__main__':main()
