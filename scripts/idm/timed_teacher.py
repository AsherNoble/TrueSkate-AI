"""Train, validate or apply the versioned three-contact Pico inverse model."""
import argparse
import json
from pathlib import Path
import sys

from trueskate_ai.excluded_footage import why_excluded
from trueskate_ai.idm.timed_dataset import excluded_recordings,combine_bundles,compact_bundle,load_bundle,pack,refuse_excluded,FRAME_TRANSFORMS,LEGACY_FRAME_TRANSFORM
from trueskate_ai.idm.timed_training import bundle_preflight, evaluate, export_video, file_hash, load_model, train


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    check=sub.add_parser("check")
    check.add_argument("manifest",type=Path)
    check.add_argument("--width",type=int,default=12)
    check.add_argument("--require-trainable",action="store_true",help="require admitted train and validation contacts")
    package=sub.add_parser("pack")
    package.add_argument("--sources",required=True,type=Path)
    package.add_argument("--out",required=True,type=Path)
    package.add_argument("--selected-only",action="store_true",help="pack RGB only for admitted intervals; retain full verified native PTS")
    package.add_argument("--frame-transform",choices=FRAME_TRANSFORMS,default=LEGACY_FRAME_TRANSFORM)
    compact=sub.add_parser("compact",help="copy only already-admitted episodes to a training-only bundle")
    compact.add_argument("manifest",type=Path)
    compact.add_argument("--out",required=True,type=Path)
    combine=sub.add_parser("combine",help="join one-recording admitted bundles into one bundle")
    combine.add_argument("manifests",type=Path,nargs="+")
    combine.add_argument("--out",required=True,type=Path)
    fit=sub.add_parser("train")
    fit.add_argument("manifest",type=Path)
    fit.add_argument("--out",type=Path,required=True)
    fit.add_argument("--width",type=int,default=24)
    fit.add_argument("--epochs",type=int,required=True)
    fit.add_argument("--device",default="cpu")
    fit.add_argument("--resume",action="store_true")
    fit.add_argument("--unique-windows",action="store_true",help="rotate disjoint native loss windows each epoch")
    val=sub.add_parser("validate")
    val.add_argument("manifest",type=Path)
    val.add_argument("--checkpoint",required=True,type=Path)
    val.add_argument("--device",default="cpu")
    val.add_argument("--ignore-fingers",action="store_true",
                     help="any finger counts and excluded recordings are left out, as the video network is always scored")
    test=sub.add_parser("test-once",help="score the validation-selected checkpoint on this bundle's fresh test split")
    test.add_argument("manifest",type=Path)
    test.add_argument("--checkpoint",required=True,type=Path)
    test.add_argument("--device",default="cpu")
    export=sub.add_parser("export")
    export.add_argument("--recordings",required=True,type=Path,help="policy recording manifest")
    export.add_argument("--checkpoint",required=True,type=Path)
    export.add_argument("--out",required=True,type=Path)
    export.add_argument("--device",default="cpu")
    args=p.parse_args(argv)
    if args.action=="pack":
        print(json.dumps({"bundle":pack(args.sources,args.out,selected_only=args.selected_only,frame_transform=args.frame_transform)}))
    elif args.action=="combine":
        print(json.dumps(combine_bundles(args.manifests,args.out,exclude=excluded_recordings()),indent=2))
    elif args.action=="compact":
        print(json.dumps(compact_bundle(args.manifest,args.out),indent=2))
    elif args.action=="train":
        train(args.manifest,args.out,epochs=args.epochs,width=args.width,device=args.device,resume=args.resume,unique_windows=args.unique_windows)
    elif args.action=="check":
        if args.require_trainable:
            refuse_excluded(args.manifest)
        result=bundle_preflight(args.manifest,width=args.width)
        if args.require_trainable and not result["trainable"]:
            raise ValueError("qualified training and validation contacts required")
        print(json.dumps(result,indent=2))
    elif args.action in ("validate","test-once"):
        identity,records=load_bundle(args.manifest)
        model,config=load_model(args.checkpoint,args.device)
        split="test" if args.action=="test-once" else "validation"
        if split=="test":
            if args.checkpoint.name!="best.pt" or config["config"]["bundle"]!=identity:
                raise ValueError("test requires this bundle's validation-selected best.pt")
            with (args.manifest.parent/"timed-test-exposure.json").open("x") as handle:
                json.dump(dict(bundle=identity,checkpoint=file_hash(args.checkpoint)),handle)
        result=evaluate(model,records,split,args.device,ignore_fingers=getattr(args,"ignore_fingers",False))
        if split=="test":
            (args.manifest.parent/"timed-test-results.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))
    else:
        data=json.loads(args.recordings.read_text())
        args.out.mkdir(parents=True,exist_ok=False)
        excluded={r["id"] for r in data.get("excluded",[])}
        paths={}
        for record in data["recordings"]:
            name=record["id"]
            if name in excluded:
                continue
            reason=why_excluded(record["video"])
            if reason:
                print(f"skipped {name}: {reason}",file=sys.stderr)
                continue
            if Path(name).name!=name or name in paths:
                raise ValueError("invalid or duplicate source recording ID")
            result=export_video(args.checkpoint,record["video"],args.device)
            dest=args.out/f"{name}.timed-contacts.json"
            dest.write_text(json.dumps(result,allow_nan=False))
            paths[name]=str(dest.resolve())
        raw=args.out/"raw.json"
        raw.write_text(json.dumps(dict(schema="pico-timed-expert-export-v1",checkpoint=file_hash(args.checkpoint),
                                       gesture_files=paths),indent=2))
        print(raw)


if __name__=="__main__":
    main()
