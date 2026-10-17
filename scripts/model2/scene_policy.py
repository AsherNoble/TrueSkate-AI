"""Approved Workshop scene-policy integration. All commands except `run` are offline."""
from pathlib import Path
import argparse
import numpy as np
import torch
from trueskate_ai.model2.scene.data import recordings, read_json, write_json, build_dataset


def label(args):
    from trueskate_ai.model2.scene.labelling import infer_video, decode_recording, assemble_episodes, episode_from_gestures
    rows=recordings(args.recordings)  # clip-group split assigned BEFORE inference/episodes
    args.out.mkdir(parents=True,exist_ok=False)
    result=dict(schema="scene_labels_v1",model1="MVP v0 128×288 epoch 46",checkpoint=str(args.checkpoint.resolve()),
                recordings=rows,episodes=[])
    write_json(args.out/"recordings.json",dict(schema="scene_recordings_v1",recordings=rows))
    for index,row in enumerate(rows):
        signals=infer_video(row["video"],args.checkpoint,args.device)
        np.savez_compressed(args.out/f"signals-{index:03d}.npz",**signals)
        gestures=decode_recording(signals)
        write_json(args.out/f"gestures-{index:03d}.json",gestures)
        groups=([episode_from_gestures(gestures)] if row.get("single_attempt") and gestures else assemble_episodes(gestures))
        if not groups:
            groups=[dict(onset_s=float(signals["times"][0]+1),end_s=float(signals["times"][-1]),sequence=None,
                         flags=["no_predicted_touches"])]
        if len(signals["times"]) < 120:
            for episode in groups:
                episode["flags"].append("short_clip_padded_model1_context")
        for number,episode in enumerate(groups):
            episode.update(id=f"recording-{index:03d}-episode-{number:04d}",recording=row["id"])
            result["episodes"].append(episode)
        write_json(args.out/"raw.json",result)
        print(f"{row['id']}: {len(gestures)} touches, {len(groups)} proposed episodes, split={row['split']}",flush=True)
    write_json(args.out/"review-template.json",dict(schema="scene_review_v1",episodes=[
        dict(id=e["id"],behavior="",verdict="",boundaries_checked=False,reason="",correction=None)
        for e in result["episodes"]]))
    (args.out/"INDEX.md").write_text("# Scene-policy evidence\n\nSource paths: recordings.json. Original Model 1 signals: signals-*.npz.\n"
        "Decoded full-recording touches: gestures-*.json. Proposed episodes: raw.json.\n"
        "Review exports and corrections are separate review-*.json files. No source files moved.\n")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("label");p.add_argument("--recordings",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cpu")
    p=sub.add_parser("review");p.add_argument("--raw",type=Path,required=True);p.add_argument("--sidecar",type=Path);p.add_argument("--port",type=int,default=8767);p.add_argument("--open-browser",action="store_true")
    p=sub.add_parser("build");p.add_argument("--raw",type=Path,required=True);p.add_argument("--review",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--view",choices=("raw","assisted"),default="raw")
    p=sub.add_parser("train");p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cpu");p.add_argument("--epochs",type=int,default=100);p.add_argument("--max-seconds",type=float,default=3600);p.add_argument("--small",action="store_true")
    p=sub.add_parser("benchmark");p.add_argument("--device",default="cpu");p.add_argument("--small",action="store_true");p.add_argument("--gestures",type=int,default=8);p.add_argument("--segments",type=int,default=14);p.add_argument("--out",type=Path)
    p=sub.add_parser("run");p.add_argument("--appium-port",type=int,default=4723);choice=p.add_mutually_exclusive_group(required=True);choice.add_argument("--checkpoint",type=Path);choice.add_argument("--replay",type=Path);p.add_argument("--root",type=Path,required=True);p.add_argument("--env-file",type=Path,required=True);p.add_argument("--arm-note",required=True);p.add_argument("--settings-note",required=True);p.add_argument("--device",default="cpu");p.add_argument("--busy-lock",type=Path,default=Path("/Users/training-server/trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording"))
    p=sub.add_parser("verify-attempt");p.add_argument("--attempt",type=Path,required=True)
    p=sub.add_parser("report");p.add_argument("--dataset",type=Path,required=True);p.add_argument("--attempts",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=parser.parse_args(argv)
    torch.set_num_threads(4)
    if args.command=="label": return label(args)
    if args.command=="review":
        from trueskate_ai.model2.scene.review import serve
        return serve(args.raw,port=args.port,open_browser=args.open_browser,sidecar=args.sidecar)
    if args.command=="build": return build_dataset(args.raw,args.review,args.out,args.view)
    if args.command=="train":
        from trueskate_ai.model2.scene.training import fit
        return fit(args.dataset,args.out,device=args.device,epochs=args.epochs,small=args.small,max_seconds=args.max_seconds)
    if args.command=="benchmark":
        from trueskate_ai.model2.scene.training import benchmark
        from trueskate_ai.model2.scene.policy import Config
        report=benchmark(Config(args.gestures,args.segments,**(dict(width=64,layers=1) if args.small else {})),device=args.device)
        print(report)
        if args.out: write_json(args.out,report)
        return report
    if args.command=="run":
        from trueskate_ai.model2.scene.live import run
        return run(args)
    if args.command=="verify-attempt":
        from trueskate_ai.model2.scene.verification import verify_attempt
        return verify_attempt(args.attempt)
    if args.command=="report":
        from trueskate_ai.model2.scene.reporting import summarize
        report=summarize(args.dataset,args.attempts);write_json(args.out,report);print(report)


if __name__=="__main__": main()
