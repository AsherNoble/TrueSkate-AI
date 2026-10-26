"""Approved Workshop scene-policy integration. All commands except `run` are offline."""
from pathlib import Path
import argparse
import numpy as np
import torch
from trueskate_ai.model2.scene.data import recordings, read_json, write_json, build_dataset


def label(args):
    from trueskate_ai.model2.scene.labelling import load_model1, InferenceCache, decode_recording, assemble_episodes, episode_from_gestures
    rows=recordings(args.recordings,getattr(args,"previous_recordings",None))  # clip-group split assigned BEFORE inference/episodes
    args.out.mkdir(parents=True,exist_ok=getattr(args,"resume",False))
    result=dict(schema="scene_labels_v1",model1="MVP v0 128×288 epoch 46",checkpoint=str(args.checkpoint.resolve()),
                recordings=rows,episodes=[],gesture_files={})
    if args.resume and (args.out/'raw.json').exists():
        result=read_json(args.out/'raw.json')
        if result['recordings']!=rows or result['checkpoint']!=str(args.checkpoint.resolve()):
            raise ValueError('resume manifest/checkpoint changed')
        result.setdefault('gesture_files',{})
    previous=read_json(args.previous_labels) if args.previous_labels else None
    loaded=None
    cache=InferenceCache(args.cache or args.out/'inference-cache')
    write_json(args.out/"recordings.json",dict(schema="scene_recordings_v1",recordings=rows))
    for index,row in enumerate(rows):
        if any(e['recording']==row['id'] for e in result['episodes']): continue
        old_index=next((j for j,r in enumerate(previous['recordings']) if r['id']==row['id'] and r['video']==row['video'] and r['split']==row['split']),None) if previous else None
        if old_index is not None:
            result['episodes'].extend(e for e in previous['episodes'] if e['recording']==row['id'])
            result['gesture_files'][row['id']]=str(Path(previous.get('gesture_files',{}).get(row['id'],args.previous_labels.parent/f'gestures-{old_index:03d}.json')).resolve())
            write_json(args.out/'raw.json',result)
            continue
        if loaded is None: loaded=load_model1(args.checkpoint,args.device)
        signals=cache.infer(row['video'],loaded,args.device)
        np.savez_compressed(args.out/f"signals-{index:03d}.npz",**signals)
        gestures=decode_recording(signals)
        gesture_file=args.out/f"gestures-{index:03d}.json"
        write_json(gesture_file,gestures)
        result['gesture_files'][row['id']]=str(gesture_file.resolve())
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
    p=sub.add_parser('import-clips');p.add_argument('--folder',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--previous-recordings',type=Path);p.add_argument('--device',default='iPhone_11');p.add_argument('--single-attempt',action='store_true')
    p=sub.add_parser("label");p.add_argument("--recordings",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cpu");p.add_argument('--previous-recordings',type=Path);p.add_argument('--previous-labels',type=Path);p.add_argument('--cache',type=Path);p.add_argument('--resume',action='store_true')
    p=sub.add_parser("review");p.add_argument("--raw",type=Path,required=True);p.add_argument("--sidecar",type=Path);p.add_argument("--port",type=int,default=8767);p.add_argument("--open-browser",action="store_true")
    p=sub.add_parser("build");p.add_argument("--raw",type=Path,required=True);p.add_argument("--review",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--view",choices=("raw","assisted"),default="raw");p.add_argument("--session-data",action="store_true");p.add_argument("--timed-plans",action="store_true");p.add_argument("--gameplay-review",type=Path)
    p=sub.add_parser("train");p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cpu");p.add_argument("--epochs",type=int,default=100);p.add_argument("--max-seconds",type=float,default=1800);p.add_argument("--small",action="store_true");p.add_argument("--continuous-lr",type=float,choices=(3e-4,3e-5),default=3e-4)
    p=sub.add_parser("benchmark");p.add_argument("--device",default="cpu");p.add_argument("--small",action="store_true");p.add_argument("--gestures",type=int,default=8);p.add_argument("--segments",type=int,default=14);p.add_argument("--out",type=Path);p.add_argument("--action-gate",action="store_true");p.add_argument("--checkpoint",type=Path)
    p=sub.add_parser("run");p.add_argument("--appium-port",type=int,default=4723);choice=p.add_mutually_exclusive_group(required=True);choice.add_argument("--checkpoint",type=Path);choice.add_argument("--replay",type=Path);p.add_argument("--root",type=Path,required=True);p.add_argument("--env-file",type=Path,required=True);p.add_argument("--arm-note",required=True);p.add_argument("--settings-note",required=True);p.add_argument("--device",default="cpu");p.add_argument("--busy-lock",type=Path,default=Path("/Users/training-server/trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording"));p.add_argument('--rig-budget-seconds',type=int,choices=(240,1200))
    p=sub.add_parser('session');p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--env-file',type=Path,required=True);p.add_argument('--arm-note',required=True);p.add_argument('--settings-note',required=True);p.add_argument('--appium-port',type=int,default=4723);p.add_argument('--device',default='cpu');p.add_argument('--busy-lock',type=Path,default=Path('/Users/training-server/trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording'));p.add_argument('--rig-budget-seconds',type=int,choices=(1200,1800));p.add_argument('--diagnostic-candidate',type=int,choices=range(8));p.add_argument('--sampling-temperature',type=float,choices=(1.,4.),default=1.)
    p=sub.add_parser('trim-session');p.add_argument('--session-dir',type=Path,required=True)
    p=sub.add_parser("verify-attempt");p.add_argument("--attempt",type=Path,required=True)
    p=sub.add_parser("report");p.add_argument("--dataset",type=Path,required=True);p.add_argument("--attempts",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=parser.parse_args(argv)
    torch.set_num_threads(4)
    if args.command=='import-clips':
        from trueskate_ai.model2.scene.intake import import_clips
        return import_clips(args.folder,args.out,previous=args.previous_recordings,device=args.device,single_attempt=args.single_attempt)
    if args.command=="label": return label(args)
    if args.command=="review":
        from trueskate_ai.model2.scene.review import serve
        from trueskate_ai.model2.scene.review_video import prepare_playback_cache
        prepare_playback_cache(args.raw)
        return serve(args.raw,port=args.port,open_browser=args.open_browser,sidecar=args.sidecar)
    if args.command=="build": return build_dataset(args.raw,args.review,args.out,args.view,session_data=args.session_data,timed_plans=args.timed_plans or args.session_data,gameplay_review=args.gameplay_review)
    if args.command=="train":
        from trueskate_ai.model2.scene.training import fit
        return fit(args.dataset,args.out,device=args.device,epochs=args.epochs,small=args.small,max_seconds=args.max_seconds,continuous_lr=args.continuous_lr)
    if args.command=="benchmark":
        from trueskate_ai.model2.scene.training import benchmark
        from trueskate_ai.model2.scene.policy import Config
        if args.checkpoint:
            from trueskate_ai.model2.scene.policy import load_checkpoint
            from trueskate_ai.model2.scene.runtime import prepare_cpu_inference
            from trueskate_ai.model2.scene.training import benchmark_model
            model,checkpoint=load_checkpoint(args.checkpoint,args.device)
            prepare_cpu_inference(model)
            report=benchmark_model(model,device=args.device)
            report.update(checkpoint=str(args.checkpoint.resolve()),schema=checkpoint['schema'],epoch=checkpoint['epoch'])
        else:
            report=benchmark(Config(args.gestures,args.segments,action_gate=args.action_gate,**(dict(width=64,layers=1) if args.small else {})),device=args.device)
        print(report)
        if args.out: write_json(args.out,report)
        return report
    if args.command=='session':
        from trueskate_ai.model2.scene.live import run
        args.session=True;args.replay=None
        return run(args)
    if args.command=='trim-session':
        from trueskate_ai.model2.scene.session_clips import trim_session
        return trim_session(args.session_dir)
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
