"""Train on qualified Pico recordings and export the selected teacher on human video."""
from __future__ import annotations

from collections import Counter
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from trueskate_ai.collection.skateboards import condition_name
import torch
from torch.utils.data import DataLoader

from . import speed_scale
from .timed_augment import SETTINGS as AUGMENTATION, augment_window
from .timed_contacts import SCHEMA, STEP_US, sample_states, validate_labels
from .timed_dataset import (FRAME_SHAPE, WINDOW, TimedWindows, file_hash, load_bundle, query_grid,
                            LEGACY_FRAME_TRANSFORM,DIRECT_FRAME_TRANSFORM,frame_transform_version,make_frame_transform,
                            episode_selection,evaluation_episodes,refuse_excluded)
from .timed_teacher import TimedTeacher, architecture, decode, loss_function

CHECKPOINT = "pico-timed-teacher-v1"
VIDEO_CHECKPOINT = "video-idm-v1"  # video_model.py, trained by video_training.py
# Enough regions for a steady score without a second full validation pass.
TRAINING_SCORE_REGIONS = 100


@torch.inference_mode()
def infer_arrays(model, frames, pts_us, device):
    """Join every query cell exactly once across overlapping native-frame contexts."""
    q = query_grid(pts_us[0],pts_us[-1])
    parts = {}
    model.eval()
    window, context = getattr(model,"window",WINDOW), getattr(model,"context",7)
    for a in range(0,len(frames)-1,window):
        b = min(a+window,len(frames)-1)
        lo, hi = max(0,a-context), min(b+context+1,len(frames))
        qi = q[(q>=pts_us[a]) & (q<pts_us[b])]
        if not len(qi):
            continue
        x = torch.from_numpy(np.array(frames[lo:hi])).permute(0,3,1,2)[None].to(device)
        def relative(t):
            return torch.as_tensor((t-pts_us[lo])/1e6,dtype=torch.float32,device=device)[None]
        pred = model(x,relative(pts_us[lo:hi]),relative(qi))
        for key,value in pred.items():
            parts.setdefault(key,[]).append(value[0].cpu().numpy())
    if not parts:
        raise ValueError("video has no complete 2 ms intervals")
    contacts = decode({key:np.concatenate(vals) for key,vals in parts.items()},q)
    return q,contacts


def compare_contact(ref, p):
    """(strict, (onset error, lift error, worst same-time distance)) of a matched pair."""
    onset,lift = abs(ref["down_us"]-p["down_us"]), abs(ref["up_us"]-p["up_us"])
    lo,hi = max(ref["down_us"],p["down_us"]),min(ref["up_us"],p["up_us"])
    if hi<=lo:
        return False,(onset,lift,1.5)
    ticks=np.unique([lo]+[s[0] for c in (ref,p) for s in c["samples"] if lo<=s[0]<hi])
    k,slot=ref["track"],p["track"]
    rstate=sample_states({"contacts":[ref]},ticks)
    pstate=sample_states({"contacts":[p]},ticks)
    max_xy=0. if k==2 else float(np.linalg.norm(rstate[:,3*k+1:3*k+3]-pstate[:,3*slot+1:3*slot+3],axis=1).max())
    if k<2:
        max_xy=max(max_xy,float(np.linalg.norm(np.subtract(ref["samples"][0][1:],p["samples"][0][1:]))),
                   float(np.linalg.norm(np.subtract(ref["lift_xy"],p["lift_xy"]))))
    return onset<=8000 and lift<=8000 and max_xy<=.02,(onset,lift,max_xy)


def replayable(ref, p):
    """Would replaying ``p`` be recognisably the gesture ``ref``? Landing plays no part."""
    if ref.get("finger") in ("index","middle") and p["track"]!=("index","middle").index(ref["finger"]):
        return False
    if (abs(ref["down_us"]-p["down_us"])>speed_scale.REPLAY_START_US
            or abs(ref["up_us"]-p["up_us"])>speed_scale.REPLAY_LIFT_US):
        return False
    if ref["track"]==2:
        return True
    lo,hi = max(ref["down_us"],p["down_us"]),min(ref["up_us"],p["up_us"])
    if hi<=lo:
        return False
    ticks=np.unique([lo]+[s[0] for c in (ref,p) for s in c["samples"] if lo<=s[0]<hi])
    k,slot=ref["track"],p["track"]
    apart=np.linalg.norm(sample_states({"contacts":[ref]},ticks)[:,3*k+1:3*k+3]
                         -sample_states({"contacts":[p]},ticks)[:,3*slot+1:3*slot+3],axis=1)
    ends=[np.linalg.norm(np.subtract(ref["samples"][0][1:],p["samples"][0][1:])),
          np.linalg.norm(np.subtract(ref["lift_xy"],p["lift_xy"]))]
    speeds=speed_scale.speeds_near(ref,np.r_[ticks,ref["down_us"],ref["up_us"]])
    return bool(np.all(np.r_[apart,ends]<=speed_scale.REPLAY_FACTOR*speed_scale.allowed_error(speeds)))


def score_episode(true, guesses, first, last, *, contact_results=None, finger_results=None):
    """Match reference and predicted touches within one episode.

    With finger labels the two board tracks are pooled: a touch counts as found
    whichever finger the model chose, and ``finger_results`` collects the finger
    choice separately. Without them, tracks are compared as in v1-v3.
    """
    def inside(rows):
        return [c for c in rows if first<=c["down_us"]<c["up_us"]<=last]
    actual,predicted = inside(true["contacts"]),inside(guesses)
    pooled = "finger_spans" in true
    def on_track(ref_tracks,pred_tracks):
        refs = [c for c in actual if c["track"] in ref_tracks]
        preds = [c for c in predicted if c["track"] in pred_tracks]
        if not all(true["tracks_known"][k] for k in ref_tracks):
            return np.zeros(5,np.int64),[],{}
        def cost(c,p):
            onset=abs(c["down_us"]-p["down_us"])
            # Two fingers can land together; position then says which touch is which.
            apart=float(np.linalg.norm(np.subtract(c["samples"][0][1:],p["samples"][0][1:]))) if len(ref_tracks)>1 else 0.
            return onset/33000+min(1.,apart/.1) if len(ref_tracks)>1 else onset
        candidates = sorted((cost(c,p),i,j) for i,c in enumerate(refs)
                            for j,p in enumerate(preds) if abs(c["down_us"]-p["down_us"])<=33000)
        match, used, err = {},set(),[]
        passed=0
        matched_refs={}
        for _,i,j in candidates:
            if i in match or j in used:
                continue
            match[i]=j; used.add(j)
            strict,error=compare_contact(refs[i],preds[j])
            passed+=strict
            err.append(error)
            matched_refs[(refs[i]["track"],refs[i]["down_us"])]=(strict,error,replayable(refs[i],preds[j]))
        if len(ref_tracks)>1 and finger_results is not None:
            for i,ref in enumerate(refs):
                chosen=preds[match[i]]["track"] if i in match else None
                double=chosen is not None and any(
                    j not in used and p["track"]!=chosen and cost(ref,p)<=1 for j,p in enumerate(preds))
                finger_results.append(dict(finger=ref["finger"],reason=ref["reason"],touch=ref.get("touch"),
                                           chosen=chosen,both=double))
        return np.array([len(refs),len(preds),len(match),passed,len(preds)-len(used)],dtype=np.int64),err,matched_refs
    def pairing(order):
        rows=[on_track(*pair) for pair in order]
        return sum((r[0] for r in rows)),[e for _,errors,_ in rows for e in errors],rows
    if pooled:
        chosen=pairing([((0,1),(0,1)),((2,),(2,))])
    else:
        chosen=pairing([((k,),(k,)) for k in range(3)])
        if not any(true["roles_known"]):
            alt=pairing([((0,),(1,)),((1,),(0,)),((2,),(2,))])
            chosen=max((chosen,alt),key=lambda r:(r[0][3],r[0][2],-sum(x[2] for x in r[1])))
    counts,errors,rows=chosen
    if contact_results is not None:
        for _,_,matched_refs in rows:
            contact_results.update(matched_refs)
    return counts,errors,[(c,e) for c,e,_ in rows]


def training_score_regions(records, seed):
    """A fixed sample of training regions with touches, the same for every epoch."""
    regions=[]
    for row,_,t,labels in records:
        if row["split"]!="train":
            continue
        for a,n in evaluation_episodes(row):
            q=query_grid(t[a],t[a+n-1])
            if len(q) and any(labels["tracks_known"][c["track"]] and q[0]<=c["down_us"]<c["up_us"]<=q[-1]+STEP_US
                              for c in labels["contacts"]):
                regions.append((row["id"],int(a)))
    return set(random.Random(seed).sample(sorted(regions),min(len(regions),TRAINING_SCORE_REGIONS)))


@torch.inference_mode()
def evaluate(model, records, split, device, regions=None, ignore_fingers=False):
    """Score one split, or only its ``regions`` (recording ID, first frame).

    The video network never names fingers, so it is always scored with
    ``ignore_fingers``: finger choice is free and excluded recordings are left
    out. Score V1-V4 the same way before comparing them with it.
    """
    from .timed_metrics import ContactBreakdown, finger_report
    ignore_fingers=ignore_fingers or getattr(model,"unnamed_fingers",False)
    if ignore_fingers:
        from .timed_dataset import without_excluded
        from .video_training import unnamed
        records=[(row,frames,t,unnamed(labels)) for row,frames,t,labels in without_excluded(records)[0] if row["split"]==split]
    pooled={'finger_spans' in labels for row,_,_,labels in records if row['split']==split}
    if len(pooled)>1:
        raise ValueError('finger labels must cover every scored recording')
    names=('board','spin') if pooled=={True} else ('track-0','track-1','track-2')
    finger_rows=[]
    totals=np.zeros(5,np.int64)
    errors=[]
    per_track={}
    groups={}
    detail=ContactBreakdown()
    replay={"board":np.zeros(3,np.int64),"spin":np.zeros(3,np.int64)}
    clip_memberships=region_count=unique_frames=0
    used_overlap=False
    for row,frames,t,labels in records:
        if row["split"]!=split:
            continue
        if regions is None:
            clip_memberships+=len(row['episodes'])
        used_overlap|=episode_selection(row) is not None
        for a,n in evaluation_episodes(row):
            if regions is not None and (row["id"],int(a)) not in regions:
                continue
            region_count+=1;unique_frames+=n
            q,pred=infer_arrays(model,frames[a:a+n],t[a:a+n],device)
            matched={}
            counts,err,tracks=score_episode(labels,pred,int(q[0]),int(q[-1])+STEP_US,
                                            contact_results=matched,finger_results=finger_rows)
            detail.add(row,labels,pred,q,matched,t[a:a+n])
            totals+=counts
            errors+=err
            for k,(count,_) in enumerate(tracks):
                replay["spin" if names[k] in ("spin","track-2") else "board"][:2]+=count[:2]
            for (track,_),result in matched.items():
                replay["spin" if track==2 else "board"][2]+=result[2]
            for k,(_,track_errors) in enumerate(tracks):
                per_track.setdefault(k,[]).extend(track_errors)
            for group,value in [(f"{row['park']}/{condition_name(row)}",counts)]+[(names[k],v[0]) for k,v in enumerate(tracks)]:
                groups.setdefault(group,np.zeros(5,np.int64))[:] += value
    if not totals[0]:
        raise ValueError(f"no known reference contacts in {split}")
    def fmt(c):
        r,p,m,ok,fp=map(int,c)
        return dict(reference=r,predicted=p,matched=m,strict_pass=ok,extra=fp,missed=r-m,
                    strict_f1=2*ok/max(1,r+p),event_f1=2*m/max(1,r+p))
    metrics=fmt(totals)
    metrics["by_condition_and_track"]={g:fmt(c) for g,c in groups.items()}
    # Share of the operator's touches copied well enough to replay; F1 also counts invented ones.
    metrics["replay"]=dict(version=speed_scale.VERSION,**{name:dict(reference=int(r),predicted=int(p),passed=int(ok),
        share=ok/r if r else None,f1=2*ok/max(1,r+p)) for name,(r,p,ok) in replay.items()})
    metrics["matched_p90_down_us_lift_us_xy"]=np.quantile(errors,.9,axis=0).tolist() if errors else None
    metrics.update(detail.report())
    def spread(rows):
        # Matched contacts only: onset/lift error in ms and worst same-time path distance.
        if not rows:
            return None
        e=np.asarray(rows,float)
        return dict(matched=len(e),median_down_ms=float(np.median(e[:,0])/1e3),median_lift_ms=float(np.median(e[:,1])/1e3),
                    p90_down_ms=float(np.quantile(e[:,0],.9)/1e3),p90_lift_ms=float(np.quantile(e[:,1],.9)/1e3),
                    down_within_8ms=float(np.mean(e[:,0]<=8000)),lift_within_8ms=float(np.mean(e[:,1]<=8000)),
                    path_within_2pct=float(np.mean(e[:,2]<=.02)),path_within_5pct=float(np.mean(e[:,2]<=.05)))
    metrics["matched_error_summary"]=dict(all=spread(errors),**{names[k]:spread(v) for k,v in sorted(per_track.items())})
    if pooled=={True}:
        metrics.update(finger_scoring='ignored' if ignore_fingers else 'touch-pooled-v1',
                       **({} if ignore_fingers else dict(fingers=finger_report(finger_rows))))
    if used_overlap:
        metrics.update(evaluation_scope='unique-native-overlap-union-v1',
                       clip_memberships=clip_memberships,unique_evaluation_regions=region_count,
                       unique_native_frames=unique_frames)
    return metrics


def atomic_save(payload,path):
    temp = path.with_suffix(path.suffix+".tmp")
    torch.save(payload,temp)
    os.replace(temp,path)


def continues_launch(out, launch, resume=False):
    """Whether to resume: asked for, or this same cloud launch already saved an epoch and was restarted.

    A launch the trainer is about to refuse never claims the run, so it cannot
    stop the rightful one from recovering.
    """
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    marker=out/"launch.txt"
    saved=(out/"latest.pt").exists()
    if marker.exists() and marker.read_text()==launch:
        return saved
    if saved==resume:
        marker.write_text(launch)
    return resume


def bundle_preflight(manifest, *, width=12):
    """Report trainable coverage and workload without fitting or exposing test scores."""
    identity, records = load_bundle(manifest)
    result = dict(bundle=identity, recordings=len(records),
                  episodes=sum(len(r[0]["episodes"]) for r in records), width=width,
                  parameters=sum(p.numel() for p in TimedTeacher(width).parameters()), splits={})
    for split in ("train", "validation", "test"):
        selected = [r for r in records if r[0]["split"] == split]
        lengths, contacts, conditions, overlaps = Counter(), Counter(), Counter(), Counter()
        clip_frames=unique_frames=regions=unique_us=0
        overlap_clips=Counter()
        for row, _, pts, labels in selected:
            for start, length in row["episodes"]:
                lengths[length] += 1
                conditions[f"{row['park']}/{condition_name(row)}"] += 1
                clip_frames+=length
            selection=episode_selection(row)
            if selection:overlap_clips[str(selection['stride_frames'])]+=len(row['episodes'])
            for start,length in evaluation_episodes(row):
                unique_frames+=length;regions+=1
                unique_us += int(pts[start+length-1]-pts[start])
                q = query_grid(pts[start], pts[start+length-1])
                first, last = int(q[0]), int(q[-1])+STEP_US
                events = [c for c in labels["contacts"]
                          if labels["tracks_known"][c["track"]]
                          and first <= c["down_us"] < c["up_us"] <= last]
                for i, event in enumerate(events):
                    contacts[event["track"]] += 1
                    for other in events[i+1:]:
                        if event["down_us"] < other["up_us"] and other["down_us"] < event["up_us"]:
                            name = "+".join(str(k) for k in sorted((event["track"], other["track"])))
                            overlaps[name] += 1
        result["splits"][split] = dict(recordings=len(selected),
            groups=len({row["group"] for row, _, _, _ in selected}),
            episodes=sum(lengths.values()), lengths=dict(lengths),
            windows=len(TimedWindows(records, split)), unique_native_hours=unique_us/3.6e9,
            unique_windows_epoch_1=len(TimedWindows(records, split, unique_epoch=1 if split=="train" else None)),
            contacts=dict(contacts),
            simultaneous_contact_pairs=dict(overlaps), conditions=dict(conditions),
            clip_native_frames=clip_frames,unique_native_frames=unique_frames,
            unique_evaluation_regions=regions,native_frame_reuse_factor=clip_frames/max(1,unique_frames),
            overlap_clip_counts_by_stride=dict(overlap_clips))
    result["frame_transforms"] = dict(Counter(frame_transform_version(row) for row,_,_,_ in records))
    result["trainable"] = all(result["splits"][split]["contacts"]
                              for split in ("train", "validation"))
    return result


def train(manifest,out,*,epochs,width=None,device,seed=0,resume=False,commit=lambda:None,expected_bundle=None,lr=.001,
          onoff_weight=1.,patience=None,init=None,unique_windows=False,stop_at=None,baseline=None,fingers=None,augment=None):
    """Fit on the train split; keep the validation-selected best.pt.

    v2 options (absent from the config at their defaults, so v1 runs stay
    resumable): ``onoff_weight`` scales the contact on/off losses;
    ``patience`` selects on validation event F1 (strict F1 breaks ties) and
    stops after that many epochs without a new best; ``init`` warm-starts from
    another timed checkpoint of the same width, scored on validation as epoch 0.
    With ``init`` the architecture (width, extra temporal blocks, weighted
    norms of a grown checkpoint, timed_growth.py) comes from that checkpoint;
    ``width`` may be omitted.

    ``fingers`` is the finger file (finger_labels.py). Its hash joins the config,
    and event F1 then ignores the finger choice, which is reported separately.

    ``augment`` varies each training window's colours and position
    (timed_augment.py). It is on for V4 (``unique_windows``) unless turned off.
    Every epoch also records a score on a fixed sample of training regions; the
    distance to the validation score shows memorising. It never selects a checkpoint.
    """
    augment = unique_windows if augment is None else augment
    refuse_excluded(manifest)
    if unique_windows and fingers is None:
        raise ValueError("V4 training requires finger labels")
    identity,records=load_bundle(manifest,**({"fingers":fingers} if fingers is not None else {}))
    if expected_bundle is not None and identity!=expected_bundle:
        raise ValueError("timed bundle contents changed after upload")
    dataset=TimedWindows(records,"train", unique_epoch=1 if unique_windows else None, seed=seed)
    if not len(dataset) or not any(r[0]["split"]=="validation" for r in records):
        raise ValueError("qualified train and validation episodes required")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    latest=out/"latest.pt"
    start=None
    if init is not None:
        start=torch.load(init,map_location=device,weights_only=False)
        if start.get("schema")!=CHECKPOINT or start["config"]["step_us"]!=STEP_US:
            raise ValueError("warm start needs a timed checkpoint")
        if width is not None and start["config"]["width"]!=width:
            raise ValueError("warm start needs a timed checkpoint of the same width")
        arch=architecture(start["config"])
    else:
        arch=dict(width=width,extra_temporal=0,weighted_norm=False)
    width=arch["width"]
    if latest.exists()!=resume or epochs<1 or width is None or width<1:
        raise ValueError("invalid resume state, epoch count or model width")
    config=dict(width=width,seed=seed,bundle=identity,step_us=STEP_US)
    if fingers is not None:
        config["finger_labels"]=file_hash(fingers)
    if baseline is not None:
        digest = file_hash(baseline)
        growth = start["config"].get("growth", []) if start is not None else []
        if not growth or growth[-1].get("from_sha256") != digest:
            raise ValueError("baseline checkpoint differs from the recorded growth parent")
        config["baseline"] = digest
    if unique_windows:
        config["window_sampler"]="unique-rotating-native-v1"
    if augment:
        config["augmentation"]=dict(AUGMENTATION)
    if arch["extra_temporal"] or arch["weighted_norm"]:
        config.update(extra_temporal=arch["extra_temporal"],weighted_norm=arch["weighted_norm"])
    if lr!=.001:
        # Older checkpoints omit the original 1e-3 rate; keep their configs resumable.
        config["lr"]=lr
    if onoff_weight!=1:
        config["onoff_weight"]=float(onoff_weight)
    if patience is not None:
        if patience<1:
            raise ValueError("patience must be positive")
        config.update(select="event_f1",patience=int(patience))
    if init is not None:
        config["init"]=file_hash(init)
    transforms=Counter(frame_transform_version(row) for row,_,_,_ in records if row["split"]=="train")
    if any(episode_selection(row) for row,_,_,_ in records):
        config['evaluation_scope']='unique-native-overlap-union-v1'
    if DIRECT_FRAME_TRANSFORM in transforms:
        # A new recursive corpus may retain an earlier immutable legacy
        # admission. Record both and select the fast declared transform for
        # future human video, rather than silently treating pixels as equal.
        config.update(frame_transform=DIRECT_FRAME_TRANSFORM,training_frame_transforms=dict(transforms))
    torch.manual_seed(seed)
    model=TimedTeacher(**arch).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    first,best,history=1,(-1.,-1.),[]
    score_regions=training_score_regions(records,seed)
    def training_score():
        if not score_regions:
            return None
        full=evaluate(model,records,"train",device,regions=score_regions)
        return dict(regions=len(score_regions),**{k:full[k] for k in (
            "reference","predicted","matched","strict_pass","strict_f1","event_f1","replay","matched_error_summary")})
    def selection_key(val):
        return (val["event_f1"],val["strict_f1"]) if patience is not None else (val["strict_f1"],val["event_f1"])
    def best_epoch():
        return max(history,key=lambda row:(selection_key(row["validation"]),-row["epoch"]))["epoch"] if history else 0
    if resume:
        ck=torch.load(latest,map_location=device,weights_only=False)
        if ck["schema"]!=CHECKPOINT or ck["config"]!=config:
            raise ValueError("resume bundle or teacher configuration changed")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        first,best,history=ck["epoch"]+1,tuple(ck["best"]),ck["history"]
    elif init is not None:
        if baseline is not None:
            reference, info = load_model(baseline, device)
            scores = evaluate(reference, records, "validation", device)
            (out/"baseline-validation.json").write_text(json.dumps(dict(
                epoch=info["epoch"], checkpoint=config["baseline"], bundle=identity,
                validation=scores), indent=2))
            del reference, info
        model.load_state_dict(start["model"])
        began=time.monotonic()
        val=evaluate(model,records,"validation",device)
        history.append(dict(epoch=0,validation=val,training=training_score(),seconds=time.monotonic()-began,init_epoch=start["epoch"]))
        best=selection_key(val)
        payload=dict(schema=CHECKPOINT,config=config,model=model.state_dict(),epoch=0)
        atomic_save(payload,out/"best.pt")
        atomic_save(dict(**payload,best=best,history=history,optimizer=opt.state_dict()),latest)
        (out/"validation.json").write_text(json.dumps(history,indent=2))
        commit()
        print(json.dumps(history[-1]),flush=True)
    for epoch in range(first,epochs+1):
        if patience is not None and history and history[-1]["epoch"]-best_epoch()>=patience:
            break
        if stop_at is not None:
            recent = [r["seconds"] for r in history if r["epoch"] > 0][-3:]
            if recent and time.time() + max(recent) * 1.1 + 60 >= stop_at:
                print("Stopping at the committed epoch before the reservation expires", flush=True)
                break
        began=time.monotonic()
        if unique_windows and epoch != 1:
            dataset = TimedWindows(records, "train", unique_epoch=epoch, seed=seed)
        model.train()
        batches=DataLoader(dataset,batch_size=1,shuffle=True,generator=torch.Generator().manual_seed(seed+epoch))
        for step,item in enumerate(batches):
            item={k:v.to(device) for k,v in item.items()}
            if augment:
                item=augment_window(item,f"{seed}/{epoch}/{step}")
            opt.zero_grad(set_to_none=True)
            loss=loss_function(model(item["video"],item["frame_s"],item["query_s"]),item,onoff_weight)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite timed teacher loss")
            loss.backward()
            opt.step()
        val=evaluate(model,records,"validation",device)
        key=selection_key(val)
        metrics=dict(epoch=epoch,validation=val,training=training_score(),seconds=time.monotonic()-began)
        history.append(metrics)
        payload=dict(schema=CHECKPOINT,config=config,model=model.state_dict(),epoch=epoch)
        if key>best:
            best=key
            atomic_save(payload,out/"best.pt")
        atomic_save(dict(**payload,best=best,history=history,optimizer=opt.state_dict()),latest)
        (out/"validation.json").write_text(json.dumps(history,indent=2))
        commit()
        print(json.dumps(metrics),flush=True)
    return history


def load_model(checkpoint,device):
    data=torch.load(checkpoint,map_location=device,weights_only=False)
    if data.get("schema") not in (CHECKPOINT,VIDEO_CHECKPOINT) or data["config"]["step_us"]!=STEP_US:
        raise ValueError("not a supported timed Pico teacher")
    transform=frame_transform_version(data["config"])
    if "training_frame_transforms" in data["config"]:
        mix=data["config"]["training_frame_transforms"]
        if (not isinstance(mix,dict) or not mix or transform not in mix
                or any(frame_transform_version({"frame_transform":key})!=key or type(n) is not int or n<=0 for key,n in mix.items())):
            raise ValueError("invalid teacher frame transform provenance")
    if data["schema"]==VIDEO_CHECKPOINT:
        from .video_model import VideoIDM
        model=VideoIDM(**data["config"]["shape"]).to(device)
    else:
        model=TimedTeacher.from_config(data["config"]).to(device)
    model.load_state_dict(data["model"])
    return model.eval(),data


class StreamingInference:
    """infer_arrays over one continuous segment, fed one frame at a time.

    Keeps only one window plus its context in memory, so a long human video
    never needs all of its frames at once. Results match infer_arrays.
    """
    def __init__(self,model,device):
        self.model,self.device=model,device
        self.window,self.context=getattr(model,"window",WINDOW),getattr(model,"context",7)
        self.frames,self.pts=[],[]
        self.offset=0        # absolute index of self.frames[0]
        self.next=0          # absolute start of the next window to run
        self.first=None
        self.parts={}
        model.eval()

    def _run(self,a,b,last_us):
        lo,hi=max(0,a-self.context),b+self.context+1
        frames=self.frames[lo-self.offset:hi-self.offset]
        pts=np.asarray(self.pts[lo-self.offset:hi-self.offset],np.int64)
        start,stop=self.pts[a-self.offset],self.pts[b-self.offset]
        q=query_grid(self.first,last_us)
        qi=q[(q>=start)&(q<stop)]
        if not len(qi):
            return
        device=self.device
        x=torch.from_numpy(np.array(frames)).permute(0,3,1,2)[None].to(device)
        def relative(t):
            return torch.as_tensor((t-pts[0])/1e6,dtype=torch.float32,device=device)[None]
        with torch.inference_mode():
            pred=self.model(x,relative(pts),relative(qi))
        for key,value in pred.items():
            self.parts.setdefault(key,[]).append(value[0].cpu().numpy())

    def push(self,pts_us,frame):
        if self.first is None:
            self.first=pts_us
        self.frames.append(frame);self.pts.append(pts_us)
        n=self.offset+len(self.frames)
        # A window is final only when it ends at the last frame; run earlier ones once
        # their right context exists and their end is not the segment's last frame.
        while self.next+self.window+self.context+1 < n:
            a=self.next;b=a+self.window
            # Any q below pts[b] is far from the unknown segment end, so any later last_us gives the same cells.
            self._run(a,b,self.pts[b-self.offset]+self.window*STEP_US)
            self.next=b
            drop=max(0,self.next-self.context-self.offset)
            del self.frames[:drop];del self.pts[:drop];self.offset+=drop

    def finish(self):
        n=self.offset+len(self.frames)
        last=self.pts[-1]
        for a in range(self.next,n-1,self.window):
            self._run(a,min(a+self.window,n-1),last)
        if not self.parts:
            raise ValueError("video has no complete 2 ms intervals")
        q=query_grid(self.first,last)
        return q,decode({key:np.concatenate(vals) for key,vals in self.parts.items()},q)


def export_video(checkpoint,video,device):
    from trueskate_ai.collection.native_video import native_frames
    model,info=load_model(checkpoint,device)
    version=frame_transform_version(info["config"])
    transform=make_frame_transform(version)
    intervals,contacts=[],[]
    def close(segment):
        if segment is None or len(segment.pts)+segment.offset<2 or segment.pts[-1]-segment.first<2*STEP_US:
            return
        q,events=segment.finish()
        intervals.append([int(q[0]),int(q[-1])+STEP_US-1])
        contacts.extend(events)
    segment,previous=None,None
    for t,f in native_frames(video,trimmed=True):
        t=round(t*1e6)
        if segment is None or t-previous>50000:
            close(segment)
            segment=StreamingInference(model,device)
        segment.push(t,transform(f))
        previous=t
    close(segment)
    return validate_labels(dict(schema=SCHEMA,timebase="native-video-us",tracks_known=[True]*3,roles_known=[False]*2,
        source=dict(kind="model1-prediction",checkpoint=file_hash(checkpoint),epoch=info["epoch"],
                    training_bundle=info["config"]["bundle"],video_sha256=file_hash(video),
                    **({"fingers":"unnamed"} if getattr(model,"unnamed_fingers",False) else {}),
                    **({"frame_transform":version} if "frame_transform" in info["config"] else {})),
        contacts=contacts,valid_intervals_us=intervals))


def test_once(manifest,run_dir,device,*,commit=lambda:None,expected_bundle=None,fingers=None):
    """Score the validation-selected best.pt on the test split exactly once per run."""
    run_dir=Path(run_dir)
    identity,records=load_bundle(manifest,**({"fingers":fingers} if fingers is not None else {}))
    if expected_bundle is not None and identity!=expected_bundle:
        raise ValueError("timed bundle contents changed after upload")
    model,info=load_model(run_dir/"best.pt",device)
    if info["config"]["bundle"]!=identity:
        raise ValueError("test requires this bundle's validation-selected best.pt")
    if info["config"].get("finger_labels")!=(file_hash(fingers) if fingers is not None else None):
        raise ValueError("test requires the finger labels this model trained with")
    # One test per bundle, across runs: a second run on the same bundle never
    # re-scores its test split (as timed_teacher test-once's bundle marker).
    exposures=run_dir.parent/"test-exposure"
    exposures.mkdir(exist_ok=True)
    with (exposures/f"{identity}.json").open("x") as handle:
        json.dump(dict(bundle=identity,run=run_dir.name,checkpoint=file_hash(run_dir/"best.pt"),
                       started=time.time()),handle)
    with (run_dir/"test-exposure.json").open("x") as handle:
        json.dump(dict(bundle=identity,checkpoint=file_hash(run_dir/"best.pt"),epoch=info["epoch"],
                       started=time.time()),handle)
    commit()
    result=dict(bundle=identity,epoch=info["epoch"],checkpoint=file_hash(run_dir/"best.pt"),
                test=evaluate(model,records,"test",device))
    (run_dir/"test-results.json").write_text(json.dumps(result,indent=2))
    commit()
    return result
