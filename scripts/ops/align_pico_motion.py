#!/usr/bin/env python3
"""Refine one recording from moving glow tips; write isolated labels, never overwrite."""
import argparse
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
from trueskate_ai.collection import pico_labels as pl
from trueskate_ai.collection import pico_motion_alignment as ma
from trueskate_ai.collection import pico_timing as timing
from trueskate_ai.collection.pico_trajectory import reconstruct, VERSION, SAMPLER, METHOD
from trueskate_ai.model1.curved.capture import file_sha256


def align(segment, out, drift, independent_edges=None):
    segment, out = Path(segment), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    try:
        return _align(segment, out, drift, independent_edges)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        # An incomplete output can never be mistaken for usable labels.
        (out/'labels.npz').unlink(missing_ok=True)
        report = dict(source=str(segment),method=METHOD,drift=drift,
                      fit=dict(ok=False,reason=f'{type(exc).__name__}: {exc}'))
        (out/'alignment.json').write_text(json.dumps(report,indent=2)+'\n')
        return False


def initial_onsets(meta, video, pts):
    """Cold initialization stays in the new run folder, never beside the source."""
    cap = cv2.VideoCapture(str(video)); packed = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            small = cv2.resize(frame,(pl.WIDTH,pl.HEIGHT),interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv,np.array(pl.ORANGE_LOW,np.uint8),np.array(pl.ORANGE_HIGH,np.uint8))>0
            packed.append(np.packbits(mask))
    finally:
        cap.release()
    if len(packed)!=len(pts): raise ValueError('initialization decoded frame-count mismatch')
    samples = pl.onset_samples(meta,pts,lambda i:np.unpackbits(packed[i])[:pl.WIDTH*pl.HEIGHT]
                               .reshape(pl.HEIGHT,pl.WIDTH).astype(bool))
    return dict(frames=len(pts),samples=samples)


def _align(segment, out, drift, independent_edges=None):
    meta = json.loads(segment.read_text())
    seconds, states, contacts, reconstruction = reconstruct(meta)
    video = segment.with_suffix('.mp4')
    probe = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',str(video)]))
    pts = np.array([float(f['best_effort_timestamp_time']) for f in probe['frames']])
    if len(pts)<2 or not np.isfinite(pts).all() or np.any(np.diff(pts)<=0):
        raise ValueError('invalid video timestamps')
    cache = segment.with_suffix('.onsets.json')
    if cache.exists():
        onset_data = json.loads(cache.read_text())
    else:
        onset_data = initial_onsets(meta, video, pts)
        (out/'onsets.json').write_text(json.dumps(onset_data)+'\n')
    old = pl.fit_offset(onset_data['samples'], drift)
    if not old['ok']:
        raise ValueError('onset initialization failed')
    downs = pl.touch_downs(meta)
    paths=[]
    for n,row in enumerate(downs):
        if row['overlaps'] or row['crowded'] or row['finger'] != 0:
            continue
        start=int(np.searchsorted(seconds,row['board_s']))
        ends=np.flatnonzero(states[start:,0,0]==0)
        if not len(ends):continue
        end=start+int(ends[0])
        if end-start < 3:continue
        paths.append((n,seconds[start:end],states[start:end,0,1:]))
    cap=cv2.VideoCapture(str(video)); observations=[]; i=0
    # Convert the old onset convention to the exact-frame convention once.
    initial=old['offset_s']-pl.HALF_FRAME_S
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if i>=len(pts):raise ValueError('decoded more frames than timestamps')
            centre=(pts[i]-initial)/(1+drift)
            score = None
            for n,t,xy in paths:
                if t[0]+.025 < centre < t[-1]-.025:
                    if score is None: score = ma.colour_score(frame)
                    tip=ma.moving_tip(score,t,xy,centre)
                    if tip:
                        observations.append(dict(gesture=n,frame=i,video_s=float(pts[i]),**tip,
                            offset_s=float(pts[i]-tip['board_s']*(1+drift))))
            i+=1
    finally:
        cap.release()
    if i != len(pts):raise ValueError('decoded frame-count mismatch')
    spatial=json.loads(Path(independent_edges).read_text()) if independent_edges else None
    if spatial and spatial.get('source_video_identity')!=file_sha256(video):
        raise ValueError('independent edge evidence belongs to another video')
    withheld=set(r['gesture'] for r in spatial['measurements']) if spatial else set()
    fitting=[r for r in observations if r['gesture'] not in withheld]
    fit=ma.fit_motion_offset(fitting, duration_s=float(pts[-1]), drift=drift)
    report=dict(source=str(segment),method=METHOD, reconstruction=reconstruction,drift=drift,
                old_offset_s=old['offset_s'],initial_exact_offset_s=initial,fit=fit,observations=observations,
                position_sampling=SAMPLER, withheld_gestures=sorted(withheld), independent_edges=spatial)
    if fit['ok']:
        report['advance_ms']=(initial-fit['offset_s'])*1000
        payload=timing.mapped_payload(seconds,states,contacts,pts,fit,spatial_evidence=spatial)
        np.savez_compressed(out/'labels.npz',**payload,
            target_version='complete-source-v1', decoder_version='pico-path-v1',
            trajectory_version=VERSION, sampler_version=SAMPLER, alignment_method=METHOD,
            source_identity=file_sha256(segment), source_video_identity=file_sha256(video))
        from trueskate_ai.model1.pico_clips import read_labels
        read_labels(out/'labels.npz')
    (out/'alignment.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='observations'}),flush=True)
    return fit['ok']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('segment',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--drift-ppm',type=float,required=True)
    p.add_argument('--independent-edges',type=Path,help='native-edge evidence; its whole gestures are withheld from fitting')
    a=p.parse_args();raise SystemExit(0 if align(a.segment,a.out,a.drift_ppm/1e6,a.independent_edges) else 1)
