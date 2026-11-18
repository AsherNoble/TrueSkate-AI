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


def measure(video, observations, seconds, states, mapping):
    """Independent half-peak edge, no fading-trail parametric model/refitting."""
    from scipy.ndimage import map_coordinates

    cap=cv2.VideoCapture(str(video));rows=[]
    wanted={r['frame']:r for r in observations}
    i=0
    try:
        while wanted:
            ok,frame=cap.read()
            if not ok: break
            r=wanted.pop(i,None);i+=1
            if r is None: continue
            centre=r['board_s'];region=next((q for q in mapping['regions'] if q['board_start_s']<=centre<=q['board_end_s']),None)
            if region is None: continue
            at=np.flatnonzero((seconds>=centre-.080)&(seconds<=centre+.080)&(states[:,0,0]==1))
            if len(at)<4:continue
            ts=seconds[at];xy=states[at,0,1:]*[414,896]
            delta=xy[-1]-xy[0];length=np.linalg.norm(delta)
            pathlength=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()
            if length<40 or length/max(pathlength,1e-9)<.985:continue
            direction=delta/length;normal=np.array([-direction[1],direction[0]])
            distance=np.arange(0,length,.5);positions=xy[0]+distance[:,None]*direction
            score=ma.colour_score(frame)
            profile=np.mean([map_coordinates(score,(positions+d*normal).T[::-1],order=1,mode='constant') for d in (-2.,0.,2.)],axis=0)
            peak=float(profile.max());peak_at=int(np.argmax(profile))
            # First falling half-peak crossing after dominant trail peak; no remote background island.
            crossing=np.flatnonzero(profile[peak_at:]<peak*.5)
            if peak<25 or not len(crossing) or peak_at==0:continue
            index=peak_at+int(crossing[0]);edge=distance[index]
            projected=(xy-xy[0])@direction
            if np.any(np.diff(projected)<=0):continue
            edge_board=float(np.interp(edge,projected,ts))
            fitted=float(np.interp(centre,ts,projected))
            scale=float(np.linalg.norm(direction/[414,896]))
            speed=float(r['speed_pt_s']*scale)
            native_xy=(xy[0]+edge*direction)/[414,896]
            # Map independent native edge back to video; no correction fitted to it.
            error=abs(r['video_s']-(edge_board*(1+mapping['drift'])+region['offset_s']))
            rows.append(dict(gesture=r['gesture'],frame=r['frame'],region=region['id'],video_s=r['video_s'],
                native_xy=native_xy.tolist(),edge_board_s=edge_board,spatial_error_normalized=abs(edge-fitted)*scale,
                timing_error_s=float(error),speed_normalized_s=speed,peak=peak))
    finally:cap.release()
    return dict(method='independent-native-edge-v1',source_video_identity=file_sha256(video),measurements=rows,withheld_gestures=sorted(set(r['gesture'] for r in observations)))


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
    if independent_edges == 'auto':
        candidates = sorted({row['gesture'] for row in observations})
        withheld = set(candidates[2::4])
        fitting = [row for row in observations if row['gesture'] not in withheld]
        preliminary = ma.fit_motion_offset(fitting, duration_s=float(pts[-1]), drift=drift)
        spatial = None
        if preliminary['ok']:
            spatial = measure(video, [row for row in observations if row['gesture'] in withheld],
                              seconds, states, preliminary)
            spatial['withheld_gestures'] = sorted(withheld)
    else:
        spatial = json.loads(Path(independent_edges).read_text()) if independent_edges else None
    if spatial and spatial.get('source_video_identity')!=file_sha256(video):
        raise ValueError('independent edge evidence belongs to another video')
    withheld = set(spatial.get('withheld_gestures', [r['gesture'] for r in spatial['measurements']])) if spatial else set()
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
