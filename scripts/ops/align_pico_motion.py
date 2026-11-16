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


def align(segment, out, drift):
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads(segment.read_text())
    old = pl.fit_offset(json.loads(segment.with_suffix('.onsets.json').read_text())['samples'], drift)
    if not old['ok']:
        raise ValueError('onset initialization failed')
    video = segment.with_suffix('.mp4')
    probe = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',str(video)]))
    pts = np.array([float(f['best_effort_timestamp_time']) for f in probe['frames']])
    seconds, states = pl.board_seconds(meta)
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
            for n,t,xy in paths:
                if t[0]+.025 < centre < t[-1]-.025:
                    tip=ma.moving_tip(ma.colour_score(frame),t,xy,centre)
                    if tip:
                        observations.append(dict(gesture=n,frame=i,video_s=float(pts[i]),**tip,
                            offset_s=float(pts[i]-tip['board_s']*(1+drift))))
            i+=1
    finally:
        cap.release()
    if i != len(pts):raise ValueError('decoded frame-count mismatch')
    fit=ma.fit_motion_offset(observations)
    report=dict(source=str(segment),method='moving-trail-end-v2',drift=drift,
                old_offset_s=old['offset_s'],initial_exact_offset_s=initial,fit=fit,observations=observations,
                position_sampling='linear-within-contact-v1')
    if fit['ok']:
        report['advance_ms']=(initial-fit['offset_s'])*1000
        np.savez_compressed(out/'labels.npz',video_s=pts,
            states=ma.aligned_states(meta,pts,fit['offset_s'],drift))
    (out/'alignment.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='observations'}),flush=True)
    return fit['ok']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('segment',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--drift-ppm',type=float,required=True)
    a=p.parse_args();raise SystemExit(0 if align(a.segment,a.out,a.drift_ppm/1e6) else 1)
