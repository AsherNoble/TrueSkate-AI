"""Verify same-recording, on-device screenshot brackets against original native pixels.

frame-witnesses.json records schema xr2-device-screenshot-brackets-v1, recording_uuid,
run, and shots. Each shot includes path, sha256, app (helper/game), start_uptime_s and
end_uptime_s read around XCUIScreen.main.screenshot() on the device. Both apps must
use the same capture primitive. Network send/receive stamps are not accepted.
"""
from collections import Counter
import math
from pathlib import Path

import numpy as np

from .acquisition_clock import digest, load, marker_fit, matched_presentations, phone_log, read_movie


def image_matches(images, query):
    scores=np.abs(images.astype(np.int16)-query).mean(axis=(1,2,3))
    i,j=np.argsort(scores,kind='stable')[:2]
    if scores[i]>4 or scores[j]-scores[i]<max(1.,.5*scores[i]):
        return None
    return int(i)


def clock_regions(pts, captures, model, max_time_us):
    """Bracket each new frame between a shot of its predecessor and a shot of it."""
    period=float(np.median(np.diff(pts)))
    boundaries=[]
    captures=sorted(captures,key=lambda c:c[1])
    for old,new in zip(captures,captures[1:]):
        i,lo,_=old
        j,nlo,hi=new
        if j!=i+1 or nlo<lo or pts[j]-pts[i]>1.25*period:
            continue
        predicted=model['phone_origin_s']+(pts[j]-model['native_origin_s'])*model['phone_seconds_per_video_second']
        error=max(abs(lo-predicted),abs(hi-predicted))
        boundaries.append(dict(frame=j,pts_s=float(pts[j]),bracket_s=[lo,hi],max_error_s=error))
    regions=[]
    for a,b in zip(boundaries,boundaries[1:]):
        left,right=a['pts_s'],b['pts_s']
        bound=max(a['max_error_s'],b['max_error_s'],model['heldout_max_absolute_ms']/1000)
        if (left>=right or right-left>5 or bound*1e6>max_time_us
                or np.diff(pts[a['frame']:b['frame']+1]).max()>1.5*period):
            continue
        regions.append(dict(native_start_s=left,native_end_s=right,presentation_bound_s=bound))
    return boundaries,regions


def marker_inputs(folder):
    """Bind both marker periods to the helper lifecycle and this exact recording."""
    from .workshop_bookends import lifecycle_windows
    manifest=load(folder/'marker-bookends.json')
    log_path,logs=phone_log(folder)
    recording=load(folder/'recording.json')
    if (manifest.get('schema')!='timed-helper-marker-bookends-v1' or not manifest.get('run')
            or not recording.get('uuid') or str(manifest.get('recording_uuid','')).upper()!=str(recording['uuid']).upper()):
        raise ValueError('helper marker recording identity mismatch')
    windows=lifecycle_windows(log_path,manifest['run'])
    if windows!=manifest.get('windows'):
        raise ValueError('helper bookends disagree with the phone lifecycle log')
    return manifest,log_path,logs,recording,windows


class MarkerFitError(ValueError):
    """Keep the rejected fit's existing measurements for optional offline reporting."""

    def __init__(self, logs, windows, marks, model):
        super().__init__('marker presentation fit exceeds clock budget')
        self.logs, self.windows, self.marks, self.model = logs, windows, marks, model

    def diagnostic(self):
        # A display-link target is a request. Never use it as a presentation
        # timestamp for the fit or as evidence for gameplay labels.
        targets = {}
        shown = {}
        for row in self.logs:
            if row['kind'] == 'display_request':
                code = row['frame_id']
                target = row['link_target_s']
                if code in targets or not math.isfinite(target):
                    return None
                targets[code] = target
            elif row['kind'] == 'presented' and row['presented_uptime_s'] > 0:
                shown[row['frame_id']] = row['presented_uptime_s']
        if not shown.keys() <= targets.keys():
            return None
        period_ms = 1000 / 60
        lag = {code: 1000 * (t - targets[code]) for code, t in shown.items()}
        if not all(map(math.isfinite, lag.values())):
            return None
        double = {k for k, ms in lag.items() if abs(ms - 2*period_ms) < period_ms/2}
        result = {k:self.model[k] for k in ('fit_codes','heldout_codes',
                                            'heldout_max_absolute_ms','all_unique_max_absolute_ms')}
        for window, block in zip(self.windows, self.marks, strict=True):
            ids = {k for k, t in shown.items() if window['start_uptime_s'] <= t <= window['end_uptime_s']}
            first = {}
            for row in block:
                first.setdefault(row[2], row)
            unique = list(first.values())
            jumps = []
            for prev, cur in zip(unique, unique[1:]):
                delta = 1000 * ((cur[1]-prev[1]) - (cur[3]-prev[3]))
                if abs(delta) > period_ms/2:
                    vs_target = 1000 * ((cur[1]-prev[1]) - (targets[cur[2]]-targets[prev[2]]))
                    jumps.append(dict(frame=int(cur[0]), code=int(cur[2]),
                                      pts_minus_display_interval_ms=round(delta,4),
                                      pts_minus_target_interval_ms=round(vs_target,4),
                                      target_to_display_ms=[round(lag[k],4) for k in (prev[2],cur[2])]))
            result[window['role']] = dict(
                presented=len(ids), matched=len(unique),
                two_refresh_presentations=len(ids & double), two_refresh_matches=len(first.keys() & double),
                jumps=len(jumps), first_jumps=jumps[:8])
        return result


def fit_bookends(folder,max_time_us,*,top_fraction=.12,observe_frame=None,decoded=None,record=None):
    manifest,log_path,logs,recording,windows=marker_inputs(folder)
    pts,codes=read_movie(folder,top_fraction=top_fraction,observe_frame=observe_frame,decoded=decoded,record=record)
    frames,counts=matched_presentations(pts,codes,logs)
    # Numeric code equality in the game can arise by accident. Qualify only runs of
    # changing codes, in their presentation order, separated by at most two refreshes.
    groups=[]
    for f in frames:
        if (not groups or not (f[0]==groups[-1][-1][0]+1 and
                 0<=f[2]-groups[-1][-1][2]<=2 and f[1]-groups[-1][-1][1]<.051)):
            groups.append([])
        groups[-1].append(f)
    groups=[g for g in groups if len({f[2] for f in g})>=8]
    marks=[]
    for window in windows:
        choices=[[f for f in g if window['start_uptime_s']<=f[3]<=window['end_uptime_s']
                  and window['min_presented_id']<=f[2]<=window['max_presented_id']] for g in groups]
        if choices: marks.append(max(choices,key=len))
    if len(marks)!=2 or min(len({f[2] for f in g}) for g in marks)<8:
        raise ValueError('native movie lacks two independently identified Metal marker blocks')
    opening,closing=marks
    bookends=opening+closing
    withheld=set()
    for g in marks:
        ids=list(dict.fromkeys(f[2] for f in g))
        withheld.update(ids[len(ids)//3:2*len(ids)//3])
    model=marker_fit(bookends,withheld)
    # Fit validation must include a presentation at each end even for short bookends.
    present={f[0]:f for f in bookends}
    if opening[-1][3]>=closing[0][3] or model['heldout_max_absolute_ms']*1000>max_time_us:
        raise MarkerFitError(logs, windows, marks, model)
    report=dict(marker_fit=model,marker_counts=counts,marker_sha256=digest(log_path),
                opening_matches=len(opening),closing_matches=len(closing),run=manifest['run'],
                recording_uuid=recording['uuid'])
    return report,(pts,groups,opening,closing,present)


def verify_game(folder,max_time_us):
    import cv2
    from trueskate_ai.collection.native_video import native_frames
    report,(pts,groups,opening,closing,present)=fit_bookends(folder,max_time_us)
    device=load(folder/'frame-witnesses.json')
    if (device.get('schema')!='xr2-device-screenshot-brackets-v1' or
            device.get('clock')!='device-system-uptime' or device.get('capture')!='XCUIScreen.main.screenshot' or
            str(device.get('recording_uuid','')).upper()!=str(report['recording_uuid']).upper() or device.get('run')!=report['run']):
        raise ValueError('witness clock, source or recording identity mismatch')
    model=report['marker_fit']
    imgs=np.stack([f.reformat(width=48,height=96,format='rgb24',interpolation='AREA').to_ndarray()
                   for _,f in native_frames(folder/'native.mp4')])
    # The foreground Metal patterns differ only in a small picture band, so compare
    # their exact marker identities separately. Use full RGB for game content.
    from .acquisition_clock import marker_id
    shots=[]
    checked=Counter()
    raw={}
    seen=set()
    last=-math.inf
    for s in device['shots']:
        name=s['path']
        target=(folder/name).resolve()
        if (not target.is_relative_to(folder.resolve()) or target in seen
                or digest(target)!=s['sha256']):
            raise ValueError('screenshot evidence missing, reused or changed')
        seen.add(target)
        raw[name]=s['sha256']
        lo,hi=float(s['start_uptime_s']),float(s['end_uptime_s'])
        if not math.isfinite(lo+hi) or not 0<lo<=hi or lo<last:
            raise ValueError('invalid phone-local screenshot acquisition interval')
        last=hi
        shot=cv2.imread(str(target),cv2.IMREAD_COLOR)
        if shot is None or abs(shot.shape[0]/shot.shape[1]-896/414)>.015:
            raise ValueError('invalid native portrait screenshot')
        if s['app']=='helper':
            code=marker_id(cv2.resize(cv2.cvtColor(shot,cv2.COLOR_BGR2GRAY),(200,432),interpolation=cv2.INTER_AREA))
            matches=[f for f in present.values() if f[2]==code and f[3]<=lo<=hi<f[4]]
            if len(matches)!=1:
                raise ValueError('screenshot time bracket failed the positive Metal presentation check')
            checked['opening' if matches[0][0]<=opening[-1][0] else 'closing']+=1
        elif s['app']=='game':
            rgb=cv2.cvtColor(cv2.resize(shot,(48,96),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            idx=image_matches(imgs,rgb)
            if idx is not None and opening[-1][0]<idx<closing[0][0] and all(
                    not g[0][0]<=idx<=g[-1][0] for g in groups):
                shots.append((idx,lo,hi))
        else:
            raise ValueError('unknown foreground witness application')
    if min(checked['opening'],checked['closing'])<2:
        raise ValueError('screenshot path lacks same-run marker checks at both ends')
    edges,regions=clock_regions(pts,shots,model,max_time_us)
    regions=[r for r in regions if not any(g[0][1]<=r['native_end_s'] and
         g[-1][1]>=r['native_start_s'] for g in groups)]
    if len(edges)<3 or not regions:
        raise ValueError('insufficient narrow, independent in-game frame transition brackets')
    return report|dict(game_transitions=edges,regions=regions,witness_sha256=digest(folder/'frame-witnesses.json'),
                       screenshot_sha256=raw,method='Metal presentations checked by independent device-clock game screenshots')
