"""Locate gameplay from the rig's foreground evidence, independently of image-pair fitting."""
import json
import math
import uuid

import cv2
import numpy as np

from ..acquisition_clock import digest, load
from ..clock_envelope import fit, phone_exchanges


def _shot_seen(path, expected_sha, host_times, grids, begin, end):
    if digest(path) != expected_sha or not (math.isfinite(begin+end) and begin < end):
        raise ValueError('game screenshot content or request interval differs')
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or abs(gray.shape[0]/gray.shape[1]-896/414)>.02:
        raise ValueError('invalid game screenshot')
    h,w = gray.shape
    xs = (w*(.08+.84*(np.arange(80)+.5)/80)).astype(int)
    ys = (h*(.18+.70*(np.arange(128)+.5)/128)).astype(int)
    cells = ((gray[np.ix_(ys,xs)].reshape(32,4,20,4).sum(axis=(1,3))+8)//16).ravel()
    # At request entry, the previously presented image can still be on screen.
    # This extra refresh is only for identifying the scene, never for timing a label.
    selected = grids[(host_times[:,1]>=begin-.020)&(host_times[:,0]<=end)]
    if not len(selected) or np.min(np.abs(selected.astype(float)-cells).mean(axis=1))>4:
        raise ValueError('authenticated game screenshot was not seen in the same native recording')


def game_frame_bounds(folder, run, uid, pts, grids, native_model, *, coast_anchors=None):
    from record_pico_kickflips import GAME
    exchanges = folder/'phone-clock.jsonl'
    replies = list(map(json.loads,exchanges.read_text().splitlines()))
    if (not replies or any(r.get('run')!=run for r in replies)
            or {r['stage'] for r in replies if not r.get('timeout')}!={'opening','closing'}):
        raise ValueError('game scene scope requires both same-run phone clock exchanges')
    clock = fit(phone_exchanges(exchanges))
    if clock.metrics['heldout_centerline_max_violation_ms']>.01:
        raise ValueError('game scene clock failed held-out exchanges')
    phone_times = native_model['phone_origin_s']+(pts-native_model['native_origin_s'])*native_model['phone_seconds_per_video_second']
    pad = native_model['heldout_max_absolute_ms']/1000
    host_times = np.array([(clock.bounds(t-pad)[0],clock.bounds(t+pad)[1]) for t in phone_times])
    coast = folder/'game-coast.json'
    if coast.is_file():
        evidence = load(coast)
        if (evidence['run']!=run or uuid.UUID(evidence['recording_uuid'])!=uuid.UUID(uid)
                or evidence['game']!=GAME):
            raise ValueError('game coast belongs to a different recording, helper or app')
        shots = []
        for phase in ('opening','closing'):
            row=evidence[phase]
            if row['image']!=f'game-coast-{phase}.png':
                raise ValueError('unexpected game screenshot path')
            shots.append((folder/row['image'],row['sha256'],row['host_begin_s'],row['host_end_s']))
        start,end = shots[0][3],shots[1][2]
        times=np.asarray([start,*evidence['checks'],end])
        if (not evidence['checks'] or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
                or max(np.diff(times))>2.6):
            raise ValueError('continuous foreground-game checks are missing')
    else:
        if coast_anchors is not None:
            raise ValueError('raw layout fallback requires authenticated diagnostic game coast')
        events = list(map(json.loads,(folder/'events.jsonl').read_text().splitlines()))
        def one(kind):
            rows=[r for r in events if r['event']==kind and (kind!='dispatch-scene' or r.get('verified') is True)]
            if len(rows)!=1:
                raise ValueError('missing same-recording game scope evidence for '+kind)
            return rows[0]
        start_recording=one('start-confirmed')
        if uuid.UUID(start_recording['uuid'])!=uuid.UUID(uid):
            raise ValueError('game event recording identity mismatch')
        proof=one('dispatch-scene')
        shot=folder/'before-dispatch.png'
        if proof['screenshot']!=shot.name:
            raise ValueError('unexpected dispatch screenshot')
        reference=load(folder/'scene.json')['before_dispatch']['park']
        shots=[(shot,reference['screenshot_sha256'],proof['request_start_host_s'],proof['reply_end_host_s'])]
        start,end=one('player-started')['host_s'],one('board-disarmed')['host_s']
        if start < shots[0][3] or start_recording['host_s'] > shots[0][2]:
            raise ValueError('game scope is outside the guarded dispatch')
    if not math.isfinite(start+end) or not start < end:
        raise ValueError('invalid foreground game interval')
    for path,sha,begin,finish in shots:
        _shot_seen(path,sha,host_times,grids,begin,finish)
    if coast_anchors is not None:
        # Only for a diagnostic coast. The opening screenshot itself was
        # bracketed by foreground checks, so a distinctive motion gap may be
        # observed during that request. It still cannot extend the label/game
        # scope, which starts at the completed opening screenshot below.
        if len({row['refreshes'] for row in coast_anchors})<2:
            raise ValueError('raw coast match lacks distinct refresh-duration anchors')
        opening_begin=shots[0][2]
        for anchor in coast_anchors:
            k=anchor['native_frame']
            if (type(k) is not int or not 0<=k<len(pts)-1
                    or any(host_times[i,0]<opening_begin or host_times[i,1]>end
                           or phone_times[i]-pad<clock.support[0] or phone_times[i]+pad>clock.support[1]
                           for i in (k,k+1))):
                raise ValueError('raw display anchor endpoints exceed authenticated diagnostic foreground bracket')
    inside = np.flatnonzero((host_times[:,0]>=start)&(host_times[:,1]<=end)&
                            (phone_times-pad>=clock.support[0])&(phone_times+pad<=clock.support[1]))
    if len(inside)<3:
        raise ValueError('no verified foreground game frames inside measured phone clock support')
    return int(inside[0]),int(inside[-1])
