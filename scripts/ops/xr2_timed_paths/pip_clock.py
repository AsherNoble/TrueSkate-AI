"""Read the colored PiP Metal marker in original XR2 movie frames and check its clock."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import uuid

import cv2
import numpy as np

from .acquisition_clock import digest, load, phone_log
from .game_witness import fit_bookends
from xr2_touch_timeline.capture_utils import is_timeline_helper
from record_pico_kickflips import GAME


def _bars(mask):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(x, y, w, h) for x, y, w, h, area in stats[1:]
            if w >= 2 and h >= 5 and 1.25*w <= h <= 14*w and area >= .6*w*h]


def decode_marker(image):
    """Return one complement-checked ID and half-open boxes in input pixels."""
    if image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8:
        raise ValueError('expected a uint8 BGR or BGRA image')
    height, width = image.shape[:2]
    b, g, r = cv2.split(image[:, :, :3])
    magenta = (b > 145) & (r > 145) & (g < 95)
    cyan = (b > 145) & (g > 145) & (r < 95)
    hits = []
    right_bars = _bars(cyan)
    for x, y, w, h in _bars(magenta):
        cx = x + w/2
        for right, top, rw, rh in right_bars:
            pitch = (right + rw/2 - cx)/17
            if (pitch < 2 or not (.55*pitch <= w <= 1.4*pitch and .55*pitch <= rw <= 1.4*pitch)
                    or abs(top - y) > max(1, .11*h) or abs(rh - h) > max(1, .14*h)
                    or not 1.5*pitch <= h <= 12*pitch):
                continue
            lo, hi = max(y, top), min(y+h, top+rh)
            centers = cx + np.arange(1, 17)*pitch
            xs = (centers[:,None] + np.array([-.16, 0., .16])*pitch).astype(int)
            ys = (lo + np.array([.19, .25, .31, .69, .75, .81])*(hi-lo)).astype(int)
            colors = np.median(image[ys[:,None,None], xs[None,:,:], :3].reshape(2,3,16,3,3),
                               axis=(1,3))
            white = colors.min(axis=2) >= 165
            black = colors.max(axis=2) <= 95
            if not np.all((white[0]&black[1]) | (black[0]&white[1])):
                continue
            frame_id = sum(int(bit)<<i for i, bit in enumerate(white[0]))
            whole_top, whole_bottom = (y+top)/2, (y+h+top+rh)/2
            band = whole_bottom-whole_top
            guard = [x, min(y, top), right+rw, max(y+h, top+rh)]
            window = [max(0, math.floor(cx-1.5*pitch)), max(0, math.floor(whole_top-band/2)),
                      min(width, math.ceil(cx+18.5*pitch)), min(height, math.ceil(whole_bottom+band/2))]
            hits.append(dict(frame_id=frame_id, guard_box=[int(n) for n in guard], window_box=window))
    return hits[0] if len(hits) == 1 else None


def _read_presentations(rows):
    seen = {}
    for row in rows:
        if row['kind'] != 'pip_presented':
            continue
        code, stamp = row.get('frame_id'), row.get('presented_uptime_s')
        if (type(code) is not int or not 1 <= code <= 5000 or code in seen
                or type(stamp) not in (float, int) or not math.isfinite(stamp) or stamp < 0):
            raise ValueError('invalid or duplicate PiP presentation')
        seen[code] = stamp
    positive = {code: t for code, t in sorted(seen.items()) if t > 0}
    stamps = list(positive.values())
    if any(b <= a for a,b in zip(stamps,stamps[1:])):
        raise ValueError('PiP presentation timestamps contradict frame ID order')
    return positive, len(seen)-len(positive)


def _longest_visible_hold(found):
    longest=None
    first=None
    last=None
    for r in found:
        if last is None or r['frame_id']!=last['frame_id'] or r['frame']!=last['frame']+1:
            first=r
        interval=r['pts_s']-first['pts_s']
        if longest is None or interval>longest['duration_s']:
            longest=dict(frame_id=r['frame_id'],first_frame=first['frame'],last_frame=r['frame'],duration_s=interval)
        last=r
    return longest


def _motion(previous, current, boxes):
    """Require distributed change outside both overlay footprints and the upper marker/HUD."""
    h, w = current.shape
    mask = np.zeros((h, w), dtype=bool)
    mask[round(.27*h):round(.85*h),round(.08*w):round(.92*w)] = True
    for x,y,right,bottom in boxes:
        pad = max(4, math.ceil(.12*(right-x)))
        mask[max(0,y-pad):min(h,bottom+pad), max(0,x-pad):min(w,right+pad)] = False
    changed = cv2.absdiff(previous, current) >= 7
    blocks = 0
    for yy in np.array_split(np.arange(round(.27*h),round(.85*h)), 2):
        for xx in np.array_split(np.arange(round(.08*w),round(.92*w)), 3):
            region = np.ix_(yy, xx)
            valid = mask[region]
            if valid.sum() >= .55*valid.size and changed[region][valid].mean() >= .12:
                blocks += 1
    return blocks >= 3


def _anchor_images(folder, scenes):
    anchors={}
    for phase in ('game','game-end'):
        if phase not in scenes or scenes[phase] is None:
            continue
        image=cv2.imread(str(folder/('pip-'+phase+'.png')),cv2.IMREAD_COLOR)
        anchors[phase]=(scenes[phase]['frame_id'],cv2.resize(image,(48,80),interpolation=cv2.INTER_AREA),
                        np.asarray(scenes[phase]['window_box'])/np.tile(image.shape[1::-1],2))
    return anchors


def _anchor_score(image, box, reference, reference_box):
    shape=(48,80)
    small=cv2.resize(image,shape,interpolation=cv2.INTER_AREA)
    mask=np.zeros(shape[::-1],bool)
    mask[15:70,4:44]=True
    for coords in (np.asarray(box)/np.tile(image.shape[1::-1],2),reference_box):
        x,y,x1,y1=coords*np.tile(shape,2)
        mask[max(0,math.floor(y)-2):math.ceil(y1)+2,max(0,math.floor(x)-2):math.ceil(x1)+2]=False
    if mask.sum()<900:
        raise ValueError('too few original scene pixels outside the PiP overlay')
    return float(cv2.absdiff(small,reference)[mask].mean())


def _scene_crop(image):
    # Four tiles of Workshop below the upper PiP window and any Game Mode banner.
    small=cv2.resize(image,(48,80),interpolation=cv2.INTER_AREA)
    return small[36:68,4:44]


def _background_score(crop, reference):
    diff=cv2.absdiff(crop,reference)
    if any(tile.mean()>6 for half in np.split(diff,2) for tile in np.split(half,2,axis=1)):
        return math.inf
    return float(diff.mean())


def _scan_movie(folder, pts, anchors=None, *, obscured_scene=None):
    from trueskate_ai.collection.native_video import native_frames

    found, last, previous, dims = [], None, None, None
    for i, (stamp, frame) in enumerate(native_frames(folder/'native.mp4')):
        if i >= len(pts) or abs(stamp-pts[i]) > .51e-6:
            raise ValueError('PiP decoder timestamps differ from original movie PTS')
        if dims is None:
            dims = frame.width, frame.height
        if dims != (frame.width, frame.height):
            raise ValueError('native dimensions changed')
        width = min(360, frame.width)
        height = round(frame.height*width/frame.width)
        bgr = frame.reformat(width=width,height=height,format='bgr24',interpolation='AREA').to_ndarray()
        hit = decode_marker(bgr)
        if obscured_scene is not None:
            reference,matches=obscured_scene
            if not hit or hit['window_box'][3] < .45*height:
                score=_background_score(_scene_crop(bgr),reference)
                if score<=4:
                    matches[i]=score
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if hit:
            moving = bool(last and last['frame_id'] != hit['frame_id'] and
                          _motion(previous,gray,[last['window_box'],hit['window_box']]))
            def native_box(box):
                return [fn(n*ratio) for n,ratio,fn in zip(box,(frame.width/width,frame.height/height)*2,
                                                         (math.floor,math.floor,math.ceil,math.ceil))]
            match={role:_anchor_score(bgr,hit['window_box'],reference,box)
                   for role,(code,reference,box) in (anchors or {}).items() if code==hit['frame_id']}
            found.append(dict(frame=i, pts_s=float(stamp), frame_id=hit['frame_id'], moving=moving,anchor_mae=match,
                              window_box=native_box(hit['window_box']),guard_box=native_box(hit['guard_box'])))
        last, previous = hit, gray
    if dims is None or i+1 != len(pts):
        raise ValueError('PiP decoder frame count differs from original native recording')
    return found, dims


def _read_scenes(folder, uid, run):
    scenes = load(folder/'pip-scenes.json')
    marker = load(folder/'marker-intent.json')
    if marker.get('run') != run or not is_timeline_helper(marker.get('helper','')):
        raise ValueError('foreground screenshots lost the signed helper identity')
    if [s.get('phase') for s in scenes] not in (['opening','game','closing'],['opening','game','game-end','closing']):
        raise ValueError('invalid independent foreground screenshot sequence')
    result = {}
    last_end = -math.inf
    for s in scenes:
        role = s['phase']
        path = folder/('pip-'+role+'.png')
        begin, end = float(s['host_begin_s']), float(s['host_end_s'])
        if (uuid.UUID(s['recording_uuid']) != uid or s.get('run') != run or s.get('screenshot') != path.name
                or s['sha256'] != digest(path) or not math.isfinite(begin+end) or not last_end <= begin <= end
                or s['bundle'] != (GAME if role.startswith('game') else marker['helper'])):
            raise ValueError('PiP foreground screenshot identity, source or order differs')
        last_end = end
        image = cv2.imread(str(path),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('unreadable PiP foreground screenshot')
        result[role] = decode_marker(image)
    return result


def _foreground_interval(folder, uid, run):
    scenes={r['phase']:r for r in load(folder/'pip-scenes.json')}
    foreground=load(folder/'pip-game-foreground.json')
    polls=foreground['samples']
    if (uuid.UUID(foreground['recording_uuid'])!=uid or foreground['run']!=run or len(polls)<3
            or any(r.get('bundle')!=GAME for r in polls)):
        raise ValueError('missing same-recording foreground-game telemetry')
    times=[scenes['game']['host_end_s']]
    for r in polls: times.extend([r['begin_s'],r['end_s']])
    times.append(scenes['game-end']['host_begin_s'])
    if not np.isfinite(times).all() or min(np.diff(times))<0 or max(np.diff(times))>2.6:
        raise ValueError('discontinuous game foreground observation')
    return scenes,times,len(polls)


def visual_game_scope(folder, uid, run, pts, found):
    """Original native pixels and WDA foreground confirm the scene without supplying a presentation clock."""
    _,_,count=_foreground_interval(folder,uid,run)
    matched={}
    for role in ('game','game-end'):
        frames=[r['frame'] for r in found if r['anchor_mae'].get(role,math.inf)<=4]
        if not frames or frames[-1]-frames[0]+1!=len(frames):
            raise ValueError('missing or temporally ambiguous visual game anchor '+role)
        matched[role]=frames[-1] if role=='game' else frames[0]
    first,last=matched['game']+1,matched['game-end']-1
    if first+2>last: raise ValueError('game screenshots do not bound distinct native frames')
    inside=[r for r in found if first<=r['frame']<=last]
    edges=[r for old,r in zip(inside,inside[1:]) if r['frame']==old['frame']+1 and
           r['pts_s']-old['pts_s']<=.025 and r['frame_id']>old['frame_id']]
    return dict(first_frame=first,last_frame=last,anchors=matched,foreground_checks=count,
                duration_s=float(pts[last]-pts[first]),visible_frames=len(inside),
                unique_codes=len({r['frame_id'] for r in inside}),adjacent_advances=len(edges),
                advancing_thirds=sorted({min(2,3*(r['frame']-first)//(last-first+1)) for r in edges}),
                longest_continuous_hold=_longest_visible_hold(inside))


def game_scope(folder, uid, run, pts, model, found, *, background_matches=None, additional_time_pad_ms=0.):
    """Also require agreement with both screenshot request times on the independent native/phone clock."""
    from .clock_envelope import fit, phone_exchanges
    scenes,times,count=_foreground_interval(folder,uid,run)
    clock_path=folder/'phone-clock.jsonl'
    raw=[json.loads(l) for l in clock_path.read_text().splitlines()]
    if (any(r.get('run')!=run for r in raw) or
            {r.get('stage') for r in raw if not r.get('timeout')}!={'opening','closing'}):
        raise ValueError('foreground clock logs differ from marker run')
    clock=fit(phone_exchanges(clock_path))
    if clock.metrics['heldout_centerline_max_violation_ms']>.01:
        raise ValueError('foreground clock held-out exchange failed')
    phone=model['phone_origin_s']+(pts-model['native_origin_s'])*model['phone_seconds_per_video_second']
    pad=max(model['heldout_max_absolute_ms'],additional_time_pad_ms)/1000.
    host=np.asarray([(clock.bounds(t-pad)[0],clock.bounds(t+pad)[1]) for t in phone])
    anchors={}
    observations={}
    for role in ('game','game-end'):
        shot=scenes[role]
        scores={r['frame']:r['anchor_mae'][role] for r in found if r['anchor_mae'].get(role,math.inf)<=4}
        mode='scene and visible marker ID'
        if role in (background_matches or {}):
            scores=background_matches[role]
            mode='scene pixels below obscured marker'
        matches=[i for i in scores if host[i,1]>=shot['host_begin_s']-.020 and host[i,0]<=shot['host_end_s']]
        if not matches: raise ValueError('game screenshot missing from original native pixels and clock at '+role)
        anchors[role]=max(matches) if role=='game' else min(matches)
        observations[role]=dict(mode=mode,first_frame=min(matches),last_frame=max(matches),
                                matches=len(matches),selected_mae=scores[anchors[role]])
    frames=np.flatnonzero((host[:,0]>=times[0])&(host[:,1]<=times[-1])&
                          (phone-pad>=clock.support[0])&(phone+pad<=clock.support[1])&
                          (np.arange(len(pts))>anchors['game'])&(np.arange(len(pts))<anchors['game-end']))
    if len(frames)<3: raise ValueError('no verified foreground game interval')
    return dict(first_frame=int(frames[0]),last_frame=int(frames[-1]),anchors=anchors,foreground_checks=count,
                observations=observations,scene_clock_padding_ms=1000*pad,
                duration_s=float(pts[frames[-1]]-pts[frames[0]]))


def _validated_timeline(folder):
    record, exported = load(folder/'recording.json'), load(folder/'export.json')
    uid = uuid.UUID(record['uuid'])
    movie = folder/'native.mp4'
    if (uuid.UUID(exported['uuid']) != uid or movie.stat().st_size != exported['bytes']
            or digest(movie) != exported['sha256']):
        raise ValueError('original native movie identity or bytes differ')
    pts = np.asarray(load(folder/'native_pts.json'), dtype=float)
    if pts.ndim != 1 or len(pts)<2 or not np.isfinite(pts).all() or min(np.diff(pts)) <= 0:
        raise ValueError('invalid original native PTS')
    return uid, pts, exported['sha256']


def _button_proof(folder, uid, run, rows):
    from .pip_probe import opening_replies
    intent=load(folder/'pip-button-intent.json')
    result=load(folder/'pip-button-result.json')
    replies=opening_replies(folder,run)
    if (any(uuid.UUID(r['recording_uuid'])!=uid or r.get('run')!=run for r in (intent,result))
            or intent.get('button')!='xr2.pip.start' or not intent.get('element')
            or result.get('status')!='clicked' or intent.get('opening_clock_seq')!=max(r['seq'] for r in replies)
            or not intent['host_s']>=max(r['host_receive_s'] for r in replies)):
        raise ValueError('missing acknowledged PiP control for this recording')
    requested=[r for r in rows if r.get('state')=='start_requested']
    if len(requested)!=1:
        raise ValueError('expected a single native PiP button request')
    request=requested[0]
    opening=next((r['uptime_s'] for r in rows if r['kind']=='active'),None)
    if (opening is None or request['uptime_s']<opening or request.get('application_state')!='active'
            or type(request.get('inline_window')) not in (bool,int) or request['inline_window']!=1
            or any(request.get(k) is not True for k in ('inline_key_window','button_enabled','possible'))
            or any(request.get(k) is not False for k in ('active','suspended'))
            or len(request.get('inline_points',[]))!=2 or min(request['inline_points'])<=0):
        raise ValueError('PiP control was requested before the active, laid-out helper was ready')
    return dict(status=result['status'],opening_active_to_request_ms=1000*(request['uptime_s']-opening),
                opening_clock_seq=intent['opening_clock_seq'])


def _score(found, pts, model, positive, opening, closing, windows, game_bounds=None):
    role_hits = Counter()
    unlogged = sum(hit['frame_id'] not in positive for hit in found)
    reversals = sum(new['frame_id']<old['frame_id'] for old,new in zip(found,found[1:]))
    max_gap = 1.5*float(np.median(np.diff(pts)))
    transitions = []
    time_at = lambda p: model['phone_origin_s']+(p-model['native_origin_s'])*model['phone_seconds_per_video_second']
    for hit in found:
        i = hit['frame']
        predicted = time_at(hit['pts_s'])
        role = None
        if opening[0][0] <= i <= opening[-1][0]:
            role = 'opening'
        elif closing[0][0] <= i <= closing[-1][0]:
            role = 'closing'
        elif (windows[0]['end_uptime_s']+.5 <= predicted <= windows[1]['start_uptime_s']-.5 and
              (game_bounds is None or game_bounds['first_frame']<=i<=game_bounds['last_frame'])):
            role = 'game'
        hit['role'] = role
        if role:
            role_hits[role] += 1
    for old, new in zip(found,found[1:]):
        role = new['role']
        if (not role or old['role'] != role or new['frame'] != old['frame']+1
                or new['pts_s']-old['pts_s'] > max_gap or old['frame_id'] not in positive
                or new['frame_id'] not in positive or new['frame_id']<=old['frame_id']):
            continue
        error = 1000*(time_at(new['pts_s'])-positive[new['frame_id']])
        transitions.append(dict(phase=role, frame=new['frame'], pts_s=new['pts_s'], frame_id=new['frame_id'],
                                guard_box=new['guard_box'], window_box=new['window_box'],
                                moving=new['moving'], presented_uptime_s=positive[new['frame_id']],
                                residual_ms=error, empirical_sum_ms=abs(error)+model['heldout_max_absolute_ms']))
    return transitions, dict(role_hits), reversals, unlogged


def analyze(folder, *, feasibility=False):
    folder = Path(folder)
    report = dict(schema='xr2-pip-metal-diagnostic-v1',diagnostic_pass=False,training_admission=False,
                  status='feasibility only' if feasibility else 'unqualified',reasons=[])
    reasons = report['reasons']
    try:
        uid, pts, movie_hash = _validated_timeline(folder)
        report.update(recording_uuid=str(uid),native_frames=len(pts),native_movie_sha256=movie_hash)
        scenes={}
        try:
            scenes=_read_scenes(folder,uid,load(folder/'marker-intent.json')['run'])
        except (OSError,KeyError,ValueError) as exc:
            reasons.append(f'foreground screenshots: {exc}')
        found, dims = _scan_movie(folder,pts,_anchor_images(folder,scenes))
        report.update(native_size=list(dims),decoded_frames=len(found),unique_ids=len({h['frame_id'] for h in found}),
                      longest_continuous_native_hold=_longest_visible_hold(found),
                      box_units='half-open native pixels; window_box estimates rendered content, before shadow and controls',
                      motion_check='distributed change in at least three of six game regions outside both padded PiP boxes',
                      first_visible=found[0] if found else None,last_visible=found[-1] if found else None)
        log_path, rows = phone_log(folder)
        positive, zero = _read_presentations(rows)
        states = [(r.get('state'),r.get('uptime_s')) for r in rows if r['kind']=='pip_state']
        report.update(pip_states=states,positive_presentations=len(positive),undisplayed_callbacks=zero)
        snapshots=[r for r in rows if r['kind']=='pip_state' and 'application_state' in r]
        if snapshots:
            report['controller_snapshots']=[{k:v for k,v in r.items() if k not in ('run','error_message')}
                                            for r in snapshots]
            try:
                report['button_proof']=_button_proof(folder,uid,rows[0].get('run'),rows)
            except (OSError,KeyError,ValueError,TypeError) as exc:
                reasons.append(f'PiP start control: {exc}')
        state_names = [s for s,_ in states]
        if (state_names.count('active') != 1 or state_names.count('stopped') != 1
                or state_names.index('active') >= state_names.index('stopped')
                or any(type(t) not in (int,float) or not math.isfinite(t) or t<=0 for _,t in states)
                or any(b[1]<a[1] for a,b in zip(states,states[1:]))):
            reasons.append('missing or invalid PiP active/stopped lifecycle')
        if not found:
            reasons.append('no complement-checked PiP pixels in the native movie')
        try:
            stopped = load(folder/'stop.json')
            if uuid.UUID(stopped['uuid']) != uid or stopped.get('confirmed') is not True:
                raise ValueError('unconfirmed native recording stop')
        except (OSError, KeyError, ValueError) as exc:
            reasons.append(f'native stop: {exc}')
        manifest = load(folder/'marker-bookends.json')
        run, windows = manifest['run'], manifest['windows']
        stamps=[windows[0]['end_uptime_s'],*[t for t in positive.values()
                if windows[0]['end_uptime_s']<t<windows[1]['start_uptime_s']],windows[1]['start_uptime_s']]
        report['helper_background_interval_s']=stamps[-1]-stamps[0]
        report['max_pip_presentation_gap_during_helper_background_s']=max(np.diff(stamps))
        phases = [(windows[0]['start_uptime_s'],windows[0]['end_uptime_s']),
                  (windows[0]['end_uptime_s'],windows[1]['start_uptime_s']),
                  (windows[1]['start_uptime_s'],windows[1]['end_uptime_s'])]
        report['screenshots'] = scenes
        for role,hit in scenes.items():
            lo,hi=phases[0 if role=='opening' else 2 if role=='closing' else 1]
            if hit is None or not lo <= positive.get(hit['frame_id'],-math.inf) <= hi:
                reasons.append('foreground screenshot lacks a logged visible PiP code in '+role)
        native, (checked_pts, _, opening, closing, _) = fit_bookends(folder,5000)
        if (uuid.UUID(native['recording_uuid']) != uid or native['run'] != run
                or native['marker_sha256'] != digest(log_path) or not np.array_equal(checked_pts,pts)):
            raise ValueError('native bookend, timeline or helper log identity differs')
        model = native['marker_fit']
        report['run'] = run
        report['main_marker_clock'] = model
        bounds=None
        if 'game-end' in scenes:
            bounds=game_scope(folder,uid,run,pts,model,found)
            report['verified_game_interval']=bounds
        elif not feasibility:
            reasons.append('qualification requires two foreground game screenshot anchors')
        edges, counts, reversed_ids, unlogged = _score(found,pts,model,positive,opening,closing,windows,bounds)
        report.update(transitions=edges,visible_frames_by_phase=counts,order_reversals=reversed_ids,
                      visible_without_presentation=unlogged)
        phase_counts = Counter(e['phase'] for e in edges)
        moving = sum(e['phase']=='game' and e['moving'] for e in edges)
        worst = max((e['empirical_sum_ms'] for e in edges),default=None)
        report.update(transitions_by_phase=dict(phase_counts),moving_game_transitions=moving,
                      worst_empirical_ms=worst,budget_ms=5.)
        if reversed_ids:
            reasons.append('native PiP pixels reverted to an older ID')
        if unlogged:
            reasons.append('visible PiP code lacks a positive presentation timestamp')
        if min(phase_counts[role] for role in ('opening','game','closing')) < 3:
            reasons.append('fewer than three unique adjacent PiP transitions in a phase')
        if moving < 3:
            reasons.append('fewer than three moving game transitions outside PiP')
        if worst is not None and worst > 5.:
            reasons.append('unadjusted PiP-to-native clock disagreement plus main-marker holdout exceeds 5 ms')
        if state_names.count('active') == state_names.count('stopped') == 1:
            began = states[state_names.index('active')][1]
            ended = states[state_names.index('stopped')][1]
            if any(not began <= e['presented_uptime_s'] <= ended for e in edges if e['phase']=='game'):
                reasons.append('game marker presentations fall outside the active PiP interval')
        if not feasibility:
            intent, response = load(folder/'push-intent.json'),load(folder/'push-response.json')
            if (uuid.UUID(intent['recording_uuid']) != uid or uuid.UUID(response['recording_uuid']) != uid
                    or response.get('acknowledged') is not True or intent['gesture'].get('name') != 'push'
                    or intent['gesture'].get('transport') != 'wda_perform_trick_gestures'
                    or intent['scene']['park'].get('park') != 'Workshop'):
                reasons.append('missing same-recording acknowledged Workshop push')
            from .pip_probe import verify_push_clear
            dispatch_image = folder/'before-dispatch.png'
            dispatch = verify_push_clear(dispatch_image,intent['gesture'])
            if (intent['scene'].get('pip') != dispatch
                    or digest(dispatch_image) != intent['scene']['deck'].get('screenshot_sha256')
                    or not phases[1][0] <= positive.get(dispatch['frame_id'],-math.inf) <= phases[1][1]):
                reasons.append('pre-dispatch PiP pixels or verified Workshop scene differ')
            if not reasons:
                report.update(status='moving PiP clock measured',diagnostic_pass=True)
    except (OSError,KeyError,IndexError,ValueError,TypeError) as exc:
        reasons.append(str(exc))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--run',type=Path,help='folder containing the verified native export and phone log')
    options.add_argument('--image',type=Path,help='inspect one BGR screenshot for marker visibility and geometry')
    parser.add_argument('--feasibility',action='store_true',help='report visibility, clocks and motion without qualifying a run')
    args = parser.parse_args()
    if args.image:
        image = cv2.imread(str(args.image),cv2.IMREAD_COLOR)
        if image is None:
            parser.error('unreadable input image')
        print(json.dumps(dict(training_admission=False,status='single image',marker=decode_marker(image))))
        return 0
    result = analyze(args.run,feasibility=args.feasibility)
    print(json.dumps(result,allow_nan=False,indent=2))
    return 0 if result['diagnostic_pass'] or args.feasibility else 1


if __name__ == '__main__':
    raise SystemExit(main())
