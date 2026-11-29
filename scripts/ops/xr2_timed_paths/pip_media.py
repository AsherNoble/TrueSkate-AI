"""Check ordinary PiP video playback over verified game frames against a separate Metal clock."""
from pathlib import Path
import math
import uuid

import cv2
import numpy as np

from .acquisition_clock import digest, load, phone_log
from .game_witness import fit_bookends
from .pip_clock import (_anchor_images, _button_proof, _read_scenes, _scan_movie, _scene_crop, _validated_timeline,
                        decode_marker, game_scope, visual_game_scope)


def verify_asset(path, identity):
    from trueskate_ai.collection.native_video import native_frames
    if (identity.get('fps')!=60 or identity.get('frames')!=3600 or identity.get('first_code')!=1
            or digest(path)!=identity.get('sha256')):
        raise ValueError('signed helper and retained finite movie asset differ')
    count=0
    for stamp,frame in native_frames(path):
        if abs(stamp-count/60)>.51e-6:
            raise ValueError('media asset contains an unexpected original frame PTS')
        hit=decode_marker(frame.to_ndarray(format='bgr24'))
        count+=1
        if not hit or hit['frame_id']!=count:
            raise ValueError('media asset pixels do not encode the expected item frame')
    if count!=identity['frames']:
        raise ValueError('finite media asset has a different frame count')


def seconds(raw):
    if (len(raw)!=4 or not all(type(v) is int for v in raw) or raw[1]<=0
            or not raw[2]&1 or raw[2]&28 or raw[3]!=0):
        raise ValueError('invalid or discontinuous player CMTime')
    return raw[0]/raw[1]


def schedules(rows):
    valid=[]
    previous=0.
    for r in rows:
        if r.get('kind')!='pip_media_anchor':
            continue
        lo,hi=r['uptime_bracket_s']
        rate=r['rate']
        if not math.isfinite(lo+hi) or not 0<lo<=hi or lo<previous:
            raise ValueError('media anchor uptime brackets invalid or out of order')
        previous=hi
        if not valid and r['item_status']==0 and rate==0:
            continue  # AVPlayer may report .playing before its item is ready.
        if (r['item_status']!=1 or r['time_control']!=2 or r['status']!=0 or type(rate) not in (int,float)
                or not np.isfinite(rate) or not .999<=rate<=1.001):
            raise ValueError('invalid unpaused media timing anchor')
        now=seconds(r['host_now'])
        host=seconds(r['host_anchor'])
        item=seconds(r['item_anchor'])
        # Each anchor maps encoded item PTS to host time and independently brackets host-to-uptime.
        valid.append((lo,hi,host-item/rate+lo-now,host-item/rate+hi-now,1/rate))
    if len(valid)<2:
        raise ValueError('fewer than two running AVPlayer timebase observations')
    return np.asarray(valid)


def bookend_offsets(opening,closing):
    def offsets(frames):
        first={}
        for _,pts,code,presented,_ in frames:
            first.setdefault(code,1000*(presented-pts))
        return np.asarray(list(first.values()))
    a,b=offsets(opening),offsets(closing)
    return dict(closing_minus_opening_ms=float(np.median(b)-np.median(a)),
                worst_opposite_bookend_ms=float(max(np.max(np.abs(b-np.median(a))),np.max(np.abs(a-np.median(b))))))


def measure(found, pts, model, opening, closing, scope, anchors):
    rate=model['phone_seconds_per_video_second']
    phone=model['phone_origin_s']+(pts-model['native_origin_s'])*rate
    lo,hi=scope['first_frame'],scope['last_frame']
    if anchors[:,0].min()>phone[lo] or anchors[:,1].max()<phone[hi]:
        raise ValueError('recorded player timebase observations fail to bracket verified gameplay')
    spans=dict(opening=(opening[0][0],opening[-1][0]),game=(lo,hi),closing=(closing[0][0],closing[-1][0]))
    result={}
    for role,(first,last) in spans.items():
        frames=[r for r in found if first<=r['frame']<=last]
        edges=[]
        backwards=0
        moving_advances=0
        changed=set()
        longest_hold=0.
        hold=None
        for index,r in enumerate(frames):
            code=r['frame_id']
            if not 1<=code<=3600: raise ValueError('visible PiP code outside the packaged asset')
            if index==0 or code!=frames[index-1]['frame_id'] or r['frame']!=frames[index-1]['frame']+1:
                hold=r['pts_s']
            longest_hold=max(longest_hold,r['pts_s']-hold)
            if not index: continue
            old=frames[index-1]
            backwards+=int(code<old['frame_id'])
            if (r['frame']!=old['frame']+1 or code<=old['frame_id'] or r['pts_s']-old['pts_s']>.025):
                continue
            moving_advances+=bool(r.get('moving'))
            item=(code-1)/60.
            earliest=float(min(anchors[:,2]+item*anchors[:,4]))
            latest=float(max(anchors[:,3]+item*anchors[:,4]))
            predicted=float(phone[r['frame']])
            edges.append(dict(frame=r['frame'],item_code=code,original_native_pts_s=r['pts_s'],
                              schedule_uptime_s=[earliest,latest],native_uptime_s=predicted,
                              native_minus_nominal_ms=1000*(predicted-(earliest+latest)/2),
                              anchor_spread_ms=1000*(latest-earliest)))
            changed.add(min(2,3*(r['frame']-first)//max(1,last-first+1)))
        errors=[r['native_minus_nominal_ms'] for r in edges]
        result[role]=dict(first_frame=first,last_frame=last,visible_frames=len(frames),unique_codes=len({r['frame_id'] for r in frames}),
                          first_visible_frame=frames[0]['frame'] if frames else None,last_visible_frame=frames[-1]['frame'] if frames else None,
                          invisible_frames=last-first+1-len(frames),moving_advances=moving_advances,
                          adjacent_advances=len(edges),reversed_ids=backwards,longest_visible_hold_s=longest_hold,
                          advancing_thirds=sorted(changed),max_anchor_spread_ms=max((r['anchor_spread_ms'] for r in edges),default=None),
                          median_native_minus_schedule_ms=float(np.median(errors)) if errors else None,
                          max_abs_native_minus_schedule_ms=max(map(abs,errors),default=None),transitions=edges)
    return result


def analyze(folder):
    folder=Path(folder)
    out=dict(schema='xr2-pip-media-feasibility-v1',status='unqualified',training_admission=False,
             clock_evidence='AVPlayer item timebase schedule compared with independent main Metal bookends',reasons=[])
    try:
        if (folder/'push-intent.json').exists() or (folder/'push-response.json').exists():
            raise ValueError('media feasibility requires zero game gestures')
        uid,pts,sha=_validated_timeline(folder)
        out.update(recording_uuid=str(uid),native_movie_sha256=sha,native_frames=len(pts))
        stopped=load(folder/'stop.json')
        if uuid.UUID(stopped['uuid'])!=uid or stopped.get('confirmed') is not True:
            raise ValueError('native recorder did not confirm its own stop')
        _,rows=phone_log(folder)
        run=rows[0]['run']
        out['button_proof']=_button_proof(folder,uid,run,rows)
        controllers=[r for r in rows if r['kind']=='pip_state']
        out['controller_states']=[r['state'] for r in controllers]
        states=out['controller_states']
        if states.count('active')!=1 or states.count('stopped')!=1 or states.index('active')>=states.index('stopped'):
            out['reasons'].append('AVKit activation or stop unconfirmed')
        assets=[r for r in rows if r['kind']=='pip_media_asset']
        if len(assets)!=1 or any(r.get('source')!='bounded-avplayer' for r in controllers):
            raise ValueError('not a single ordinary media player source')
        if any(r['kind']=='pip_presented' for r in rows):
            raise ValueError('mixed Metal PiP and player scheduling evidence')
        verify_asset(folder/'pip-media-asset.mp4',assets[0])
        geom=[r for r in rows if r['kind']=='geometry' and r.get('height',0)>0]
        if not geom or any(abs(r['marker_top_fraction']-.72)>1e-6 for r in geom):
            raise ValueError('independent Metal strip geometry differs from the staged media calibration')
        scenes=_read_scenes(folder,uid,run)
        out['screenshots']=scenes
        roles=('game','game-end')
        if not all(k in scenes for k in roles) or not any(scenes[k] for k in roles):
            raise ValueError('both game screenshots and one independently decoded foreground media ID required')
        obscured=None
        scores={}
        if not all(scenes[k] for k in roles):
            clear=next(k for k in roles if scenes[k])
            role=next(k for k in roles if not scenes[k])
            clean=cv2.imread(str(folder/('pip-'+clear+'.png')))
            if scenes[clear]['window_box'][3]>=.45*clean.shape[0]:
                raise ValueError('unobscured reference cannot establish a separate lower game crop')
            crop=_scene_crop(cv2.imread(str(folder/('pip-'+role+'.png'))))
            if np.ptp(np.percentile(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),[10,90]))<12:
                raise ValueError('obscured foreground screenshot lacks distinct lower game pixels')
            scores[role]={}
            obscured=(crop,scores[role])
        found,_=_scan_movie(folder,pts,_anchor_images(folder,scenes),obscured_scene=obscured)
        out['decoded_frames']=len(found)
        if obscured is None:
            out['visually_bracketed_game']=visual_game_scope(folder,uid,run,pts,found)
        native,(saved,_,opening,closing,_)=fit_bookends(folder,5000,top_fraction=.72)
        if uuid.UUID(native['recording_uuid'])!=uid or not np.array_equal(saved,pts):
            raise ValueError('main Metal movie identity differs')
        model=native['marker_fit']
        out['main_marker_clock']=model
        out['main_marker_fixed_offset_check']=bookend_offsets(opening,closing)
        # A joint affine fit can conceal a one-refresh offset change between the
        # two physical bookends. Include their measured disagreement in scene bounds.
        pad=out['main_marker_fixed_offset_check']['worst_opposite_bookend_ms']
        scope=game_scope(folder,uid,run,pts,model,found,background_matches=scores,additional_time_pad_ms=pad)
        out['verified_game_interval']=scope
        anchors=schedules(rows)
        out['running_timebase_observations']=len(anchors)
        out['startup_item_not_ready_observations']=sum(r.get('kind')=='pip_media_anchor' and r.get('item_status')==0 for r in rows)
        phases=measure(found,pts,model,opening,closing,scope,anchors)
        out['phases']=phases
        game=phases['game']
        if all(phases[k]['transitions'] for k in ('opening','game','closing')):
            # Compare two file timelines directly. This measures neither physical display time
            # nor the offset between the player and the independent main Metal presentation.
            file_offsets={k:np.asarray([1000*(r['original_native_pts_s']-(r['item_code']-1)/60)
                                        for r in v['transitions']]) for k,v in phases.items()}
            file_medians={k:float(np.median(v)) for k,v in file_offsets.items()}
            def file_error(source,target):
                return float(max(np.abs(file_offsets[target]-file_medians[source])))
            out['native_and_item_pts_check']=dict(medians_ms=file_medians,
                worst_opposite_bookend_ms=max(file_error('opening','closing'),file_error('closing','opening')),
                worst_game_using_either_bookend_ms=max(file_error('opening','game'),file_error('closing','game')))
            def discrepancies(role,offset):
                return max(abs(r['native_minus_nominal_ms']-offset)+r['anchor_spread_ms']/2+
                           model['heldout_max_absolute_ms'] for r in phases[role]['transitions'])
            a=phases['opening']['median_native_minus_schedule_ms']
            b=phases['closing']['median_native_minus_schedule_ms']
            opposite=max(discrepancies('opening',b),discrepancies('closing',a))
            interior=max(discrepancies('game',a),discrepancies('game',b))
            out['fixed_schedule_offset_check']=dict(opening_median_ms=a,closing_median_ms=b,
                worst_opposite_bookend_ms=opposite,worst_game_using_either_bookend_ms=interior,
                within_5ms=max(opposite,interior)<=5.)
        if (game['advancing_thirds']!=[0,1,2] or game['adjacent_advances']<8 or game['reversed_ids']
                or game['longest_visible_hold_s']>.25):
            out['reasons'].append('media marker failed to advance throughout the verified game interval')
        if not out['reasons']:
            out['status']='coded video advanced over verified gameplay'
    except (OSError,KeyError,IndexError,ValueError,TypeError) as exc:
        out['reasons'].append(str(exc))
    return out
