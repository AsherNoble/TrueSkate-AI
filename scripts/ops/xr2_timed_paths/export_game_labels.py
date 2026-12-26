"""Export measured USB contacts only inside independently timed stock-game regions.

Run with the project environment: python -m xr2_timed_paths.export_game_labels
CAPTURE --receiver CALIBRATED_HELPER_DIR (PYTHONPATH=src:scripts/ops).
Repeat --receiver to include other qualifications of the same receiver setup.
The receiver reference measures qualified motion and USB-to-sample residuals.
When present, same-boot helper taps supply the stock run's sample-time estimate.
Both routes require independent in-game frame timing.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from trueskate_ai.collection.pico_training_schedule import SCHEMA as SCHEDULE
from trueskate_ai.control.pico_timed_path import VERSION, physical_step, STEP_US, verify_retimed_source
from trueskate_ai.idm.timed_contacts import SCHEMA, validate_labels
from .acquisition_clock import digest, load
from .analyze import PHONE_XY_TOLERANCE, analyze_trace, completed, contacts, delta_ms, expected, phone_contacts
from .clock_envelope import fit, phone_exchanges, read_lines, usb_exchanges
from .game_witness import MarkerFitError, fit_bookends, verify_game


def connected(rows):
    """All gestures in a connected overlap share the layout's qualification."""
    sets=[]
    end=-1
    for index,(finger,start,stop) in sorted(enumerate(rows),key=lambda v:v[1][1]):
        if start>=end:
            sets.append([])
        sets[-1].append(index)
        end=max(end,stop)
    return sets


def receiver_capabilities(folder, *, direct=False, expected_report_step_us=None):
    plan=load(folder/'plan.json')
    if expected_report_step_us is not None and physical_step(plan) != expected_report_step_us:
        raise ValueError('receiver qualification physical cadence differs from gameplay')
    if plan.get('target')!='standalone-touch-receiver':
        raise ValueError('receiver qualification must come from the signed native helper')
    verify_retimed_source(plan)
    checked=analyze_trace(folder)
    if not checked['usb_matches_schedule'] or not checked['raw_lifts_match']:
        raise ValueError('receiver qualification playback failed')
    by_id={r['id']:r for r in checked['observations']}
    gestures=plan['gestures']
    actual={c['gesture']['gesture_id']:c for c in source_contacts(load(folder/'receipts.json'),plan)}
    phone=phone_contacts(read_lines(folder/'phone.jsonl'),{})
    pclock=fit(phone_exchanges(folder/'phone-clock.jsonl'))
    bclock=fit(usb_exchanges([folder/'clock-preflight.json',folder/'clock-postflight.json']))
    groups=connected([(g['finger'],g['onset_ms'],g['onset_ms']+g['times_ms'][-1]) for g in gestures])
    profiles={}
    matched=[]
    measurements={}
    for group in groups:
        layout=tuple(sorted({gestures[i]['finger'] for i in group}))
        rows=[by_id[gestures[i]['gesture_id']] for i in group]
        target=profiles.setdefault(layout,dict(ok=True,time_us=[0,0],position_error=0.0,max_speed={}))
        if not all(r['phone_matched'] and r.get('all_usb_positions_resolved') for r in rows):
            target['ok']=False
            continue
        bounds=[r[k] for r in rows for k in ('sample_minus_usb_down_ms','sample_minus_usb_lift_ms')]
        for row in rows:
            c=actual[row['id']]
            previous=None
            observed=[]
            for r in phone[row['phone_id']]:
                xy=(r['x'],r['y'])
                if r['phase']!='ended' and xy!=previous:
                    observed.append((r['sample_uptime_s'],xy))
                    previous=xy
            if len(observed)!=len(c['path']):
                target['ok']=False
                continue
            for (stamp,xy),(_,t,x,y) in zip(observed,c['path']):
                error=math.dist(xy,(x/10000,y/10000))
                if error>PHONE_XY_TOLERANCE: target['ok']=False
                target['position_error']=max(target['position_error'],error)
                bounds.append(delta_ms(pclock,bclock,stamp,t))
            f=str(c['finger'])
            target['max_speed'][f]=max(target['max_speed'].get(f,0),path_speed(c['path']))
            if direct:
                pairs=[(s[1]/1e6, stamp) for s,(stamp,_) in zip(c['path'],observed,strict=True)]
                pairs.append((c['lift'][1]/1e6,phone[row['phone_id']][-1]['sample_uptime_s']))
                solo=all(other is c or other['lift'][1]<c['path'][0][1] or other['path'][0][1]>c['lift'][1]
                         for other in actual.values())
                matched.append((row['id'],solo,np.asarray(pairs)))
                measurements[row['id']]=(layout,f,path_speed(c['path']))
        target['time_us'][0]=min(target['time_us'][0],math.floor(min(b[0] for b in bounds)*1000))
        target['time_us'][1]=max(target['time_us'][1],math.ceil(max(b[1] for b in bounds)*1000))
        target['position_error']=max(target['position_error'],max(r['max_phone_to_nearest_usb_xy'] for r in rows))
    if direct:
        from .direct_touch_clock import score
        checked=score(matched,allow_insufficient=True)
        # Only trajectories withheld from the receiver clock fit qualify the
        # timing of moving samples. Two tap anchors alone cannot qualify a flick.
        for row in checked['gestures'] if checked else ():
            layout,track,speed=measurements[row['gesture']]
            measured=profiles[layout].setdefault('direct_motion',{})
            bound=measured.setdefault(track,dict(max_speed=0.,worst_residual_us=0))
            bound['max_speed']=max(bound['max_speed'],speed)
            bound['worst_residual_us']=max(bound['worst_residual_us'],math.ceil(row['worst_absolute_ms']*1000))
    return profiles


def path_speed(samples):
    if len(samples)<2: return 0.
    xy=np.asarray([s[2:] for s in samples],float)/10000
    dt=np.diff([s[1] for s in samples])/1e6
    return float(np.max(np.linalg.norm(np.diff(xy,axis=0),axis=1)/dt))


def source_contacts(ledger,plan):
    summary=ledger['summary']
    if (ledger.get('failed') or summary.get('status')!='passed' or physical_step(summary, require_version=True) != physical_step(plan) or
            not summary.get('timed_receipt_check',{}).get('matched')):
        raise ValueError('timed playback did not pass receipt verification')
    raw=ledger['execution_receipts']
    submitted=[r for r in raw if r['kind']=='Submission']
    if (len({r['session'] for r in submitted})!=1 or any(b['report_id']!=((a['report_id']+1)&0xffffffff)
            for a,b in zip(submitted,submitted[1:]))):
        raise ValueError('receipt sequence crosses sessions or has missing USB reports')
    reports=completed(raw)
    if (not len(reports)==summary['submitted']==summary['completed'] or
            any(r[0] for r in reports[0][2]+reports[-1][2])):
        raise ValueError('incomplete or unbounded full-state USB report ledger')
    actual=contacts(reports)
    prescribed=expected(plan, dict(summary,path_mode='timed'))
    gestures=sorted(plan['gestures'],key=lambda g:(g['onset_ms'],g['finger']))
    if not len(actual)==len(prescribed)==len(gestures):
        raise ValueError('actual contact count differs from plan')
    lifts={(r['board_us'],r['finger']):r for r in ledger['raw_lifts']}
    ids={r['board_us']:r['report_id'] for r in submitted}
    if len(lifts)!=len(actual) or len(lifts)!=len(ledger['raw_lifts']):
        raise ValueError('incomplete raw lift evidence')
    for a,p,g in zip(actual,prescribed,gestures,strict=True):
        if (not a['finger']==p['finger']==g['finger'] or len(p['path'])!=len(a['path']) or
                any(not 0<=ar[0]-pr[0]<=500 or ar[2:]!=pr[2:]
                    for ar,pr in zip(a['path'],p['path'])) or not 0<=a['lift'][0]-p['lift'][0]<=500):
            raise ValueError('timed contact state differs from issued trajectory')
        stamp,_,_,_=a['lift']
        lift=lifts.get((stamp,a['finger']))
        if (not lift or lift['report_id']!=ids[stamp] or
                (lift['x'],lift['y'])!=p['path'][-1][2:]):
            raise ValueError('raw HID lift does not match completed report')
        a['lift_xy']=[lift['x']/10000,lift['y']/10000]
        a['gesture']=g
    return actual


def map_usb(us,board,phone,model):
    if not board.covers(us/1e6):
        raise ValueError('USB time outside disarmed clock probes')
    lo,hi=board.bounds(us/1e6)
    a,b=phone.inverse(lo)[0],phone.inverse(hi)[1]
    if not phone.covers(a) or not phone.covers(b):
        raise ValueError('USB time outside independent phone clock coverage')
    return np.asarray([model['native_origin_s']+(t-model['phone_origin_s'])/model['phone_seconds_per_video_second']
                       for t in (a,b)])*1e6


def sample_bounds(us,clock,model,residual_us):
    board_s=us/1e6
    lo,hi=clock['supported_board_s']
    if not lo<=board_s<=hi:
        raise ValueError('USB sample outside same-boot touch anchors')
    sample_s=clock['phone_sample_origin_s']+(board_s-clock['board_origin_s'])*clock['slope']
    rate=model['phone_seconds_per_video_second']
    centre=1e6*(model['native_origin_s']+(sample_s-model['phone_origin_s'])/rate)
    return centre+np.array([-residual_us,residual_us])/rate


def subtract(intervals,holes):
    for lo,hi in sorted(holes):
        remaining=[]
        for a,b in intervals:
            if hi<a or lo>b:
                remaining.append([a,b])
            else:
                if a<lo-1: remaining.append([a,lo-1])
                if hi+1<b: remaining.append([hi+1,b])
        intervals=remaining
    return intervals


def merge(intervals):
    result=[]
    for a,b in sorted(intervals):
        if a>=b: continue
        if result and a<=result[-1][1]+1:
            result[-1][1]=max(result[-1][1],b)
        else:
            result.append([a,b])
    return result


ONE_REPORT = 'one-report-v1'


def position_budget(xy,receiver_error,max_xy,rule=None):
    """Largest position error a contact's timing uncertainty may cause.

    The Pico holds each position for one report. At 5 ms a contact faster than
    about 4 screens/s moves more than 2% per report, so the fixed budget refuses
    it however exact its timing is. ``one-report-v1`` also allows the contact's
    own largest report-to-report move; confusing two reports is still refused.
    """
    if rule is None:
        return max_xy
    if rule!=ONE_REPORT:
        raise ValueError('unknown position rule')
    step=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).max(initial=0))
    return max(max_xy,step+receiver_error+1e-9)


def project(actual,witness,board,phone,profiles,pts,max_time_us,max_xy,training_board_intervals,touch_clock=None,position_rule=None):
    model=witness['marker_fit']
    pts=np.rint(np.asarray(pts)*1e6).astype(np.int64)
    regions=[(math.ceil(r['native_start_s']*1e6),math.floor(r['native_end_s']*1e6),r['presentation_bound_s']*1e6)
             for r in witness['regions']]
    # A visual witness outside the dispatched training interval supplies no evidence
    # that every possible input was recorded there, even if the picture is static.
    windows=[(math.ceil(map_usb(lo,board,phone,model)[1]),math.floor(map_usb(hi,board,phone,model)[0]))
             for lo,hi in training_board_intervals]
    if touch_clock is not None:
        # Restrict both ends of advertised input coverage. The transfer error
        # is empirical and includes both stock taps and independent moving paths.
        stock_error=math.ceil(1000*max(touch_clock['worst_absolute_ms'],
                                       *map(abs,touch_clock['anchor_residuals_ms'])))
        movement_error=max((m['worst_residual_us'] for p in profiles.values()
                            for m in p.get('direct_motion',{}).values()),default=0)
        margin=stock_error+movement_error+max(e for _,_,e in regions)
        windows=[(max(a,math.ceil(sample_bounds(lo,touch_clock,model,margin)[1])),
                  min(b,math.floor(sample_bounds(hi,touch_clock,model,margin)[0])))
                 for (a,b),(lo,hi) in zip(windows,training_board_intervals,strict=True)]
    supported=merge([[max(a,lo),min(b,hi)] for a,b,_ in regions for lo,hi in windows])
    groups=connected([(a['finger'],a['path'][0][1],a['lift'][1]) for a in actual])
    holes,calibration,labels,refused=[],[],[],[]
    for group in groups:
        layout=tuple(sorted({actual[i]['finger'] for i in group}))
        profile=profiles.get(layout)
        for i in group:
            c=actual[i]
            samples=c['path']
            stamps=[s[1] for s in samples+[c['lift']]]
            bounds=np.asarray([map_usb(t,board,phone,model) for t in stamps])
            delay=profile['time_us'] if profile and profile['ok'] else [-max_time_us,max_time_us]
            rate=model['phone_seconds_per_video_second']
            envelope=bounds+np.asarray(delay)/rate
            centre=np.rint(bounds.mean(axis=1)).astype(np.int64)
            direct_motion=(profile or {}).get('direct_motion',{}).get(str(c['finger']))
            direct_supported=direct_motion is not None and path_speed(samples)<=direct_motion['max_speed']*1.001
            if touch_clock is not None and direct_supported and profile['ok']:
                error=stock_error+direct_motion['worst_residual_us']
                estimated=np.asarray([sample_bounds(t,touch_clock,model,error) for t in stamps])
                if np.any((estimated[:,0]>envelope[:,1]) | (estimated[:,1]<envelope[:,0])):
                    raise ValueError('same-boot sample estimate contradicts independent clock exchanges and receiver bounds')
                envelope=estimated
                centre=np.rint(estimated.mean(axis=1)).astype(np.int64)
            flag=c['gesture']['purpose']
            region_bounds=bounds if touch_clock is None else envelope
            relevant=[(a,b,e) for a,b,e in regions if a<=region_bounds[-1,1] and b>=region_bounds[0,0]]
            margin=max([e for _,_,e in relevant]+[model['all_unique_max_absolute_ms']*1000])
            if touch_clock is not None:
                margin/=rate
            lower=np.floor(envelope[:,0]-margin).astype(np.int64)
            upper=np.ceil(envelope[:,1]+margin).astype(np.int64)
            window=[int(lower[0]),int(upper[-1])]
            reason=None
            if flag!='training':
                reason='calibration'
                calibration.append(window)
            elif not profile or not profile['ok']:
                reason='unqualified contact combination'
            elif path_speed(samples)>profile['max_speed'].get(str(c['finger']),0)*1.001:
                reason='motion exceeds speed qualified on this track'
            elif touch_clock is not None and not direct_supported:
                reason='no independently checked sample clock at this speed and contact layout'
            elif not any(a<=window[0] and b>=window[1] for a,b in supported):
                reason='contact exceeds witnessed game region'
            elif np.max(np.maximum(centre-lower,upper-centre))>max_time_us:
                reason='time uncertainty exceeds budget'
            else:
                xy=np.asarray([[s[2]/10000,s[3]/10000] for s in samples])
                # Compare held XY to every position allowed by the time interval.
                loss=0.
                for k in range(len(samples)):
                    a=max(0,np.searchsorted(centre[:-1],lower[k],side='right')-1)
                    b=min(len(xy),np.searchsorted(centre[:-1],upper[k],side='right'))
                    loss=max(loss,float(np.linalg.norm(xy[a:b]-xy[k],axis=1).max(initial=0)))
                if loss+profile['position_error']>position_budget(xy,profile['position_error'],max_xy,position_rule): reason='spatiotemporal uncertainty exceeds position budget'
            if reason:
                holes.append(window)
                refused.append(dict(gesture=c['gesture']['gesture_id'],reason=reason))
                continue
            ranges=[[int(a),int(b)] for a,b in zip(lower,upper)]
            frame_ranges=np.searchsorted(pts,np.asarray(ranges),side='right')-1
            labels.append(dict(track=c['finger'],gesture_id=c['gesture']['gesture_id'],
                     role=c['gesture'].get('role','unknown'),down_us=int(centre[0]),up_us=int(centre[-1]),
                     down_interval_us=ranges[0],up_interval_us=ranges[-1],sample_intervals_us=ranges[:-1],
                     candidate_frame_ranges=frame_ranges.tolist(),lift_xy=c['lift_xy'],
                     samples=[[int(t),s[2]/10000,s[3]/10000] for t,s in zip(centre,samples)]))
    # A rejected contact must not turn into a false neutral label, even in overlap.
    intervals=subtract(supported,holes)
    while True:
        partial=[c for c in labels if not any(a<=c['down_interval_us'][0] and c['up_interval_us'][1]<=b for a,b in intervals)]
        if not partial: break
        labels=[c for c in labels if c not in partial]
        intervals=subtract(intervals,[(c['down_interval_us'][0],c['up_interval_us'][1]) for c in partial])
        refused.extend(dict(gesture=c['gesture_id'],reason='overlaps unsupported interval') for c in partial)
    return intervals,merge(calibration),labels,refused


def combine_profiles(captures):
    combined={}
    for capture in captures:
        for layout,observed in capture.items():
            profile=combined.setdefault(layout,dict(ok=True,time_us=[0,0],position_error=0.,max_speed={}))
            profile['ok'] &= observed['ok']
            profile['time_us'][0]=min(profile['time_us'][0],observed['time_us'][0])
            profile['time_us'][1]=max(profile['time_us'][1],observed['time_us'][1])
            profile['position_error']=max(profile['position_error'],observed['position_error'])
            for track,speed in observed['max_speed'].items():
                profile['max_speed'][track]=max(profile['max_speed'].get(track,0),speed)
            for track,values in observed.get('direct_motion',{}).items():
                by_track=profile.setdefault('direct_motion',{})
                if track in by_track:
                    previous=by_track[track]
                    by_track[track]={key:max(v,previous[key]) for key,v in values.items()}
                else:
                    by_track[track]=dict(values)
    return combined


def compute(folder,receiver,max_time_us=5000,max_xy=.02,additional_receivers=(),*,_verified_stock_witness=None,fresh_transfer=None,position_rule=None):
    if not 0<max_time_us<=5000 or not 0<max_xy<=.02:
        raise ValueError('clock or spatial error budget exceeds admission limits')
    if position_rule not in (None,ONE_REPORT):
        raise ValueError('unknown position rule')
    if any((folder/p).is_dir() for p in ('broadcast','switch-instruments')) and not all((folder/name).is_file() for name in
            ('native.mp4','capture.json','plan.json','receipts.json')):
        return dict(schema='pico-independent-video-clock-v1',status='withheld',
                    reason='display or broadcast diagnostic or incomplete stock recording'),None
    proof=dict(schema='pico-independent-video-clock-v1',status='withheld',
               receiver=os.path.relpath(receiver,folder),max_time_us=max_time_us,max_position_error=max_xy,
               video_sha256=digest(folder/'native.mp4'),receipts_sha256=digest(folder/'receipts.json'))
    if position_rule:
        proof['position_rule']=position_rule
    if additional_receivers:
        proof['additional_receivers']=[os.path.relpath(path,folder) for path in additional_receivers]
    plan=load(folder/'plan.json')
    if plan.get('schema')!=SCHEDULE or plan.get('target')=='standalone-touch-receiver':
        return proof|dict(reason='receiver or non-training recording'),None
    try:
        capture=load(folder/'capture.json')
        if capture.get('status')!='captured':
            raise ValueError('game capture is incomplete')
        scene=load(folder/'scene.json')
        from .replaykit.stock import MANIFEST, SOURCE, verify_stock
        from .frame_witness import cadence
        source_mode = capture.get('frame_witness_source')
        from trueskate_ai.collection.pico_training_schedule import CONTINUOUS_PROFILES
        if plan.get('timing_profile') in CONTINUOUS_PROFILES:
            # Only the current independent stock route can omit the historical
            # in-game optical calibration sweeps. The signed helper, board and
            # native/display evidence remain mandatory and are checked below.
            if source_mode!=cadence.SOURCE or capture.get('touch_anchors') is not True:
                raise ValueError('continuous stock plan requires independent display cadence and same-run touch anchors')
            from collect_timed_pico_capture import verify_plan
            verify_plan(plan)
        if source_mode==cadence.SOURCE:
            if any((folder/p).exists() for p in (MANIFEST,'broadcast','frame-witnesses.json')):
                raise ValueError('conflicting stock frame witness sources')
            options={}
            if fresh_transfer and plan.get('timing_profile')=='continuous-155s-stock-v1':
                options['fresh_transfer']=fresh_transfer
            witness=(cadence.verify_stock(folder,max_time_us,**options) if _verified_stock_witness is None
                     else _verified_stock_witness)
        elif (folder/cadence.MANIFEST).exists() or (folder/'switch-instruments').exists():
            raise ValueError('missing or conflicting stock display witness source')
        elif source_mode == SOURCE:
            witness = verify_stock(folder,max_time_us)
        elif source_mode or (folder/MANIFEST).exists() or (folder/'broadcast').exists():
            raise ValueError('missing or conflicting stock frame witness source')
        elif (folder/'frame-witnesses.json').exists():
            witness = verify_game(folder,max_time_us)
        else:
            bookends,_=fit_bookends(folder,max_time_us)
            return proof|dict(bookends=bookends,reason='no independent stock gameplay frame witnesses'),None
        board=fit(usb_exchanges([folder/'clock-preflight.json',folder/'clock-postflight.json']))
        phone=fit(phone_exchanges(folder/'phone-clock.jsonl'))
        if any(c.metrics['heldout_centerline_max_violation_ms']>.01 for c in (board,phone)):
            raise ValueError('independent clock exchange holdouts failed')
        clock_files=('phone-clock.jsonl','clock-preflight.json','clock-preflight.bin','clock-postflight.json','clock-postflight.bin')
        receiver_files=(*clock_files,'plan.json','player.json','receipts.json','phone.jsonl')
        touch_clock=None
        if capture.get('touch_anchors') or any((folder/p).exists() for p in ('touch-anchors.json','anchors-before','anchors-after')):
            from .direct_touch_clock import score_stock_brackets
            touch_clock=score_stock_brackets(folder)
            proof['touch_clock']=touch_clock
            files=['touch-anchors.json','recording.json','capture.json']
            files.extend(f'{part}/{name}' for part in ('anchors-before','anchors-after') for name in receiver_files)
            proof['touch_anchor_raw_sha256']={name:digest(folder/name) for name in files}
        step=physical_step(plan)
        verify_retimed_source(plan)
        capabilities=combine_profiles(receiver_capabilities(path,direct=touch_clock is not None,
                                      expected_report_step_us=step) for path in (receiver,*additional_receivers))
        ledger=load(folder/'receipts.json')
        actual=source_contacts(ledger,plan)
        summary=ledger['summary']
        origin=summary['gesture_origin_board_us']
        completed_times=[r['board_us'] for r in ledger['execution_receipts'] if r['kind']=='Completion']
        spans=[(max(completed_times[0],origin+round(lo*1000)),min(completed_times[-1],origin+round(hi*1000)))
               for lo,hi in plan['scheduled_training_intervals_ms']]
        if not spans or any(lo>=hi for lo,hi in spans):
            raise ValueError('no supported training span inside successful USB delivery')
        intervals,cal,rows,refused=project(actual,witness,board,phone,capabilities,load(folder/'native_pts.json'),
                                            max_time_us,max_xy,spans,touch_clock,position_rule)
        proof['raw_clock_sha256']={name:digest(folder/name) for name in (*clock_files,'plan.json','marker-bookends.json','native_pts.json')}
        proof['receiver_raw_sha256']={name:digest(receiver/name) for name in receiver_files}
        if additional_receivers:
            proof['additional_receiver_raw_sha256']=[
                {name:digest(path/name) for name in receiver_files} for path in additional_receivers]
        proof.update(witness=witness,board_clock=board.metrics,phone_clock=phone.metrics,
                     receiver_profile={','.join(map(str,k)):v for k,v in capabilities.items()},refused=refused)
        if not rows:
            raise ValueError('no contacts with full independent support')
        if step != STEP_US:
            proof.update(report_step_us=step, trajectory_version=plan['trajectory_version'])
        proof['status']='passed'
        source=dict(kind='pico-usb-completion',admission='passed',park=scene['park']['park'],
                    calibration_intervals_us=cal,video_sha256=proof['video_sha256'],receipts_sha256=proof['receipts_sha256'],
                    clock_evidence_sha256=hashlib.sha256(serialize(proof)).hexdigest())
        if step != STEP_US:
            source.update(report_step_us=step, trajectory_version=plan['trajectory_version'],
                          source_report_step_us=plan['source_report_step_us'],
                          source_trajectory_version=plan['source_trajectory_version'],
                          source_plan_sha256=plan['source_plan_sha256'])
        if 'skateboard' in scene:
            from trueskate_ai.collection.skateboards import validate_slot, verify_selection
            source['skateboard'] = validate_slot(scene['skateboard']['id'])
            verify_selection(folder,scene,source['park'],source['skateboard'])
            if scene['park'].get('idle_navigation_allowed') is True:
                from trueskate_ai.collection.skateboards import PARKS
                from collect_timed_pico_capture import verify_plan
                if source['park'] not in PARKS:
                    raise ValueError('idle navigation allowance requires a named recursive park')
                verify_plan(plan)
                source['idle_navigation_allowed']=True
        else:
            source['deck'] = scene['deck']['id']
        if touch_clock is not None:
            source['sample_clock']='UIKit sample time estimated from same-boot helper taps'
        roles=[{c['role'] for c in rows if c['track']==f}=={r} for f,r in enumerate(('index','middle'))]
        labels=dict(schema=SCHEMA,timebase='native-video-us',source=source,tracks_known=[True]*3,roles_known=roles,
                    contacts=rows,valid_intervals_us=intervals)
        return proof,validate_labels(labels)
    except (ValueError,FileNotFoundError,KeyError,IndexError) as e:
        if (isinstance(e,MarkerFitError) and fresh_transfer
                and plan.get('timing_profile')=='continuous-155s-stock-v1'):
            # Optional context must never obscure or change a refusal.
            try:
                detail=e.diagnostic()
                if detail:
                    serialize(detail)
                    proof['marker_diagnostic']=detail
            except (KeyError,TypeError,ValueError,ArithmeticError,IndexError):
                pass
        return proof|dict(status='withheld',reason=str(e)),None


def serialize(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()


def verify_export(folder):
    folder=Path(folder).resolve()
    saved=load(folder/'clock-evidence.json')
    if saved.get('status') != 'passed':
        raise ValueError('cannot reproduce admission from withheld clock evidence')
    additional=[(folder/path).resolve() for path in saved.get('additional_receivers',[])]
    from .frame_witness import stock_cache
    cache=stock_cache.context(folder,saved['max_time_us'])
    witness=stock_cache.read(cache,saved.get('witness'))
    proof,labels=compute(folder,(folder/saved['receiver']).resolve(),saved['max_time_us'],saved['max_position_error'],additional,
                         _verified_stock_witness=witness,position_rule=saved.get('position_rule'))
    if (not labels or (folder/'clock-evidence.json').read_bytes()!=serialize(proof) or
            (folder/'labels.json').read_bytes()!=serialize(labels)):
        raise ValueError('export does not reproduce independently verified game evidence')
    if witness is not None and not stock_cache.unchanged(cache):
        raise ValueError('stock frame witness source changed during cached verification')
    if witness is None:
        stock_cache.write(cache,proof.get('witness'))
    return labels


def publish(folder,receiver,max_time_us,max_xy,additional_receivers=(),*,fresh_transfer=None,position_rule=None):
    from .frame_witness import stock_cache
    cache=stock_cache.context(folder,max_time_us)
    options={}
    protected=('clock-evidence.json','labels.json','admission.json','worker-registration.json')
    if fresh_transfer and not any(os.path.lexists(folder/name) for name in protected):
        options['fresh_transfer']=fresh_transfer
    proof,labels=compute(folder,receiver,max_time_us,max_xy,additional_receivers,position_rule=position_rule,**options)
    names=[('clock-evidence.json',proof)]+([('labels.json',labels)] if labels else [])
    with (folder/'.clock-export.lock').open('a') as lock, tempfile.TemporaryDirectory(dir=folder) as work:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if options and any(os.path.lexists(folder/name) for name in protected):
            raise ValueError('another clock or admission record appeared during fresh publication')
        if not labels and (folder/'labels.json').exists():
            raise ValueError('existing admitted labels conflict with newly withheld evidence')
        for name,value in names:
            path=folder/name
            if path.exists() and path.read_bytes()!=serialize(value):
                prior=load(path)
                if (name!='clock-evidence.json' or prior.get('status')!='withheld' or
                        any(prior.get(key)!=proof[key] for key in ('video_sha256','receipts_sha256'))):
                    raise ValueError('conflicting previous export: '+name)
            (Path(work)/name).write_bytes(serialize(value))
        # Publish the admissible clock report last. Recovery can complete an identical
        # labels write if the process stopped between these two atomic renames.
        for name,_ in reversed(names):
            (Path(work)/name).replace(folder/name)
    if proof['status']=='passed':
        stock_cache.write(cache,proof.get('witness'))
    else:
        # No pack follows a withheld proof; drop its recorded decode now.
        from trueskate_ai.collection import native_decode_cache
        native_decode_cache.discard(folder)
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--receiver',type=Path,required=True,action='append',
                   help='signed helper capture; repeat for additional runs on the same setup')
    p.add_argument('--max-time-us',type=int,default=5000)
    p.add_argument('--max-position-error',type=float,default=.02)
    p.add_argument('--position-rule',choices=(ONE_REPORT,),help='let fast contacts err by one Pico report of movement')
    a=p.parse_args()
    receiver,*additional=[path.resolve() for path in a.receiver]
    result=publish(a.folder.resolve(),receiver,a.max_time_us,a.max_position_error,additional,position_rule=a.position_rule)
    print(json.dumps({k:result.get(k) for k in ('status','reason')}))
    raise SystemExit(0 if result['status']=='passed' else 2)
