"""Evidence-bounded recording clocks. No per-gesture correction or extrapolation."""
from __future__ import annotations
import json
import numpy as np

VERSION = 'pico-timing-regions-v1'


def scan_change(rows):
    """Median/L1 scan; transients remain in residual diagnostics, never deleted."""
    rows = sorted(rows, key=lambda r: r['video_s'])
    values = np.array([r['offset_s'] for r in rows])
    if len(values) < 6:
        return None
    baseline = np.abs(values - np.median(values))
    candidates = []
    for k in range(3, len(rows)-2):
        a, b = values[:k], values[k:]
        ma, mb = np.median(a), np.median(b)
        ra, rb = np.abs(a-ma), np.abs(b-mb)
        residual = np.r_[ra, rb]
        jump = abs(mb-ma)
        reduction = 1 - np.median(residual)/max(np.median(baseline), 1e-12)
        local_a,local_b=a[-3:],b[:3]
        local_jump=abs(np.median(local_b)-np.median(local_a))
        local_noise=max(np.median(abs(local_a-np.median(local_a))),np.median(abs(local_b-np.median(local_b))))
        if (local_jump > .010+1e-9 and local_jump > 3*local_noise+1e-9
                and rows[k-1]['video_s'] < rows[k]['video_s'] and jump > .010+1e-9
                and jump > 3*max(np.median(ra), np.median(rb))+1e-9 and reduction >= .40
                and residual.sum() < baseline.sum()):
            candidates.append((residual.sum(), k, reduction, mb-ma, residual))
    if not candidates:
        return None
    _, k, reduction, jump, residual = min(candidates, key=lambda c: c[:2])
    return dict(index=k, video_interval_s=[rows[k-1]['video_s'], rows[k]['video_s']],
                board_interval_s=[rows[k-1]['board_s'], rows[k]['board_s']],
                after_frame=rows[k-1].get('frame'), jump_ms=float(jump*1000),
                median_residual_reduction=float(reduction),
                residual_ms=(residual*1000).tolist())


def _tracks(rows, drift):
    groups = {}
    for r in rows: groups.setdefault(r['gesture'], []).append(r)
    tracks, rejected, diagnostics = [], [], []
    for g, members in groups.items():
        members = sorted(members, key=lambda r:r['video_s'])
        vt = np.array([r['video_s'] for r in members])
        bt = np.array([r['board_s'] for r in members])
        offsets = np.array([r['offset_s'] for r in members])
        median = float(np.median(offsets))
        span = float(vt[-1]-vt[0])
        progression = float((bt[-1]-bt[0])*(1+drift)/span) if span else 0.
        p90 = float(np.percentile(np.abs(offsets-median),90))
        valid = (len(vt)>=3 and span>=2/60-.002 and np.all(np.diff(vt)>0)
                 and np.all(np.diff(bt)>0) and abs(progression-1)<=.20 and p90<=.015)
        diagnostics.append(dict(gesture=g, observations=len(vt), span_s=span,
                                progression_ratio=progression, p90_observation_residual_ms=p90*1000))
        if valid:
            tracks.append(dict(gesture=g, offset_s=median, video_s=float(np.median(vt)),
                               board_s=float(np.median(bt)), rows=members))
        else:
            rejected.extend(dict(gesture=g, frame=r.get('frame'), reason='track consistency/progression') for r in members)
    return tracks, rejected, diagnostics


def _region(tracks):
    values = np.array([r['offset_s'] for r in tracks])
    residual = [abs(v-np.median(np.delete(values,i))) for i,v in enumerate(values)]
    rows = [r for t in tracks for r in t['rows']]
    observation_errors = [abs(r['offset_s']-np.median([t['offset_s'] for t in tracks if t['gesture']!=r['gesture']])) for r in rows]
    return dict(offset_s=float(np.median(values)),
                board_start_s=min(r['board_s'] for r in rows), board_end_s=max(r['board_s'] for r in rows),
                anchor_gestures=[t['gesture'] for t in tracks],
                empirical_error=dict(unit='seconds', statistic='leave-one-gesture-out median offset; conditional on detected regions',
                    gestures=len(tracks), observations=len(rows), p90_s=float(np.percentile(residual,90)),
                    max_s=float(max(residual)), residuals_s=list(map(float,residual)),
                    observation_p90_s=float(np.percentile(observation_errors,90)),
                    observation_max_s=float(max(observation_errors))))


def fit_regions(observations, *, min_gestures=8, duration_s=None, drift=0.):
    min_gestures=max(4,min_gestures)
    result = dict(ok=False, reason='insufficient timing evidence', alignment_version=VERSION,
                  drift=drift, regions=[], excluded_intervals=[], contradictory_tracks=[],
                  rejected_observations=[], gestures=0, observations=len(observations))
    if (not np.isfinite(drift) or 1+drift<=0 or not observations
            or any(not np.isfinite([r.get(k,np.nan) for k in ('offset_s','video_s','board_s')]).all()
                   or 'gesture' not in r for r in observations)):
        return result | dict(reason='non-finite or missing observation evidence')
    groups = {}
    for r in observations: groups.setdefault(r['gesture'], []).append(r)
    changes = []
    for g, rows in groups.items():
        ordered = sorted(rows,key=lambda r:r['video_s'])
        # Static/background fits cannot supply clock-change evidence.
        if np.all(np.diff([r['board_s'] for r in ordered])>0):
            change = scan_change(ordered)
            if change:
                changes.append(change | dict(gesture=g))
    tracks, rejected, diagnostics = _tracks(observations,drift)
    result.update(track_diagnostics=diagnostics, rejected_observations=rejected,
                  eligible_gestures=sum(d['observations']>=3 and d['span_s']>=2/60-.002 for d in diagnostics),
                  observed_gestures=len(groups), contradictory_tracks=changes)
    tracks.sort(key=lambda r:r['video_s'])
    global_change = scan_change(tracks)
    if global_change:
        k=global_change['index']
        before=tracks[k-1]['rows'][-1];after=tracks[k]['rows'][0]
        global_change['video_interval_s']=[before['video_s'],after['video_s']]
        global_change['board_interval_s']=[before['board_s'],after['board_s']]
    # An internal track gives tighter evidence bounds than gesture medians.
    candidates = changes or ([global_change] if global_change else [])
    if len(candidates)>1:
        lo=max(c['video_interval_s'][0] for c in candidates)
        hi=min(c['video_interval_s'][1] for c in candidates)
        if lo>=hi: return result | dict(reason='multiple timing changes exceed two-region model')
    if candidates:
        change=min(candidates,key=lambda c:c['video_interval_s'][1]-c['video_interval_s'][0])
        lo,hi=change['video_interval_s']
        parts=[[r for r in observations if r['video_s']<=lo],
               [r for r in observations if r['video_s']>=hi]]
        pieces=[sorted(_tracks(part,drift)[0],key=lambda r:r['video_s']) for part in parts]
        if any(len(p)<4 for p in pieces):
            return result | dict(reason='fewer than four independent anchors in a timing region')
        # Recursively inspect both sides, but never fit a third region.
        if any(scan_change(p) or any(scan_change(p[k:k+6]) for k in range(len(p)-5))
               or any(scan_change(t['rows']) for t in p) for p in pieces):
            return result | dict(reason='multiple timing changes exceed two-region model')
        regions=[_region(p) for p in pieces]
        # Compare held-out gesture predictions on identical observations. A gesture
        # straddling the boundary is removed from BOTH regions in its fold.
        errors_one=[]; errors_two=[]
        all_ids=set(r['gesture'] for p in pieces for r in p)
        for g in all_ids:
            other=[r['offset_s'] for p in pieces for r in p if r['gesture']!=g]
            for p in pieces:
                for r in p:
                    if r['gesture']==g:
                        errors_one.append(abs(r['offset_s']-np.median(other)))
                        errors_two.append(abs(r['offset_s']-np.median([t['offset_s'] for t in p if t['gesture']!=g])))
        improvement=1-np.mean(errors_two)/max(np.mean(errors_one),1e-12)
        result['logo_prediction_improvement']=float(improvement)
        if improvement<.40:
            return result | dict(reason='sustained change lacks 40% held-out prediction improvement')
        result['excluded_intervals']=[dict(video_s=[lo,hi], board_s=change['board_interval_s'], reason='evidence-bounded timing change')]
    else:
        # Outlying tracks remain diagnostic; a minority cannot dictate the clock.
        centre=np.median([t['offset_s'] for t in tracks]) if tracks else 0.
        retained=[t for t in tracks if abs(t['offset_s']-centre)<=.025]
        for t in tracks:
            if t not in retained:
                result['rejected_observations'].append(dict(gesture=t['gesture'],reason='25ms gesture outlier'))
        fraction=len(retained)/max(1,result['eligible_gestures'])
        result.update(gestures=len(retained),retained_fraction=fraction)
        if len(retained)<min_gestures: return result | dict(reason='too few agreeing moving gestures')
        if fraction<.8: return result | dict(reason='fewer than 80% retained anchor gestures')
        regions=[_region(retained)]
    # Recording-third evidence is retained; support still ends at the anchors.
    used=[r for p in (pieces if candidates else [retained]) for t in p for r in t['rows']]
    covered=sorted(set(min(2,int(r['video_s']/duration_s*3)) for r in used)) if duration_s and duration_s>0 else []
    result['coverage_thirds']=covered
    if covered!=[0,1,2]: return result | dict(reason='missing recording-third coverage')
    if any(r['empirical_error']['p90_s']>.015 for r in regions):
        return result | dict(reason='region held-out prediction error exceeds 15ms')
    if candidates:
        result['rejected_observations']=[r for part in parts for r in _tracks(part,drift)[1]]
        fraction=len(set(r['gesture'] for r in used))/max(1,result['eligible_gestures'])
        result['retained_fraction']=fraction
        if fraction<.8: return result | dict(reason='fewer than 80% retained anchor gestures')
    for i,r in enumerate(regions):
        r.update(id=i, video_start_s=r['board_start_s']*(1+drift)+r['offset_s'],
                 video_end_s=r['board_end_s']*(1+drift)+r['offset_s'])
    if len(regions)==2 and (regions[0]['board_end_s']>=regions[1]['board_start_s']
                            or regions[0]['video_end_s']>=regions[1]['video_start_s']):
        return result | dict(reason='overlapping or nonmonotonic timing regions')
    return result | dict(ok=True, reason='ok', regions=regions, gestures=len(set(r['gesture'] for r in used)),
                         offset_s=regions[0]['offset_s'])


def map_times(board_s, mapping):
    times=np.asarray(board_s,float); shown=np.full(times.shape,np.nan); ids=np.full(times.shape,-1,int)
    for r in mapping['regions']:
        mask=(times>=r['board_start_s']) & (times<=r['board_end_s'])
        shown[mask]=times[mask]*(1+mapping['drift'])+r['offset_s']; ids[mask]=r['id']
    for interval in mapping['excluded_intervals']:
        mask=(times>=interval['board_s'][0]) & (times<=interval['board_s'][1])
        shown[mask]=np.nan;ids[mask]=-1
    return shown,ids


def mapped_payload(seconds, states, contacts, pts, mapping, *, spatial_evidence=None):
    """One mapping for frames, paths and events. Unsupported states are finite zeros."""
    if not mapping['ok']: raise ValueError(mapping['reason'])
    kt,kid=map_times(seconds,mapping)
    mapped_contacts=[]; excluded_contacts=[]
    for finger,down,up in contacts:
        event,ids=map_times([down,up],mapping)
        if ids[0]<0 or ids[0]!=ids[1]:
            excluded_contacts.append([float(finger),float(down),float(up)])
        else: mapped_contacts.append([finger,*event])
    out=np.zeros((len(pts),2,3),np.float32);valid=np.zeros(len(pts),bool);frame_region=np.full(len(pts),-1,int)
    for r in mapping['regions']:
        select=(kid==r['id']);t=kt[select];s=states[select]
        if len(t)<2: continue
        mask=(pts>=t[0]) & (pts<=t[-1])
        for interval in mapping['excluded_intervals']:
            mask &= ~((pts>=interval['video_s'][0]) & (pts<=interval['video_s'][1]))
        for _,down,up in excluded_contacts:
            # Mask every possible projection of the complete crossing contact.
            a=down*(1+mapping['drift'])+min(q['offset_s'] for q in mapping['regions'])
            b=up*(1+mapping['drift'])+max(q['offset_s'] for q in mapping['regions'])
            mask &= ~((pts>=a)&(pts<=b))
        frames=np.flatnonzero(mask); left=np.searchsorted(np.round(t,9),np.round(pts[frames],9),side='right')-1
        left=np.clip(left,0,len(t)-1);out[frames]=s[left]
        for f in (0,1):
            right=np.minimum(left+1,len(t)-1)
            moving=(s[left,f,0]==1)&(s[right,f,0]==1)&(t[right]>t[left])
            a=left[moving];b=right[moving];ix=frames[moving]
            w=(pts[ix]-t[a])/(t[b]-t[a])
            out[ix,f,1:]=s[a,f,1:]+w[:,None]*(s[b,f,1:]-s[a,f,1:])
        valid[frames]=True;frame_region[frames]=r['id']
    out[out[:,:,0]==0]=0
    kept=kid>=0
    # Full board-time knots are retained; mapped path knots are supported only.
    return dict(states=out,video_s=np.asarray(pts),frame_valid=valid,frame_region=frame_region,
                source_board_s=seconds,source_states=states,source_contacts=contacts,
                knot_video_s=kt[kept],knot_states=states[kept],knot_region=kid[kept],
                contacts=np.asarray(mapped_contacts,float).reshape(-1,3),
                excluded_contacts=np.asarray(excluded_contacts,float).reshape(-1,3),
                alignment_version=VERSION,alignment_json=json.dumps(mapping,sort_keys=True),
                spatial_evidence_json=json.dumps(spatial_evidence,sort_keys=True))
