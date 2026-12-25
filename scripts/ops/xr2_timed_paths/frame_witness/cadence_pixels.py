"""Match nonperiodic stock game presentation gaps against original native movie frames."""
from collections import defaultdict

import cv2
import numpy as np


def scenery_differences(frames):
    patches=[(.10,.36,.29,.48),(.65,.90,.29,.48),(.10,.36,.58,.80),(.65,.90,.58,.80)]
    h,w=frames.shape[1:]
    values=[]
    for x0,x1,y0,y1 in patches:
        roi=frames[:,round(y0*h):round(y1*h),round(x0*w):round(x1*w)]
        means=[]
        for k in range(0,len(roi)-1,96):
            a=roi[k:k+97].astype(np.int16)
            means.extend(abs(np.diff(a,axis=0)).mean(axis=(1,2)))
        values.append(means)
    return np.asarray(values).T


def layout_matches(frame,reference):
    # Five separated controls across the toolbar and one persistent left HUD
    # distinguish a settled game from the shrinking/sliding app-switch snapshot.
    rects=[(0,13,28,44),(34,13,73,44),(74,13,113,44),(120,13,161,44),(170,13,207,44),(0,72,28,130)]
    if frame.shape!=(448,207) or reference.shape!=frame.shape:
        raise ValueError('unexpected game reference geometry')
    scores=[]
    for x,y,b,r in rects:
        a=cv2.Laplacian(frame[y:r,x:b],cv2.CV_32F)
        ref=cv2.Laplacian(reference[y:r,x:b],cv2.CV_32F)
        score=0 if min(a.std(),ref.std())<1 else float(cv2.matchTemplate(a,ref,cv2.TM_CCOEFF_NORMED)[0,0])
        scores.append(score)
    return sum(v>=.7 for v in scores[:5])>=3 and scores[-1]>=.7


def associate(pts,physical,physical_holds,delta,scene_ok):
    pts=np.asarray(pts,float)
    physical=np.asarray(physical,float)
    delta=np.asarray(delta,float)
    if (len(pts)<4 or len(physical)<4 or delta.shape!=(len(pts)-1,4)
            or not all(np.isfinite(a).all() for a in (pts,physical,delta))
            or min(np.diff(pts))<=0 or min(np.diff(physical))<=0):
        raise ValueError('invalid native changes or game presentation timestamps')
    period=float(np.median(np.diff(physical)))
    if not .014<=period<=.019:
        raise ValueError('expected measured 60 Hz display cadence')
    def ticks(times):
        dt=np.diff(times)
        steps=np.rint(dt/period).astype(int)
        return np.where((steps>=1)&(abs(steps*period-dt)<=.0045),steps,0)
    native_steps,game_steps=ticks(pts),ticks(physical)
    motion=(delta>=.65).sum(axis=1)>=3
    gaps=np.flatnonzero((native_steps>=2)&(native_steps<=12))
    support=defaultdict(list)
    for j in physical_holds:
        for k in gaps[native_steps[gaps]==game_steps[j]]:
            k=int(k)
            if (k>0 and k+2<len(pts) and motion[k-1:k+2].all()
                    and scene_ok(k) and scene_ok(k+1)):
                support[k-j].append((k,j))
    choices=[]
    for shift,anchors in support.items():
        if len({int(native_steps[k]) for k,j in anchors})<2:
            continue
        lo,hi=min(j for k,j in anchors),max(j for k,j in anchors)
        if not np.array_equal(game_steps[lo:hi+1],native_steps[lo+shift:hi+shift+1]):
            continue
        choices.append((shift,anchors,lo,hi+1))
    if len(choices)!=1:
        raise ValueError(f'expected one distinctive moving-game display alignment, observed {len(choices)}')
    shift,anchors,left,right=choices[0]
    while (left>0 and left+shift>0 and game_steps[left-1]>0
           and game_steps[left-1]==native_steps[left+shift-1]):
        left-=1
    while (right<len(game_steps) and right+shift<len(native_steps)
           and game_steps[right]>0 and game_steps[right]==native_steps[right+shift]):
        right+=1
    indices=np.arange(left,right+1)
    matched=indices+shift
    # The two actual edges of every distinctive hold set the origin. All other
    # physical game presentations independently check the native timestamp fit.
    offsets=np.asarray([[physical[j]-pts[k],physical[j+1]-pts[k+1]] for k,j in anchors])
    offset=float(np.median(offsets))
    cross=max(abs(v-float(np.median(np.delete(offsets,i,axis=0)))) for i,row in enumerate(offsets) for v in row)
    err=np.abs(pts[matched]+offset-physical[indices])
    return dict(shift=int(shift),first=int(matched[0]),last=int(matched[-1]),first_game=int(indices[0]),
                last_game=int(indices[-1]),offset_s=offset,period_s=period,
                max_difference_ms=float(max(err)*1000),opposite_anchor_ms=float(cross*1000),
                anchors=[dict(native_frame=k,game_index=j,refreshes=int(game_steps[j])) for k,j in anchors])


def extend_anchored_match(pts, physical, match, max_residual_s):
    """Continue an already unique anchored affine clock without pairing extra frames.

    Every additional native timestamp needs exactly one fresh physical drawable
    within the same uncertainty budget. Skips do not move or refit the anchor;
    both missing and extra frame spans split support, even if native PTS are
    nominally consecutive. Trailing unmatched frames are never included.
    """
    pts=np.asarray(pts,float)
    physical=np.asarray(physical,float)
    offset=match['offset_s']
    if not 0<max_residual_s<=.005:
        raise ValueError('anchored extension exceeds physical residual budget')
    previous_native,previous_game=match['last'],match['last_game']
    pending=[]
    excluded=[]
    split_before=[]
    worst=match['max_difference_ms']/1000
    for k in range(previous_native+1,len(pts)):
        t=pts[k]+offset
        if t>physical[-1]+max_residual_s:
            break
        left=int(np.searchsorted(physical,t-max_residual_s,side='left'))
        right=int(np.searchsorted(physical,t+max_residual_s,side='right'))
        if right==left:
            pending.append(k)
            continue
        if right-left!=1 or left<=previous_game:
            # Never choose between multiple possible matches, or reuse a
            # physical presentation. Preserve only the already proven prefix.
            break
        j=int(left)
        if pending or j!=previous_game+1:
            split_before.append(k)
        excluded.extend(pending)
        pending=[]
        previous_native,previous_game=k,j
        worst=max(worst,abs(t-physical[j]))
    if previous_native==match['last']:
        return match
    return dict(match,last=previous_native,last_game=previous_game,max_difference_ms=worst*1000,
                excluded_native_frames=excluded,split_before_native_frames=split_before,
                extension='unique-injective-anchored-physical-timestamps')


def extend_anchored_match_bidirectional(pts, physical, match, max_residual_s):
    """Prove fresh timestamps on *both* sides of the original unique anchor fit.

    Same fixed offset and budget as forward-only historical extension; every
    added frame must have one distinct monotonic physical counterpart. A
    skipped movie/physical index splits the supported region in either direction.
    """
    forward=extend_anchored_match(pts,physical,match,max_residual_s)
    pts=np.asarray(pts,float); physical=np.asarray(physical,float)
    previous_native,previous_game=match['first'],match['first_game']
    offset=match['offset_s']
    pending=[]
    excluded=list(forward.get('excluded_native_frames',[]))
    split_before=list(forward.get('split_before_native_frames',[]))
    worst=forward['max_difference_ms']/1000
    for k in range(previous_native-1,-1,-1):
        t=pts[k]+offset
        if t<physical[0]-max_residual_s:
            break
        left=int(np.searchsorted(physical,t-max_residual_s,side='left'))
        right=int(np.searchsorted(physical,t+max_residual_s,side='right'))
        if right==left:
            pending.append(k)
            continue
        if right-left!=1 or left>=previous_game:
            # Ambiguity or reused physical swap ends this direction only.
            break
        j=left
        if pending or j!=previous_game-1:
            # In reverse traversal the already-matched higher movie index
            # starts the next supported region in forward playback order.
            split_before.append(previous_native)
        excluded.extend(pending); pending=[]
        previous_native,previous_game=k,j
        worst=max(worst,abs(t-physical[j]))
    if previous_native==match['first'] and forward['last']==match['last']:
        return match
    return dict(forward,first=previous_native,first_game=previous_game,max_difference_ms=worst*1000,
                excluded_native_frames=sorted(excluded),split_before_native_frames=sorted(set(split_before)),
                extension='unique-injective-anchored-physical-timestamps-bidirectional')


def irregular_anchor_pattern(anchors):
    """Translational fingerprint: differing hold lengths or nonuniform spacing."""
    times=sorted(row['game_index'] for row in anchors)
    return (len({row['refreshes'] for row in anchors})>=2 or
            len(times)>=3 and len(set(np.diff(times)))>=2)


def _phase_intervals(pts,physical,hold_bounds,max_residual_s,motion,eligible_holds):
    """Enumerate feasible clock offsets using exactly the same arithmetic in both paths."""
    period=float(np.median(np.diff(physical)))
    if not .014<=period<=.019:
        raise ValueError('expected measured 60 Hz display cadence')
    def ticks(t):
        d=np.diff(t); n=np.rint(d/period).astype(int)
        return np.where((n>=1)&(abs(n*period-d)<=.0045),n,0)
    ns,gs=ticks(pts),ticks(physical)
    gaps=np.flatnonzero((ns>=2)&(ns<=12))
    # Bound the speculative cross product. Full matching always has motion
    # evidence and still enumerates every possible pair.
    if motion is None and len(gaps)*len(hold_bounds)>8192:
        return None
    pairs=[]
    for j,(previous,following) in hold_bounds.items():
        if not 0<=j<len(gs) or not 2<=gs[j]<=12 or not previous<physical[j]<following:
            raise ValueError('invalid repeated physical swap bounds')
        if eligible_holds is not None and j not in eligible_holds:
            continue
        for k in gaps[ns[gaps]==gs[j]]:
            k=int(k)
            if k==0 or k+2>=len(pts) or (motion is not None and not motion[k-1:k+2].all()):
                continue
            a,b=float(physical[j]-pts[k]),float(physical[j+1]-pts[k+1])
            lo,hi=max(a,b)-max_residual_s,min(a,b)+max_residual_s
            if lo<=hi:
                pairs.append((lo,hi,k,int(j),a,b))
    pairs.sort()
    return period,gs,gaps,pairs


def _phase_components(pairs):
    groups=[]
    for pair in pairs:
        if not groups or pair[0]>groups[-1][1]:
            groups.append([pair[0],pair[1],[pair]])
        else:
            groups[-1][1]=max(groups[-1][1],pair[1])
            groups[-1][2].append(pair)
    return groups


def phase_impossible(pts, physical, hold_bounds, max_residual_s):
    """Prove no subset of the clock pairs can supply an irregular pattern.

    Motion and foreground checks can only remove pairs, so a full component
    lies inside a component here. Any three pairs merit the full check, even
    with regular spacing. Fewer than three bound holds can use special rules.
    """
    if not isinstance(hold_bounds, dict) or len(hold_bounds) < 3:
        return False
    try:
        if not (4 <= len(pts) <= 16384 and 4 <= len(physical) <= 16384
                and len(hold_bounds) < len(physical) and 0 < max_residual_s <= .005):
            return False
        pts, physical = np.asarray(pts, float), np.asarray(physical, float)
        with np.errstate(invalid='raise', over='raise'):
            if any(t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
                   for t in (pts, physical)):
                return False
            if any(not isinstance(j, (int, np.integer)) or not np.isfinite((a, b)).all()
                   for j, (a, b) in hold_bounds.items()):
                return False
            intervals = _phase_intervals(pts, physical, hold_bounds, max_residual_s, None, None)
        if intervals is None:
            return False
        _, refreshes, _, pairs = intervals
        return all(len(group) <= 2 and len({refreshes[p[3]] for p in group}) == 1
                   for _, _, group in _phase_components(pairs))
    except (ValueError, TypeError, IndexError, ArithmeticError, MemoryError):
        return False


MARKER_WINDOW_S=.002


def marker_phase_group(pairs,refreshes,period,marker_offset,eligible,window=MARKER_WINDOW_S):
    """Choose the anchors that agree with the independent helper marker offset.

    Used only when the ordinary rule finds no unique phase. Every eligible
    physical hold either supports the marker offset through exactly one native
    gap, or has no supporting gap at all. A hold that fits one or two refreshes
    away instead suggests a slipped clock, so the recording is refused.
    """
    if not (np.isfinite(marker_offset) and 0<period and 0<window<period/4):
        raise ValueError('invalid marker phase evidence')
    def near(p,shift):
        return p[0]-window<=marker_offset+shift<=p[1]+window
    group=[]
    for j in sorted(eligible):
        own=[p for p in pairs if p[3]==j]
        support=[p for p in own if near(p,0.)]
        if len(support)>1:
            raise ValueError('marker phase retains ambiguous native gap for one physical hold')
        if support:
            group.append(support[0])
        elif any(near(p,n*period) for p in own for n in (-2,-1,1,2)):
            raise ValueError('a physical hold matches one or two refreshes away from the marker phase')
    if len({p[3] for p in group})<2:
        raise ValueError(f'marker phase needs two physical holds, observed {len({p[3] for p in group})}')
    lo,hi=max(p[0] for p in group),min(p[1] for p in group)
    if lo>hi or not lo-window<=marker_offset<=hi+window:
        raise ValueError('marker phase anchors do not share one offset')
    return lo,hi,group


def absolute_phase_match(pts,physical,hold_bounds,delta,scope,max_residual_s,trace_error,*,eligible_holds=None,allow_equal_pair=False,allow_single_hold=False,prepare_scope=None,marker_offset=None):
    """Find a unique absolute clock phase even when the movie skips fresh frames.

    Each exact moving hold supplies a closed interval of feasible clock offsets.
    Connected interval components cover *every* such offset, including their
    endpoints. Reject a component only through authenticated screen scope or a
    moving native edge that would be impossible throughout the entire component
    (both images would have to be the same physically held panel swap).
    """
    pts,physical,delta=map(lambda a:np.asarray(a,float),(pts,physical,delta))
    if (len(pts)<4 or len(physical)<4 or delta.shape!=(len(pts)-1,4)
            or not 0<max_residual_s<=.005 or not 0<=trace_error<=.005
            or not all(np.isfinite(a).all() for a in (pts,physical,delta))
            or min(np.diff(pts))<=0 or min(np.diff(physical))<=0):
        raise ValueError('invalid absolute clock evidence')
    motion=(delta>=.65).sum(axis=1)>=3
    period,gs,gaps,pairs=_phase_intervals(pts,physical,hold_bounds,max_residual_s,motion,eligible_holds)
    # The new profile may use exactly two equal-duration physical holds if
    # their independently measured elapsed separation identifies ONE ordered
    # pair of moving native gaps. Enumerate every candidate, not a best score.
    equal_pair=None
    eligible = set(hold_bounds) if eligible_holds is None else set(eligible_holds)
    single_hold=allow_single_hold and len(hold_bounds)==1 and eligible==set(hold_bounds)
    if allow_equal_pair and len(hold_bounds)==2 and eligible==set(hold_bounds):
        first,second=sorted(hold_bounds)
        left=[p for p in pairs if p[3]==first]
        right=[p for p in pairs if p[3]==second]
        ordered=[(a,b) for a in left for b in right if a[2]<b[2]]
        compatible=[(a,b) for a,b in ordered if max(a[0],b[0])<=min(a[1],b[1])]
        if gs[first]==gs[second] and len(compatible)!=1 and marker_offset is None:
            raise ValueError(f'expected one equal-duration elapsed-separation pair, observed {len(compatible)}')
        if gs[first]==gs[second] and len(compatible)==1:
            a,b=compatible[0]
            physical_elapsed=float(physical[second]-physical[first])
            native_elapsed=float(pts[b[2]]-pts[a[2]])
            equal_pair=dict(physical_hold_indices=[first,second],
                            eligible_native_gaps=sorted({p[2] for p in pairs}),
                            considered_ordered_pairs=len(ordered),compatible_pairs=1,
                            elapsed_physical_s=physical_elapsed,elapsed_native_s=native_elapsed,
                            elapsed_error_ms=1000*abs(physical_elapsed-native_elapsed))
            # All possible offsets supporting BOTH holds are this intersection.
            # The other pair hypotheses were excluded by interval separation,
            # so no discarded single-hold option meets the two-hold requirement.
            groups=[[max(a[0],b[0]),min(a[1],b[1]),[a,b]]]
    if equal_pair is None:
        groups=_phase_components(pairs)
    def rows(group):
        return [dict(native_frame=k,game_index=j,refreshes=int(gs[j])) for _,_,k,j,_,_ in group]
    # The optional caller may prefetch original pixels for the union of every
    # candidate screenshot interval. It cannot remove or alter a candidate.
    candidates=[(lo,hi,group) for lo,hi,group in groups
                if equal_pair is not None or single_hold or irregular_anchor_pattern(rows(group))]
    if prepare_scope is not None:prepare_scope([(lo,hi) for lo,hi,_ in candidates])
    survivors=[]
    assessed=contradicted=out_of_scope=0
    for lo,hi,group in candidates:
        assessed+=1
        # scope must account for the ENTIRE feasible component, not a chosen
        # midpoint. It returns a conservative dispatch interval, or None only
        # when same-recording screenshot evidence excludes every offset here.
        region=scope(lo,hi)
        if region is None:
            out_of_scope+=1
            continue
        begin,end=region
        k=np.flatnonzero(motion)
        k=k[(k>=begin)&(k<end)]
        earliest=pts[k]+lo-max_residual_s-trace_error
        latest=pts[k+1]+hi+max_residual_s+trace_error
        # No image could have come from a different displayed swap throughout
        # these uncertainty intervals: actual neighbouring panel refreshes
        # bound the unchanged physical swap. Moving imagery contradicts it.
        contradiction=False
        for previous,following in hold_bounds.values():
            if np.any((earliest>previous)&(latest<following)):
                contradiction=True
                break
        if contradiction:
            contradicted+=1
        else:
            survivors.append((lo,hi,group))
    marker_phase=None
    if len(survivors)!=1 and marker_offset is not None and equal_pair is None and not single_hold:
        # The video recorder can keep a game frame the panel skipped, so moving
        # imagery during a held panel swap does not rule a phase out. Fall back
        # to the independent helper marker offset; screenshot scope still applies.
        lo,hi,group=marker_phase_group(pairs,gs,period,float(marker_offset),eligible)
        if scope(lo,hi) is None:
            raise ValueError('marker phase is outside the authenticated game screenshot scope')
        marker_phase=dict(marker_offset_s=float(marker_offset),window_ms=1000*MARKER_WINDOW_S,
                          ordinary_survivors=len(survivors),physical_holds=sorted(int(p[3]) for p in group))
        survivors=[(lo,hi,group)]
    if len(survivors)!=1:
        # Preserve the failed decision and the evidence behind it. The native
        # decode cache is discarded on a withhold, so otherwise distinguishing
        # a missing anchor from a contradicted phase requires a second decode.
        raise ValueError(
            f'expected one independently supported absolute display phase, observed {len(survivors)} '
            f'(physical_holds={len(hold_bounds)}, eligible_holds={len(eligible)}, native_gaps={len(gaps)}, '
            f'matched_pairs={len(pairs)}, assessed={assessed}, out_of_scope={out_of_scope}, '
            f'contradicted={contradicted})')
    lo,hi,group=survivors[0]
    group=sorted(group,key=lambda row:row[3])
    # A surviving component is only a phase possibility. Every anchor must
    # admit one common offset, and neither endpoint nor physical hold may repeat.
    if (max(p[0] for p in group)>min(p[1] for p in group) or
            len({p[2] for p in group})!=len(group) or len({p[3] for p in group})!=len(group)
            or any(a[2]>=b[2] for a,b in zip(group,group[1:]))):
        raise ValueError('absolute phase retains ambiguous anchor correspondence')
    fitted=group[::2]
    withheld=group[1::2]
    offset=float(np.median([v for p in fitted for v in p[4:]]))
    fit_error=max(abs(v-offset) for p in fitted for v in p[4:])
    holdout_error=max((abs(v-offset) for p in withheld for v in p[4:]),default=0.)
    if max(fit_error,holdout_error)>max_residual_s:
        raise ValueError('independent absolute holdout exceeded presentation clock budget')
    # Use only fresh physical matches. Missing native or physical frames split
    # support; no synthesized image, stale duplicate or reused physical timestamp.
    target=pts+offset
    a=np.searchsorted(physical,target-max_residual_s,'left')
    b=np.searchsorted(physical,target+max_residual_s,'right')
    matched=np.flatnonzero(b-a==1)
    game=a[matched]
    if len(matched)<4 or np.any(np.diff(game)<=0):
        raise ValueError('absolute phase did not yield injective physical presentation timestamps')
    err=float(np.max(abs(target[matched]-physical[game])))
    boundaries=np.flatnonzero((np.diff(matched)!=1)|(np.diff(game)!=1))+1
    first,last=int(matched[0]),int(matched[-1])
    result=dict(shift=None,first=first,last=last,first_game=int(game[0]),last_game=int(game[-1]),
                offset_s=offset,period_s=period,max_difference_ms=1000*max(err,fit_error),
                opposite_anchor_ms=1000*holdout_error,anchors=rows(group),
                heldout_game_indices=[p[3] for p in withheld],
                phase_components=dict(assessed=assessed,contradicted=contradicted,out_of_scope=out_of_scope,survived=1),
                excluded_native_frames=sorted(set(range(first,last+1))-set(map(int,matched))),
                split_before_native_frames=list(map(int,matched[boundaries])),
                extension='absolute-offset-injective-fresh-physical-presentations')
    if equal_pair is not None:
        result['equal_duration_elapsed_pair']=equal_pair
    if marker_phase is not None:
        result['marker_phase']=marker_phase
    if single_hold:
        # This is explicitly provisional; cadence.measure independently
        # validates both raw marker blocks before it may return a witness.
        if len(group)!=1:
            raise ValueError('single physical hold retains ambiguous native correspondence')
        result['single_hold_phase']=dict(physical_hold_index=group[0][3],
            eligible_native_gaps=sorted({p[2] for p in pairs}),native_gap_index=group[0][2])
    return result
