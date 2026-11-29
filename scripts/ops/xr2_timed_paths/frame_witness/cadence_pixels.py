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
