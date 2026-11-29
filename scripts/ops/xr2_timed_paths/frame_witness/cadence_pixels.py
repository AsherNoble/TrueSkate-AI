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
