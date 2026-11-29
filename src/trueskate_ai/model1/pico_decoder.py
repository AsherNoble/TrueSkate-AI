"""Pico path decoding, independent of WDA's execution constraints."""
import numpy as np
from .pico_clips import runs

VERSION = 'pico-path-v1'


def event_time(times, logits, lo, hi):
    """Fit log probability in native time, bounded by the contact transition."""
    centre = (lo+hi)//2
    indices = np.arange(max(0,centre-1),min(len(times),centre+3))
    x = times[indices]-times[lo]
    y = -np.logaddexp(0.,-np.asarray(logits)[indices])
    if len(indices)<3: return float((times[lo]+times[hi])/2)
    a,b,_ = np.polyfit(x,y,2)
    at = times[lo]-b/(2*a) if a < -1e-9 else (times[lo]+times[hi])/2
    return float(np.clip(at,times[lo],times[hi]))


def simplify(times, points, tolerance=.01):
    """Retain corners and pauses until timed interpolation error is <= tolerance."""
    keep = {0,len(times)-1}
    pending = [(0,len(times)-1)]
    while pending:
        a,b = pending.pop()
        if b<=a+1: continue
        u = (times[a:b+1]-times[a])/(times[b]-times[a])
        errors = np.linalg.norm(points[a:b+1]-(points[a]+u[:,None]*(points[b]-points[a])),axis=1)
        j = a+int(np.argmax(errors))
        if errors.max()>tolerance:
            keep.add(j); pending.extend([(a,j),(j,b)])
    return sorted(keep)


def decode(xy, contact, down, up, times, endpoints):
    times,xy,endpoints = map(lambda a:np.asarray(a,float),(times,xy,endpoints))
    n=len(times)
    if (xy.shape!=(n,2) or endpoints.shape!=(n,4) or np.any(np.diff(times)<=0)
            or any(np.asarray(a).shape!=(n,) for a in (contact,down,up))
            or np.any((xy<0)|(xy>1)) or np.any((endpoints<0)|(endpoints>1))
            or not all(np.isfinite(a).all() for a in (times,xy,endpoints,contact,down,up))):
        raise ValueError('invalid Pico decoder inputs')
    gestures=[]
    for a,b in runs(np.asarray(contact)>0):
        if a==0 or b==n-1: continue  # Incomplete predictions are not executable gestures.
        onset=event_time(times,down,a-1,a)
        release=event_time(times,up,b,b+1)
        t=np.r_[onset,times[a:b+1],release]
        points=np.vstack([endpoints[a,:2],xy[a:b+1],endpoints[b,2:]])
        # Exact boundary/frame coincidences must not create zero-length segments.
        unique=np.r_[True,np.diff(t)>1e-9]
        t,points=t[unique],points[unique]
        indices=simplify(t,points)
        fitted=np.column_stack([np.interp(t,t[indices],points[indices,axis]) for axis in (0,1)])
        residual=float(np.linalg.norm(fitted-points,axis=1).max())
        gestures.append(dict(onset_frame=int(a),release_frame=int(b),onset_s=onset,release_s=release,
            points=points[indices].tolist(),times_ms=((t[indices]-onset)*1000).tolist(),
            pieces=len(indices)-1,fit_residual=residual,decoder_version=VERSION))
    return gestures
