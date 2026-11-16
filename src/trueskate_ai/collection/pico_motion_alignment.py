"""Fit a recording's clock offset to moving trail endpoints, retaining Pico paths.

An appearance-onset offset includes frame quantisation. Here observations are
positions in a frame, so states use the exact frame PTS with no half-frame term.
Only isolated, moving single-finger gestures contribute. Ambiguous observations
are rejected; no segment is warped and no missing evidence is manufactured.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from . import pico_labels as pl
from .pico_trajectory import reconstruct


def colour_score(bgr):
    """Orange chroma, excluding white text; smooth codec noise at logical size."""
    import cv2
    small = cv2.resize(bgr, (pl.WIDTH, pl.HEIGHT), interpolation=cv2.INTER_AREA)
    b, g, r = small.astype(float).transpose(2, 0, 1)
    score = np.minimum(r - g, g - b) * 2
    return gaussian_filter(np.maximum(score, 0), 1.)


def moving_tip(score, times, xy, centre, *, radius=.080):
    """Fit the leading end of a fading trail, not its brightest trailing pixel.

    A Gaussian-blurred, exponentially fading line has a peak behind its endpoint.
    Fit that shape in spatial coordinates; speed only maps the endpoint back to
    report time. Reject bends, competing trails, poor fits and boundary solutions.
    """
    from scipy.optimize import least_squares
    from scipy.special import log_ndtr

    # Three-knot velocities expose holds and speed changes before spatial fitting.
    t = np.asarray(times); points0 = np.asarray(xy)*[pl.WIDTH, pl.HEIGHT]
    selected = np.flatnonzero((t >= centre-radius) & (t <= centre+radius))
    if len(selected) < 4:
        return None
    a, b = selected[0], selected[-1]
    velocities = np.linalg.norm(points0[a+3:b+1]-points0[a:b-2], axis=1)/(t[a+3:b+1]-t[a:b-2])
    if not len(velocities) or velocities.min() < 250 or velocities.max()/velocities.min() > 1.10:
        return None
    grid = np.arange(max(times[0], centre-radius), min(times[-1], centre+radius), .001)
    if len(grid) < 21:
        return None
    points = np.column_stack([np.interp(grid, times, xy[:, a]) for a in (0, 1)])
    points *= [pl.WIDTH, pl.HEIGHT]
    delta = np.diff(points, axis=0)
    distance = np.r_[0., np.cumsum(np.linalg.norm(delta, axis=1))]
    if distance[-1] < 40:
        return None
    direction = (points[-1]-points[0]) / distance[-1]
    # One straight section only: curved paths remain intact in output labels.
    if np.linalg.norm(direction) < .985:
        return None
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    x = np.arange(0., distance[-1], 2.)
    positions = np.column_stack([np.interp(x, distance, points[:, a]) for a in (0, 1)])
    values = np.mean([map_coordinates(score, (positions+d*normal).T[::-1],
                                     order=1, mode='constant') for d in (-2., 0., 2.)], axis=0)
    peak = float(values.max())
    if peak < 25 or np.argmax(values) in (0, len(values)-1):
        return None
    values = values / peak

    def model(p):
        head, sigma, decay, amplitude, background = p
        z = (x-head)/sigma
        log_shape = (x-head)/decay + sigma*sigma/(2*decay*decay) + log_ndtr(-z-sigma/decay)
        return amplitude*np.exp(log_shape) + background

    start = [min(x[-1]-2, x[np.argmax(values)]+8), 8., 80., 1.5, 0.]
    fit = least_squares(lambda p: model(p)-values, start,
                        bounds=([2.,2.,10.,.1,0.], [x[-1]-1.,25.,500.,5.,.5]),
                        max_nfev=100)
    head, sigma, decay, amplitude, background = fit.x
    error = float(np.sqrt(np.mean((model(fit.x)-values)**2)))
    if (not fit.success or error > .10 or head < 2*sigma or head > x[-1]-2*sigma
            or sigma < 2.1 or sigma > 24.9 or decay < 10.1 or decay > 499.):
        return None
    # The spatial fit must resolve a moving position, not a stationary endpoint.
    board_s = float(np.interp(head, distance, grid))
    velocity = np.gradient(distance, grid)
    speed = float(np.interp(board_s, grid, velocity))
    if speed < 250:
        return None
    return dict(board_s=board_s, peak=peak, speed_pt_s=speed,
                speed_normalized_s=float(np.linalg.norm(direction/[pl.WIDTH,pl.HEIGHT])*speed), blur_pt=float(sigma), decay_pt=float(decay), fit_rmse=error)


def fit_motion_offset(observations, *, min_gestures=8, duration_s=None, drift=0.):
    """Admit moving tracks, then one offset with explicit observation/coverage gates."""
    groups = {}
    rejected = []
    for i, row in enumerate(observations):
        if not np.isfinite([row.get(k, np.nan) for k in ('offset_s','video_s','board_s')]).all():
            return dict(ok=False, reason='non-finite or missing observation evidence', gestures=0)
        groups.setdefault(row['gesture'], []).append((i, row))
    contradictions = []
    tracks = []
    track_diagnostics = []
    eligible = 0
    for gesture, members in groups.items():
        rows = sorted([r for _, r in members], key=lambda r:r['video_s'])
        vt = np.array([r['video_s'] for r in rows]); bt = np.array([r['board_s'] for r in rows])
        offsets = np.array([r['offset_s'] for r in rows]); median = float(np.median(offsets))
        span = vt[-1]-vt[0]
        eligible += int(len(rows)>=3 and len(set(vt))>=3 and span >= 2/60-.002)
        track_diagnostics.append(dict(gesture=gesture, observations=len(rows), span_s=float(span),
            progression_ratio=float((bt[-1]-bt[0])*(1+drift)/span) if span else None,
            p90_observation_residual_ms=float(np.percentile(np.abs(offsets-median),90)*1000)))
        valid = (len(rows) >= 3 and len(set(vt)) >= 3 and span >= 2/60-.002
                 and np.all(np.diff(vt)>0) and np.all(np.diff(bt)>0)
                 and abs((bt[-1]-bt[0])*(1+drift)/max(span,1e-9)-1) <= .20
                 and np.percentile(np.abs(offsets-median),90) <= .015)
        # A coherent moving track is evidence against the clock, even when its
        # scatter would otherwise make it disappear from the offset fit.
        if len(rows) >= 6 and np.all(np.diff(bt)>0) and np.all(np.diff(vt)>0):
            half = len(rows)//2
            early, late = offsets[:half], offsets[half:]
            jump = abs(np.median(early)-np.median(late))
            noise = max(np.ptp(early),np.ptp(late))
            if jump > .010 and jump > noise:
                contradictions.append(dict(gesture=gesture,jump_ms=float(jump*1000)))
        if valid: tracks.append((gesture, median, members))
        else: rejected.extend(dict(observation=i, reason='track consistency/progression') for i,_ in members)
    medians = np.array([v for _,v,_ in tracks])
    offset = float(np.median(medians)) if len(medians) else 0.
    keep = np.abs(medians-offset) <= .025
    retained = [t for t,k in zip(tracks,keep) if k]
    for track,k in zip(tracks,keep):
        if not k: rejected.extend(dict(observation=i, reason='25ms gesture outlier') for i,_ in track[2])
    offset = float(np.median([v for _,v,_ in retained])) if retained else offset
    scatter = float(np.percentile([abs(v-offset) for _,v,_ in retained],90)*1000) if retained else None
    covered = sorted(set(min(2,int(r['video_s']/duration_s*3)) for _,_,members in retained
                         for _,r in members)) if duration_s and duration_s > 0 else []
    fraction = len(retained)/max(1,eligible)
    ok = (len(retained)>=min_gestures and fraction>=.8 and scatter<=15 and covered==[0,1,2])
    reason = ('too few agreeing moving gestures' if len(retained)<min_gestures else
              'fewer than 80% retained anchor gestures' if fraction<.8 else
              'between-gesture residual exceeds 15ms' if scatter>15 else
              'missing recording-third coverage' if covered!=[0,1,2] else 'ok')
    uncertainty = max((abs(r['offset_s']-offset) for _,_,members in retained for _,r in members), default=0.)
    if contradictions:
        ok, reason = False, 'coherent within-gesture clock change'
    if len(retained) >= min_gestures and np.ptp([v for _,v,_ in retained]) > .010:
        ok, reason = False, 'incompatible recording anchor offsets'
    return dict(ok=bool(ok), reason=reason, timing_uncertainty_s=float(uncertainty), contradictory_tracks=contradictions, eligible_gestures=eligible, track_diagnostics=track_diagnostics,
                offset_s=offset, gestures=len(retained), observed_gestures=len(groups),
                retained_fraction=fraction, p90_gesture_residual_ms=scatter,
                observations=len(observations), rejected_observations=rejected, coverage_thirds=covered)


def aligned_states(meta, pts, offset, drift):
    """Sample the fitted continuous path; keep contact transitions discrete.

    Position interpolation matches moving_tip, and never crosses a lift or
    starts before a down. Holds remain holds; no extrapolation after the last
    report and no interpolation between separate gestures. Offline labels only."""
    pts = np.asarray(pts, float)
    seconds, states, contacts, diagnostics = reconstruct(meta)
    if (not np.isfinite(pts).all() or not np.isfinite(offset) or not np.isfinite(drift)
            or 1+drift <= 0 or np.any(np.diff(pts) <= 0)
            or pts.ndim != 1 or not len(seconds) or not np.isfinite(states).all()
            or not np.isfinite(seconds).all() or np.any(np.diff(seconds) < 0)):
        raise ValueError('invalid clock mapping or timestamps')
    # Compare at nanosecond precision so binary round-off cannot move an exact
    # report/frame boundary to the preceding state. No frame-sized allowance.
    shown = np.round(seconds*(1+drift)+offset, 9)
    indices = np.searchsorted(shown, np.round(pts, 9), side='right')-1
    out = np.zeros((len(pts), 2, 3), np.float32)
    valid = indices >= 0
    out[valid] = states[indices[valid]]
    between = np.flatnonzero(valid & (indices < len(shown)-1))
    left = indices[between]
    span = shown[left+1]-shown[left]
    for finger in (0, 1):
        moving = ((states[left, finger, 0] == 1)
                  & (states[left+1, finger, 0] == 1) & (span > 0))
        frames, lo = between[moving], left[moving]
        weight = np.clip((pts[frames]-shown[lo])/span[moving], 0., 1.)
        out[frames, finger, 1:] = (states[lo, finger, 1:]
            + weight[:, None]*(states[lo+1, finger, 1:]-states[lo, finger, 1:]))
    out[out[:,:,0] == 0] = 0
    return out
