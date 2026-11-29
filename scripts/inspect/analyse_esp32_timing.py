"""Offline audit of timing_trials.py evidence; no phone or bridge connection.

Usage: python scripts/inspect/analyse_esp32_timing.py RUN_DIR --gesture GESTURE_JSON
Prints JSON. Redirect it into an evidence folder, never over the original report.
Frame PTS and host clocks are not synchronized: only spreads/durations are useful.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def stats(values):
    a = np.asarray(values, dtype=float)
    return None if not a.size else dict(n=len(a), min=float(a.min()),
                                       max=float(a.max()), sd=float(a.std()))


def audit(directory, gesture):
    tsv = np.loadtxt(directory / 'frames.tsv', skiprows=1, usecols=(0, 1))
    arrival, pts = tsv[:, 0] / 1e9, tsv[:, 1]
    if np.any(np.diff(arrival) < 0):
        raise ValueError('capture arrivals must be ordered')
    centered = arrival - arrival.mean()
    slope = float(np.dot(centered, pts - pts.mean()) / np.dot(centered, centered))
    rows = []
    for path in sorted(directory.glob('trial-*.json')):
        r = json.loads(path.read_text())
        arr, idx = np.asarray(r['arrival_s']), np.asarray(r['index'])
        if not len(arr):
            raise ValueError(f'{path.name}: no frames')
        base = np.searchsorted(arrival, arr[0] - .0005)
        ix = idx - idx[0] + base
        if (np.any(ix < 0) or np.any(ix >= len(pts))
                or np.any(np.abs(arrival[ix] - arr) >= .001)):
            raise ValueError(f'{path.name}: capture-counter mapping mismatch')
        q = pts[ix]
        on = next((k for k, g in enumerate(r['glow']) if g > 30), None)
        row = dict(trial=r['trial'], condition=r['condition'], visible=on is not None,
                   board_late_us=r.get('board_late_us'),
                   last_down_ms=max((s[0] for s in r['sends'] if s[2]), default=None))
        if on is not None:
            off = np.median(q - arr)
            predicted_pts = pts.mean() + slope * (r['start_s'] - arrival.mean())
            row.update(
                arrival_ms=float((arr[on] - r['start_s']) * 1000),
                old_per_trial_offset_ms=float((q[on] - r['start_s'] - off) * 1000),
                common_clock_ms=float((q[on] - r['start_s']) * 1000),
                affine_clock_ms=float((q[on] - predicted_pts) * 1000),
                local_offset_ms=float(off * 1000),
                counter_gaps=int(np.sum(np.diff(idx[max(0, on-5):on+12]) > 1)),
            )
            # Match the old report's 12-frame horizon but retain every denominator.
            edge = r['edge'][on:on+12]
            row['thresholds'] = {}
            for level in (.70, .735, .76, .78):
                k = next((j for j, e in enumerate(edge) if e is not None and e >= level), None)
                row['thresholds'][str(level)] = None if k is None else float((q[on+k]-q[on])*1000)
        rows.append(row)
    conditions = {}
    for condition in sorted({r['condition'] for r in rows}):
        group = [r for r in rows if r['condition'] == condition]
        visible = [r for r in group if r['visible']]
        summary = dict(n=len(group), visible=len(visible))
        for key in ('arrival_ms', 'old_per_trial_offset_ms', 'common_clock_ms',
                    'affine_clock_ms', 'local_offset_ms', 'board_late_us', 'last_down_ms'):
            summary[key] = stats([r[key] for r in group if r.get(key) is not None])
        summary['thresholds'] = {}
        for level in (.70, .735, .76, .78):
            values = [r['thresholds'][str(level)] for r in visible
                      if r['thresholds'][str(level)] is not None]
            summary['thresholds'][str(level)] = dict(
                reached=len(values), total=len(group), conditional_duration_ms=stats(values))
        if gesture is not None:
            # These callers sample floor(duration/step)+1 down frames; firmware lifts
            # immediately after the final frame, rather than at the next deadline.
            duration = gesture['times_ms'][-1]
            summary['source_duration_ms'] = duration
            summary['unsampled_tail_ms'] = stats([duration-r['last_down_ms'] for r in group
                                                if r['last_down_ms'] is not None])
        conditions[condition] = summary
    return dict(
        run=str(directory),
        caveats=['No absolute command-to-touch latency: the clocks are not synchronized.',
                 'Global affine fit uses capture arrivals; it is a sensitivity check, not clock calibration.',
                 'Glow edges measure rendering, not received HID packets.',
                 'Board lateness measures scheduling before notify, not phone delivery.'],
        capture_duration_s=float(np.ptp(arrival)), clock_slope_ppm=(slope-1)*1e6,
        conditions=conditions, trials=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--gesture', type=Path)
    args = parser.parse_args()
    gesture = json.loads(args.gesture.read_text()) if args.gesture else None
    print(json.dumps(audit(args.directory, gesture), indent=2))
