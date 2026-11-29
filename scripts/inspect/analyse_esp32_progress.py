"""Offline sample-identity explanation of ESP32 glow-edge evidence (not touch timestamps).

Usage: python scripts/inspect/analyse_esp32_progress.py EVIDENCE_ROOT
EVIDENCE_ROOT contains esp32-timing/run-* and determinism-xr1-board/gesture.json.
Prints JSON; input files remain unchanged. Requires numpy, no phone connection.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def stats(values):
    a = np.asarray(values, dtype=float)
    return None if not len(a) else dict(n=len(a), min=float(a.min()),
                                       max=float(a.max()), sd=float(a.std()))


def monotonic_match(observed, expected, offset):
    """Minimum squared-error nondecreasing latent report indices; repeats/skips allowed."""
    error = (np.asarray(observed)[:, None] - expected[None, :] - offset) ** 2
    cost = error[0].copy()
    ancestors = []
    for e in error[1:]:
        best = np.minimum.accumulate(cost)
        indices = np.empty(len(cost), dtype=int)
        index = 0
        for k in range(len(cost)):
            if cost[k] < cost[index]:
                index = k
            indices[k] = index
        ancestors.append(indices)
        cost = e + best
    k = int(np.argmin(cost))
    path = [k]
    for indices in reversed(ancestors):
        k = int(indices[k])
        path.append(k)
    path.reverse()
    return np.asarray(path), float(cost.min() / len(observed))


def load_trial(path, tsv, gesture):
    r = json.loads(path.read_text())
    base = dict(trial=r['trial'], condition=r['condition'])
    if not r['arrival_s']:
        return dict(**base, eligible=False, reason='empty frame arrays')
    arrival = tsv[:, 0] / 1e9
    a, index = np.asarray(r['arrival_s']), np.asarray(r['index'])
    ix = index - index[0] + np.searchsorted(arrival, a[0] - .0005)
    if (np.any(ix < 0) or np.any(ix >= len(tsv))
            or np.any(np.abs(arrival[ix] - a) >= .001)):
        return dict(**base, eligible=False, reason='capture-counter mapping mismatch')
    on = next((k for k, v in enumerate(r['glow']) if v > 30), None)
    if on is None:
        return dict(**base, eligible=False, reason='no glow >30 pixels in saved window')
    edge = r['edge'][on:on+12]
    peak_at = max((k for k, e in enumerate(edge) if e is not None), key=lambda k: edge[k])
    # Stop at the first peak: fading afterward moves the mask edge backward.
    window = [k for k in range(peak_at+1) if edge[k] is not None and r['glow'][on+k] > 30]
    sends = [s[0] for s in r['sends'] if s[2]]
    if not sends:
        return dict(**base, eligible=False, reason='no commanded down samples')
    times = np.asarray(sends)
    y = np.interp(times, gesture['times_ms'], np.asarray(gesture['points'])[:, 1])
    return dict(**base, eligible=True, onset_eligible=path.parent.name != 'run-5',
                frame_pts=tsv[ix[on+np.asarray(window)], 1],
                observed=np.asarray([edge[k] for k in window]), expected=y,
                times=times, start_s=r['start_s'], peak_y=max(e for e in edge if e is not None))


def summarize(rows, offset, tolerance=.012):
    out = []
    for r in rows:
        if not r['eligible']:
            continue
        latent, mse = monotonic_match(r['observed'], r['expected'], offset)
        errors = abs(r['observed'] - r['expected'][latent] - offset)
        matched = errors <= tolerance
        if not matched[0]:
            first_sample = None
        else:
            first_sample = float(r['times'][latent[0]])
        frame_ms = (r['frame_pts'] - r['start_s']) * 1000
        lag = frame_ms - r['times'][latent]
        unique = [j for j in range(len(latent)) if matched[j]
                  and (j == 0 or latent[j] != latent[j-1])]
        # Fixed latency + last-value frame sampling must satisfy all these intervals.
        intervals = [(frame_ms[j]-r['times'][i+1], frame_ms[j]-r['times'][i])
                     for j, i in enumerate(latent) if matched[j] and i+1 < len(r['times'])]
        violation = max(0., max(a for a, _ in intervals)-min(b for _, b in intervals)) if intervals else None
        repeated_then_advance = [j for j in range(1, len(latent)-1)
                                if latent[j] == latent[j-1] and np.any(latent[j+1:] > latent[j])]
        repeated_then_skip = [j for j in repeated_then_advance if latent[j+1] >= latent[j]+2]
        out.append(dict(trial=r['trial'], condition=r['condition'], peak_y=r['peak_y'],
                        rms_position_error=float(mse**.5), latent_report_indices=latent.tolist(),
                        sampled_times_ms=r['times'][latent].tolist(),
                        repeated_sample_before_later_advance=len(repeated_then_advance),
                        repeated_sample_then_skip=len(repeated_then_skip),
                        matched_frames=int(matched.sum()), frames=len(latent),
                        final_commanded_sample_visible=bool(np.any(matched & (latent == len(r['times'])-1))),
                        penultimate_or_earlier_only=bool(not np.any(matched & (latent == len(r['times'])-1))),
                        first_visible_sample_ms=first_sample,
                        onset_eligible=r['onset_eligible'],
                        visible_onset_common_clock_ms=float(frame_ms[0]) if r['onset_eligible'] else None,
                        sample_corrected_onset_ms=None if first_sample is None or not r['onset_eligible'] else float(frame_ms[0]-first_sample),
                        unique_sample_median_lag_ms=float(np.median(lag[unique])) if unique and r['onset_eligible'] else None,
                        fixed_lag_interval_violation_ms=violation))
    result = {}
    for cond in sorted({r['condition'] for r in rows}):
        all_rows = [r for r in rows if r['condition'] == cond]
        group = [r for r in out if r['condition'] == cond]
        summary = dict(total=len(all_rows), eligible=len(group),
                       onset_eligible=sum(r['onset_eligible'] for r in group),
                       excluded=dict(Counter(r.get('reason') for r in all_rows if not r['eligible'])),
                       final_commanded_sample_visible=sum(r['final_commanded_sample_visible'] for r in group),
                       first_visible_samples=dict(Counter(r['first_visible_sample_ms'] for r in group)))
        for key in ('visible_onset_common_clock_ms', 'sample_corrected_onset_ms',
                    'unique_sample_median_lag_ms', 'rms_position_error', 'fixed_lag_interval_violation_ms'):
            summary[key] = stats([r[key] for r in group if r[key] is not None])
        summary['fixed_lag_violations_over_2ms'] = int(sum((r['fixed_lag_interval_violation_ms'] or 0) > 2 for r in group))
        summary['trials_with_repeated_sample_before_later_advance'] = sum(r['repeated_sample_before_later_advance'] > 0 for r in group)
        summary['trials_with_repeated_sample_then_skip'] = sum(r['repeated_sample_then_skip'] > 0 for r in group)
        result[cond] = summary
    return result, out


def analyse(root):
    gesture = json.loads((root/'determinism-xr1-board/gesture.json').read_text())
    runs = {}
    for directory in sorted((root/'esp32-timing').glob('run-*')):
        tsv = np.loadtxt(directory/'frames.tsv', skiprows=1, usecols=(0, 1))
        rows = [load_trial(p, tsv, gesture) for p in sorted(directory.glob('trial-*.json'))]
        # One shared offset across all conditions in the run, not one per trial.
        grid = np.arange(-.015, .0101, .0005)
        costs = [np.mean([monotonic_match(r['observed'], r['expected'], offset)[1]
                          for r in rows if r['eligible']]) for offset in grid]
        offset = float(grid[int(np.argmin(costs))])
        summary, trials = summarize(rows, offset)
        sensitivity = {}
        for bias in (-.010, -.005, 0., .005):
            for tolerance in (.008, .012, .016):
                s, _ = summarize(rows, bias, tolerance)
                sensitivity[f'offset={bias:g},tolerance={tolerance:g}'] = {
                    c: dict(final_visible=v['final_commanded_sample_visible'],
                            corrected_onset=v['sample_corrected_onset_ms']) for c, v in s.items()}
        runs[directory.name] = dict(shared_fitted_glow_offset=offset,
                                    offset_fit_at_grid_boundary=bool(np.argmin(costs) in (0, len(grid)-1)),
                                    conditions=summary,
                                    sensitivity=sensitivity, trials=trials)
    return dict(caveats=[
        'Glow is rendered output, not received HID data or touch timestamps.',
        'Latent report matching explains observed positions; it cannot establish delivery loss.',
        'Sample-corrected onset subtracts inferred command position time; it is explanatory only.',
        'Fixed-lag model assumes the edge represents the most recent sample; violations are not packet evidence.',
        'Run-5 caller timestamped start before queue upload: all its onset metrics are invalid even for nonempty windows.',
        'Host-driven trials have nonuniform commanded times; queued trials have synthetic schedule logs.',
        'Repeated sample IDs are normal at cadences slower than the display; late fading maxima are not new samples.',
        'Dense 8ms samples can exchange identity with the fitted glow offset; inspect offset sensitivity and boundary fits.',
    ], source_duration_ms=gesture['times_ms'][-1], runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyse(args.root), indent=2))
