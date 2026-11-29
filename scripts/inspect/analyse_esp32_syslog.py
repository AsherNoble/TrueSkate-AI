"""Audit private phone trace logs without exporting raw identifiers or log messages.

Usage: python scripts/inspect/analyse_esp32_syslog.py ESP32_TRACE_ROOT
Input: syslog-{1,2,3}/ and optional run-1/ramp-*.json plus frames.tsv.
All cross-stage matches are explicitly conditional; HID payloads are private.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


STAMP = re.compile(r'^(?:\w{3}\s+\d+\s+|\d{4}-\d{2}-\d{2}\s+)(\d{2}):(\d{2}):(\d{2}\.\d+)')
DIGITIZER = re.compile(r'Digitizer token: (0x\w+); (.*)')
XY = re.compile(r'\{([\d.]+), ([\d.]+)\}')


def timestamp(line):
    m = STAMP.match(line)
    return None if not m else int(m[1])*3600 + int(m[2])*60 + float(m[3])


def stats(values):
    a = np.asarray(values, dtype=float)
    return None if not len(a) else dict(n=len(a), min=float(a.min()),
        median=float(np.median(a)), p95=float(np.percentile(a, 95)),
        max=float(a.max()), sd=float(a.std()))


def trace(directory):
    lines = [line for p in sorted(directory.glob('*.txt'))
             for line in p.read_text(errors='replace').splitlines()]
    btle, blue, streams, presence, touchstreams = [], [], defaultdict(list), [], []
    service_ids, client_ids, source_devices = set(), set(), set()
    counts, parsed_times = Counter(), []
    for line in lines:
        t = timestamp(line)
        if t is None:
            continue
        parsed_times.append(t)
        if 'Updated input report for ID #1:' in line:
            btle.append(t)
        if 'Dispatching GATT indication' in line and 'BTLEServer' in line:
            blue.append(t)
            m = re.search(r'for device "([^"]+)"', line)
            if m:
                source_devices.add(m[1])
        m = DIGITIZER.search(line)
        if m:
            xy, tid, path = XY.search(m[2]), re.search(r'touchID: (0x\w+)', m[2]), re.search(r'path: (\d+)', m[2])
            if xy and tid and path:
                state = m[2].split(';')[0].strip()
                streams[(m[1], tid[1], path[1])].append(dict(t=t, x=float(xy[1]), y=float(xy[2]), state=state))
        m = re.search(r'contact (\d+) presence: (touching|none)', line)
        if m:
            presence.append(dict(t=t, path=int(m[1]), state=m[2]))
        m = re.search(r'touchstreams: start sending isFirstDown:(true|false) lifted:(true|false)', line)
        if m:
            touchstreams.append(dict(t=t, first_down=m[1] == 'true', lifted=m[2] == 'true'))
        if 'set property:IOHIDEventSystemClientIsUnresponsive' in line:
            counts['low_level_unresponsive_property_logs'] += 1
            m = re.search(r': (0x\w+): set property:.*?client:(\S+)', line)
            if m:
                service_ids.add(m[1]); client_ids.add(m[2])
        if 'SetProperty called IOHIDEventSystemClientIsUnresponsive' in line:
            counts['high_level_unresponsive_property_logs'] += 1
            if 'process:AutomationModeUI' in line:
                counts['high_level_from_AutomationModeUI'] += 1
        if 'msg too large' in line:
            counts['message_too_large_logs'] += 1
    btle.sort(); blue.sort()
    zero = btle[0] if btle else blue[0] if blue else min(parsed_times)
    report = dict(lines=len(lines), parsed_log_duration_s=max(parsed_times)-min(parsed_times),
                  btle_report_logs=len(btle), bluetooth_dispatch_logs=len(blue),
                  bluetooth_source_device_groups=len(source_devices),
                  btle_inter_log_ms=stats(np.diff(btle)*1000),
                  bluetooth_inter_log_ms=stats(np.diff(blue)*1000),
                  counts=dict(counts), service_id_count=len(service_ids), client_id_count=len(client_ids))
    if len(btle) == len(blue) and len(btle) and len(source_devices) == 1:
        delta = (np.asarray(btle)-blue)*1000
        report['ordinal_bluetooth_to_btle_log_difference_ms'] = stats(delta)
        report['negative_ordinal_log_differences'] = int(np.sum(delta < 0))
    outputs = []
    expected_pixel_y = np.rint(np.rint(np.linspace(.30, .88, 60)*10000)/10000*1792)
    for events in sorted(streams.values(), key=lambda v: v[0]['x']):
        events.sort(key=lambda e: e['t'])
        scale = 1 if abs(events[0]['x']-331) < abs(events[0]['x']-662) else 2
        moves = [e for e in events if e['state'] in ('down', 'move')]
        lifts = [e for e in events if e['state'] == 'up']
        indices = [int(np.argmin(abs(expected_pixel_y-e['y']*2/scale))) for e in moves]
        error = [abs(expected_pixel_y[i]-e['y']*2/scale) for i, e in zip(indices, moves)]
        result = dict(destination='logical_coordinates' if scale == 1 else 'pixel_coordinates',
                      dispatches=len(events), down_move_dispatches=len(moves), lift_dispatches=len(lifts),
                      coordinate_report_indices=indices,
                      lift_coordinate_report_indices=[int(np.argmin(abs(expected_pixel_y-e['y']*2/scale))) for e in lifts],
                      missing_coordinate_indices=sorted(set(range(60))-set(indices)),
                      maximum_coordinate_error_pixels=max(error, default=None),
                      dispatch_inter_log_ms=stats(np.diff([e['t'] for e in events])*1000))
        # Counts and coordinates constrain this alignment, but private BTLE data
        # cannot prove that no missing/duplicate reports have balanced each other.
        aligned = len(btle) == 82 and indices == list(range(60)) and max(error) <= 1 and len(lifts) == 1
        result['conditional_ordinal_alignment_eligible'] = aligned
        if aligned:
            delay = [(e['t']-btle[20+i])*1000 for i, e in enumerate(moves)]
            result['conditional_down_move_stage_ms'] = stats(delay)
            result['conditional_down_move_over_10ms'] = sum(d > 10 for d in delay)
            result['conditional_down_move_over_frame'] = sum(d > 1000/60 for d in delay)
            result['conditional_touch_down_stage_ms'] = delay[0]
            result['conditional_lift_candidates_ms'] = [(lifts[0]['t']-btle[i])*1000 for i in (80, 81)]
            result['last_move_to_lift_dispatch_ms'] = (lifts[0]['t']-moves[-1]['t'])*1000
            result['down_move_stage_ms_by_coordinate_index'] = delay
        outputs.append(result)
    report['destinations'] = outputs
    if len(outputs) == 2 and all(d['conditional_ordinal_alignment_eligible'] for d in outputs):
        logical = next(d for d in outputs if d['destination'] == 'logical_coordinates')
        pixel = next(d for d in outputs if d['destination'] == 'pixel_coordinates')
        delta = np.asarray(logical['down_move_stage_ms_by_coordinate_index'])-pixel['down_move_stage_ms_by_coordinate_index']
        report['coordinate_matched_pixel_to_logical_dispatch_ms'] = stats(delta)
        report['coordinate_indices_with_dispatch_separation_over_3ms'] = [int(i) for i in np.nonzero(delta > 3)[0]]
    report['contact_presence_marks_ms_from_first_btle'] = [dict(path=e['path'], state=e['state'], ms=(e['t']-zero)*1000) for e in presence]
    report['touchstream_marks_ms_from_first_btle'] = [dict(first_down=e['first_down'], lifted=e['lifted'], ms=(e['t']-zero)*1000) for e in touchstreams]
    report['btle_times_ms_from_first'] = [(t-zero)*1000 for t in btle]
    return report


def ramps(directory):
    tsv = np.loadtxt(directory/'frames.tsv', skiprows=1, usecols=(0, 1))
    arrival, rows = tsv[:, 0]/1e9, []
    for p in sorted(directory.glob('ramp-*.json')):
        r = json.loads(p.read_text())
        arr, idx = np.asarray(r['arrival_s']), np.asarray(r['index'])
        ix = idx-idx[0]+np.searchsorted(arrival, arr[0]-.0005)
        if np.any(ix >= len(tsv)) or np.any(np.abs(arrival[ix]-arr) >= .001):
            raise ValueError(f'{p.name}: capture mapping mismatch')
        pts = tsv[ix, 1]
        edge = np.asarray([np.nan if x is None else x for x in r['edge']])
        glow = np.asarray(r['glow'])
        speed = (r['y1']-r['y0'])/((r['n']-1)*r['step_s'])
        lag = (pts-r['start_s']-r['dwell']*r['step_s']-(edge-r['y0'])/speed)*1000
        peak = int(np.nanargmax(edge))
        good = (edge > .40) & (edge < .75) & (glow > 30) & (np.arange(len(edge)) <= peak)
        first = next(i for i, g in enumerate(glow) if g > 30)
        last = max(i for i, g in enumerate(glow) if g > 30)
        rows.append(dict(trial=r['trial'], condition=r['condition'],
                         first_glow_relative_motion_ms=(pts[first]-r['start_s']-r['dwell']*r['step_s'])*1000,
                         mid_path_median_lag_ms=float(np.median(lag[good])),
                         mid_path_within_trial_sd_ms=float(np.std(lag[good])),
                         peak_to_last_glow_ms=(pts[last]-pts[peak])*1000,
                         dropped_counter_gaps=int(np.sum(np.diff(idx) > 1))))
    result = {}
    for cond in sorted({r['condition'] for r in rows}):
        group = [r for r in rows if r['condition'] == cond]
        result[cond] = {k: stats([r[k] for r in group]) for k in (
            'first_glow_relative_motion_ms', 'mid_path_median_lag_ms',
            'mid_path_within_trial_sd_ms', 'peak_to_last_glow_ms')}
    return dict(conditions=result, trials=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    output = dict(caveats=[
        'ID #1 is a HID report descriptor ID, not a packet sequence number; payloads are private.',
        'Conditional ordinal matching assumes20 warm reports,60 ramp samples,implicit lift,then empty frame.',
        'Matching counts and60 ordered coordinates is strong consistency, not proof of payload identity.',
        'Logs mark software activity, not air reception, application consumption, or rendered frames.',
        'Destination streams duplicate a touch; count coordinates/contact state, not all digitizer lines as unique inputs.',
        'Ramp delay uses one unsynchronized phone/host clock offset and a glow-edge model; only relative spread is interpretable.',
        'Stationary dwell produces glow before motion; first glow is not a universal movement-onset marker.',
        'Peak-to-last-glow is not the decay time of one trail pixel or received-HID timing.',
    ], traces={p.name: trace(p) for p in sorted(args.root.glob('syslog-*'))})
    if (args.root/'run-1/frames.tsv').exists():
        output['ramp_visual_measurements'] = ramps(args.root/'run-1')
    print(json.dumps(output, indent=2))
