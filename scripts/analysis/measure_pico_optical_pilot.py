#!/usr/bin/env python3
"""Explore-only IMG_9649 optical measurements; never changes labels.

Geometry and frame window are specific to this camera file. The reference is
Pico LED spill at the image edge, NOT the Debug Probe activity lights. Threshold
sweeps are measurement sensitivity checks, not statistical confidence bounds.
"""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from measure_pico_optical_framing import scan

START, COUNT = 1890, 7350


def pulses(rows, threshold):
    indexes = np.flatnonzero(rows[:, 1] > threshold)
    groups = np.split(indexes, np.where(np.diff(indexes) > 5)[0] + 1)
    # Bridge at most four missing samples INSIDE a pulse; endpoints unchanged.
    return [(int(g[0]), int(g[-1])+1) for g in groups if len(g) > 5]


def mapping(rows, edges):
    times = np.array([e['before_us'] for e in edges])
    checks = []
    for threshold in (0, 1, 2, 3, 5):
        spans = pulses(rows, threshold)
        frames = np.array(spans).flatten()
        if len(frames) != len(edges) or len(edges) != 64:
            raise ValueError('all 64 optical edges must match; no partial fitting')
        x, y = frames-frames[0], times-times[0]
        slope, intercept = np.polyfit(x, y, 1)
        residual = y-(slope*x+intercept)
        checks.append(dict(threshold=threshold, sample_us=float(slope),
                           residual_p90_ms=float(np.percentile(abs(residual), 90)/1000),
                           residual_max_ms=float(max(abs(residual))/1000)))
        if threshold == 0:
            first = dict(first_frame=int(frames[0]), first_board_us=int(times[0]),
                         sample_us=float(slope), intercept_us=float(intercept),
                         pulses=spans, residual_us=residual.tolist())
            early = np.polyfit(x[:32], y[:32], 1)
            first['late_edges_predicted_from_first_half_max_ms'] = float(
                max(abs(y[32:]-np.polyval(early, x[32:])))/1000)
    first['threshold_sensitivity'] = checks
    return first


def source_events(pilot, clock):
    receipts = json.loads((pilot/'receipts.json').read_text())['execution_receipts']
    plan = json.loads((pilot/'plan.json').read_text())['gestures']
    submitted, groups, active = {}, [], []
    for row in receipts:
        if row['kind'] == 'Submission':
            submitted[(row['session'], row['report_id'])] = row
        elif row['kind'] == 'Completion':
            if not row['success']:
                raise ValueError('failed completion')
            down, x, y = submitted[(row['session'], row['report_id'])]['state'][0]
            frame = clock['first_frame'] + (row['board_us']-clock['first_board_us']-
                     clock['intercept_us']) / clock['sample_us']
            if down:
                active.append(dict(x=x, y=y, frame=frame))
            elif active:
                groups.append(active)
                active = []
    if active or len(groups) != len(plan) or len(groups) != 30:
        raise ValueError('all 30 complete contacts required')
    result = []
    for i, (group, gesture) in enumerate(zip(groups, plan)):
        result.append(dict(gesture=i+1, family=gesture['family'],
            duration_ms=gesture['times_ms'][-1], start_x=group[0]['x'],
            first_frame=group[0]['frame'], last_frame=group[-1]['frame'],
            center_frames=[s['frame'] for j, s in enumerate(group)
                           if s['x'] == 5000 and (not j or group[j-1]['x'] != 5000)]))
    return result


def orange_scan(video, path):
    process = subprocess.Popen(['ffmpeg', '-v', 'error', '-threads', '4', '-ss', '63',
        '-i', str(video), '-t', '245', '-vf', 'crop=500:280:100:300,scale=250:140',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    heat = np.lib.format.open_memmap(path, mode='w+', dtype='uint8', shape=(COUNT, 140, 250))
    i = 0
    while data := process.stdout.read(250*140*3):
        frame = np.frombuffer(data, np.uint8).reshape(140, 250, 3).astype(np.int16)
        red, green, blue = np.moveaxis(frame, -1, 0)
        heat[i] = np.maximum(0, np.minimum(red-green, red-blue))
        i += 1
    if process.wait() or i != COUNT:
        raise ValueError('incomplete camera decode')
    heat.flush()
    return heat


def sustained_first(values, n=3):
    for i in range(len(values)-n+1):
        if all(values[i:i+n]):
            return i
    return None


def measurements(events, heat, sample_us):
    result = []
    for event in events:
        row = dict(event)
        start = int(event['first_frame'])
        segment = heat[start-START:start-START+100]
        row['visible_onset_thresholds'] = []
        for threshold in (5, 10, 15, 20, 25):
            first = sustained_first((segment > threshold).sum(axis=(1, 2)) > 8)
            row['visible_onset_thresholds'].append(dict(threshold=threshold,
                frame=None if first is None else start+first,
                delay_ms=None if first is None else
                    (start+first-event['first_frame'])*sample_us/1000))
        # Brightest smoothed orange patch is a head-location PROXY, not a fitted
        # physical position. Stationary tap peaks span x344..348; sweep +/-4 px.
        # Pauses/reversals do not have one monotonic head crossing: no such fit.
        if event['family'] == 'straight':
            center = event['center_frames'][0]
            track = []
            for frame in range(int(center), int(center)+70):
                blurred = cv2.GaussianBlur(heat[frame-START].astype(np.float32), (5, 5), 1)
                y, x = np.unravel_index(blurred.argmax(), blurred.shape)
                track.append((frame, 100+2*int(x), float(blurred[y, x])))
            row['peak_crossing_sensitivity'] = []
            for x in (344, 348, 352):
                for sustained in (1, 3):
                    good = [v > 10 and (px >= x if event['start_x'] < 5000 else px <= x)
                            for _, px, v in track]
                    first = sustained_first(good, sustained)
                    row['peak_crossing_sensitivity'].append(dict(center_x=x, sustained=sustained,
                        delay_ms=None if first is None else (track[first][0]-center)*sample_us/1000))
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cached-scan', type=Path)
    parser.add_argument('--cached-orange', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = np.load(args.cached_scan) if args.cached_scan else scan(args.video)
    if rows.shape != (14262, 13):
        raise ValueError('camera geometry/window only qualified for 14262-frame IMG_9649')
    np.save(args.out/'scan.npy', rows)
    edges = json.loads((args.pilot/'marker-edges.json').read_text())
    clock = mapping(rows, edges)
    events = source_events(args.pilot, clock)
    heat = np.load(args.cached_orange, mmap_mode='r') if args.cached_orange else orange_scan(args.video, args.out/'orange.npy')
    if heat.shape != (COUNT, 140, 250):
        raise ValueError('unexpected cached camera crop')
    result = dict(reference='Pico USB completion -> display, using LED spill',
        clock=clock, gestures=measurements(events, heat, clock['sample_us']),
        limitations=['Threshold and spatial sensitivity are empirical, not confidence bounds.',
            'LED spill, rolling shutter, exposure and display scanout are uncalibrated.',
            'Brightness maximum is only a moving head proxy; no precise pointwise path correction.',
            'Pauses/reversals retain onset measurements but no fitted crossing delay.',
            'No physical finger/digitizer latency, native-video clock conversion or label changes.'])
    (args.out/'measurement.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(clock, indent=2))


if __name__ == '__main__':
    main()
