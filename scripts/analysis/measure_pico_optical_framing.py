#!/usr/bin/env python3
"""Explore-only measurement of IMG_9647's two framing taps, not a label fitter.

Camera geometry is specific to this recording. Supply manually inspected onset
windows; do not treat a colour threshold as an independently known touch onset.
The saved movie is 30 fps playback. Pico edges supply the independent time scale.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


def scan(video):
    process = subprocess.Popen([
        'ffmpeg', '-v', 'error', '-threads', '4', '-i', str(video), '-vf',
        'scale=540:960,crop=540:500:0:0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
        stdout=subprocess.PIPE)
    rows = []
    while True:
        data = process.stdout.read(540 * 500 * 3)
        if not data:
            break
        frame = np.frombuffer(data, np.uint8).reshape(500, 540, 3).astype(np.int16)
        values = []
        # Pico LED, Debug Probe LEDs (not the reference), and phone respectively.
        for y0, y1, x0, x1 in [(100, 260, 480, 540), (80, 300, 350, 490), (50, 390, 20, 285)]:
            red, green, blue = np.moveaxis(frame[y0:y1, x0:x1], -1, 0)
            excess = green - np.maximum(red, blue)
            orange = np.minimum(red-green, red-blue)
            values += [int(((excess > 55) & (green > 120)).sum()), int(excess.max()),
                       int(((orange > 35) & (red > 130)).sum()), int(orange.max())]
        rows.append([len(rows), *values])
    if process.wait() != 0:
        raise RuntimeError('video decode failed')
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--edges', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cached-scan', type=Path)
    parser.add_argument('--onset-window', type=int, nargs=2, action='append', required=True,
                        help='last indistinct / first clearly visible frame; zero-based')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = np.load(args.cached_scan) if args.cached_scan else scan(args.video)
    np.save(args.out / 'scan.npy', rows)
    if rows.ndim != 2 or rows.shape[1] != 13 or not np.array_equal(rows[:, 0], np.arange(len(rows))):
        raise ValueError('unexpected scan layout')
    detections = []
    for threshold in (20, 50, 100, 150):
        indexes = np.flatnonzero(rows[:, 1] > threshold)
        groups = np.split(indexes, np.where(np.diff(indexes) > 1)[0] + 1)
        detections.append([(int(g[0]), int(g[-1]) + 1) for g in groups if len(g) > 1])
    if any(x != detections[0] for x in detections) or len(detections[0]) != 2:
        raise ValueError('two threshold-stable LED pulses required')
    frames = np.array(detections[0]).flatten()
    edges = json.loads(args.edges.read_text())
    if len(edges) != 4 or [e['level'] for e in edges] != [1, 0, 1, 0]:
        raise ValueError('expected four alternating LED edges')
    times = np.array([e['before_us'] for e in edges])
    slope, intercept = np.polyfit(frames-frames[0], times-times[0], 1)
    residuals = times-times[0] - (slope*(frames-frames[0]) + intercept)
    if len(args.onset_window) != 2:
        raise ValueError('two inspected onset windows required')
    taps = []
    for (begin, end), led in zip(args.onset_window, frames[::2]):
        if not led < begin < end < len(rows):
            raise ValueError('invalid inspected window')
        taps.append(dict(led_first_on_frame=int(led), visible_onset_window=[begin, end],
                         approximate_ms=[(begin-led)*slope/1000, (end-led+1)*slope/1000]))
    report = dict(frames=len(rows), led_pulses=detections[0], reference='successful USB completion LED',
                  fitted_capture_sample_us=float(slope), edge_fit_residual_us=residuals.tolist(),
                  taps=taps, empirical_tap_count=2,
                  limitation='Manual visibility ranges, not confidence intervals or accuracy bounds. '
                             'Exposure, rolling shutter and display scanout remain uncalibrated. '
                             'No physical finger measurement or native-video clock correction.')
    (args.out / 'measurement.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
