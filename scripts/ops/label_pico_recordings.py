#!/usr/bin/env python3
"""Label Pico-played recordings for Model 1: per-frame touch states from the Pico's reports.

Pass 1 finds each gesture's first visible frame in every recording (cached beside it as
<segment>.onsets.json). Pass 2 fits one clock drift over all recordings, then each
recording's offset, and writes <segment>.labels.npz (frame states, video times) for those
that pass the fit rule. A summary goes to --out.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np

from trueskate_ai.collection import pico_labels as pl


def frame_times(video):
    probe = json.loads(subprocess.check_output(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'frame=best_effort_timestamp_time',
         '-of', 'json', str(video)]))
    return np.array([float(f['best_effort_timestamp_time']) for f in probe['frames']])


def masks(video):
    import cv2
    proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', f'scale={pl.WIDTH}:{pl.HEIGHT}',
                             '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                            stdout=subprocess.PIPE)
    size, packed = pl.WIDTH * pl.HEIGHT * 3, []
    while len(raw := proc.stdout.read(size)) == size:
        hsv = cv2.cvtColor(np.frombuffer(raw, np.uint8).reshape(pl.HEIGHT, pl.WIDTH, 3), cv2.COLOR_BGR2HSV)
        packed.append(np.packbits(cv2.inRange(hsv, np.array(pl.ORANGE_LOW, np.uint8),
                                              np.array(pl.ORANGE_HIGH, np.uint8)) > 0))
    proc.wait()
    return packed


def onsets(segment):
    cache = segment.with_suffix('.onsets.json')
    if cache.exists():
        return json.loads(cache.read_text())
    meta = json.loads(segment.read_text())
    video = segment.with_suffix('.mp4')
    pts, packed = frame_times(video), masks(video)
    n = min(len(pts), len(packed))
    samples = pl.onset_samples(meta, pts[:n], lambda i: np.unpackbits(packed[i])[:pl.WIDTH * pl.HEIGHT]
                               .reshape(pl.HEIGHT, pl.WIDTH).astype(bool))
    result = dict(frames=n, samples=samples)
    cache.write_text(json.dumps(result))
    return result


def passed(root):
    names = {json.loads(l)['name'] for l in (root / 'events.jsonl').open()
             if '"segment"' in l and json.loads(l).get('ok')}
    return [root / f'{n}.json' for n in sorted(names) if (root / f'{n}.mp4').exists()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path, help='collector output folders')
    parser.add_argument('--out', type=Path, required=True, help='summary JSON')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    segments = [s for root in args.roots for s in passed(root)]
    with ProcessPoolExecutor(args.jobs) as pool:
        found = list(pool.map(onsets, segments))
    drift = pl.pooled_drift([f['samples'] for f in found])
    rows = []
    for segment, result in zip(segments, found):
        fit = pl.fit_offset(result['samples'], drift)
        row = dict(segment=str(segment), frames=result['frames'], seen=len(result['samples']), **fit)
        if fit['ok']:
            meta = json.loads(segment.read_text())
            pts = frame_times(segment.with_suffix('.mp4'))[:result['frames']]
            np.savez_compressed(segment.with_suffix('.labels.npz'), video_s=pts,
                                states=pl.frame_states(meta, pts, fit['offset_s'], drift))
            events = pl.gesture_events(meta, fit['offset_s'], drift)
            row['gestures'] = len(events)
            # Residuals of every seen onset after the fit, split bright/dim, for the record.
            res = [(s['video_s'] - s['board_s'] * (1 + drift) - fit['offset_s']) * 1000 for s in result['samples']]
            bright = [r for r, s in zip(res, result['samples']) if s['first_count'] >= pl.BRIGHT and not s['overlaps']]
            row['bright_p10_p50_p90_ms'] = [round(float(v), 1) for v in np.percentile(bright, [10, 50, 90])]
        rows.append(row)
    ok = [r for r in rows if r['ok']]
    summary = dict(drift_ppm=round(drift * 1e6, 1), recordings=len(rows), labelled=len(ok),
                   gestures=sum(r.get('gestures', 0) for r in ok),
                   sd_ms_p50_p90=[round(float(v), 1) for v in np.percentile([r['sd_ms'] for r in ok], [50, 90])] if ok else None,
                   rows=rows)
    args.out.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
