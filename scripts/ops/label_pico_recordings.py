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
    if proc.wait(): raise ValueError("frame decoder failed")
    return packed


def onsets(segment):
    cache = segment.with_suffix('.onsets.json')
    if cache.exists():
        return json.loads(cache.read_text())
    meta = json.loads(segment.read_text())
    video = segment.with_suffix('.mp4')
    pts, packed = frame_times(video), masks(video)
    if len(pts) != len(packed): raise ValueError('decoded frame-count mismatch')
    n = len(pts)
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
    # The old onset helpers remain available for inspection/initialization only.
    # New labels always use checked reconstruction and moving-track admission.
    from rebuild_pico_corpus import main as corrected_main
    corrected_main()


if __name__ == '__main__':
    main()
