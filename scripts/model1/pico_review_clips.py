#!/usr/bin/env python3
"""Cut a spread of Pico-labelled clips into the trick spot check's layout.

Picks --count clips evenly across the labelled recordings in collection order (so the
pick spans the whole collection, and with it the deck's wear), cuts each 120-frame clip
from its recording, and writes recordings/<recording>/run-<start>/{clip.mp4, meta.json}
plus admission.json, which ``trueskate_ai.model1.trick.review.serve`` reads unchanged.
The ring follows the labelled position every frame.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from trueskate_ai.model1 import pico_clips as pc
from trueskate_ai.model1.trick.contract import SCHEMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path, help='collector output folders, in collection order')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--count', type=int, default=30)
    args = parser.parse_args()
    clips = []
    for root in args.roots:
        for labels in sorted(root.glob('*.labels.npz')):
            with np.load(labels) as data:
                clips += [(labels, s) for s in pc.clip_starts(data['states'], data['video_s'])]
    picks = [clips[i] for i in np.linspace(0, len(clips) - 1, args.count).round().astype(int)]
    by_recording = {}
    for labels, start in picks:
        with np.load(labels) as data:
            states, video_s = data['states'], data['video_s']
        recording = f"{labels.parent.name}/{labels.name.split('.')[0]}"
        meta = pc.clip_meta(states, video_s, start, recording=recording)
        name = recording.replace('/', '_')
        folder = args.out / 'recordings' / name / f'run-{start:05d}'
        folder.mkdir(parents=True, exist_ok=False)
        video = labels.with_name(labels.name.replace('.labels.npz', '.mp4'))
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-vf',
                        f'select=between(n\\,{start}\\,{start + pc.FRAME_COUNT - 1})', '-fps_mode', 'passthrough',
                        '-an', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', str(folder / 'clip.mp4')],
                       check=True)
        for row in meta['strokes']:
            row['times_ms'] = [int(round(t)) for t in row['times_ms']]
            row['schema'] = SCHEMA
        meta.update(clip_sha256=hashlib.sha256((folder / 'clip.mp4').read_bytes()).hexdigest(), clock_rate=1.0,
                    run_kind='pico-random', park='Workshop', device='XR2', source_start_frame=int(start))
        (folder / 'meta.json').write_text(json.dumps(meta))
        by_recording.setdefault(name, []).append(start)
    for name, starts in by_recording.items():
        (args.out / 'recordings' / name / 'admission.json').write_text(json.dumps(dict(accepted=True, admitted=starts)))
    print(json.dumps(dict(clips=len(picks), recordings=len(by_recording))))


if __name__ == '__main__':
    main()
