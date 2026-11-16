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


def load_labels(path, *, legacy=False):
    if not legacy:
        return pc.read_labels(path)
    with np.load(path) as data:
        return data['states'], data['video_s'], None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path, help='collector output folders, in collection order')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--legacy-inspection', action='store_true', help='inspect historical unversioned labels; review-only')
    args = parser.parse_args()
    if args.count <= 0: raise ValueError('positive review count required')
    clips = []
    for root in args.roots:
        for labels in sorted(root.glob('*.labels.npz')):
            states, video_s, contacts, _ = load_labels(labels, legacy=args.legacy_inspection)
            if args.legacy_inspection:
                starts = pc.clip_starts(states,video_s,contacts=contacts)
            else:
                source,uncertainty=pc.source_labels(labels)
                starts,_=pc.admitted_starts(states,video_s,contacts,source,uncertainty)
            clips += [(labels,s) for s in starts]
    if not clips: raise ValueError('no admissible review clips')
    picks = [clips[i] for i in np.linspace(0, len(clips) - 1, min(args.count,len(clips))).round().astype(int)]
    by_recording = {}
    for labels, start in picks:
        states, video_s, contacts, provenance = load_labels(labels, legacy=args.legacy_inspection)
        recording = f"{labels.parent.name}/{labels.name.split('.')[0]}"
        with np.load(labels) as data:
            source = (data['knot_video_s'],data['knot_states'],contacts) if provenance else None
        meta = pc.clip_meta(states, video_s, start, recording=recording,source=source)
        name = recording.replace('/', '_')
        folder = args.out / 'recordings' / name / f'run-{start:05d}'
        video = labels.with_name(labels.name.replace('.labels.npz', '.mp4'))
        if provenance and pc.file_hash(video)!=provenance['source_video_identity']:
            raise ValueError('review source video changed after labelling')
        folder.mkdir(parents=True, exist_ok=False)
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-vf',
                        f'select=between(n\\,{start}\\,{start + pc.FRAME_COUNT - 1})', '-fps_mode', 'passthrough',
                        '-an', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', str(folder / 'clip.mp4')],
                       check=True)
        for row in meta['strokes']:
            row['schema'] = SCHEMA
        meta.update(frame_states=states[start:start+pc.FRAME_COUNT,0].tolist(),clip_sha256=hashlib.sha256((folder / 'clip.mp4').read_bytes()).hexdigest(), clock_rate=1.0,
                    run_kind='pico-corrected-review' if provenance else 'pico-legacy-inspection',
                    label_provenance=provenance, park='Workshop', device='XR2', source_start_frame=int(start))
        (folder / 'meta.json').write_text(json.dumps(meta))
        by_recording.setdefault(name, []).append(start)
    for name, starts in by_recording.items():
        (args.out / 'recordings' / name / 'admission.json').write_text(json.dumps(dict(accepted=True, admitted=starts, review_only=True)))
    print(json.dumps(dict(clips=len(picks), recordings=len(by_recording))))


if __name__ == '__main__':
    main()
