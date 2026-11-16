#!/usr/bin/env python3
"""Build a Model 1 training bundle from labelled Pico recordings.

For every ``<segment>.labels.npz`` under the given collector folders, decode the video once
at the model's input size into ``frames/<id>.npz``, copy the labels, and list the clip
starts (pico_clips.clip_starts). Recordings with no admissible clip are skipped.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from trueskate_ai.model1 import pico_clips as pc


def decode(video: Path, out: Path):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(video), '-map', '0:v:0', '-vf',
                                   f'scale={pc.IMAGE_WIDTH}:{pc.IMAGE_HEIGHT}:flags=area', '-fps_mode', 'passthrough',
                                   '-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, pc.IMAGE_HEIGHT, pc.IMAGE_WIDTH, 3)
    np.savez_compressed(out, frames=frames)
    return len(frames)


def one(job):
    labels, out, stride, dry = job
    recording = f'{labels.parent.name}/{labels.name.split(".")[0]}'
    name = recording.replace('/', '_')
    if any((labels.parent/m).exists() or labels.with_name(labels.name.replace('.labels.npz',m)).exists() for m in pc.MARKERS):
        raise ValueError(f'{recording}: contamination marker')
    states, video_s, contacts, provenance = pc.read_labels(labels)
    video = labels.with_name(labels.name.replace('.labels.npz', '.mp4'))
    source_video = video.resolve()
    if any((source_video.parent/m).exists() or source_video.with_suffix(m).exists() for m in pc.MARKERS):
        raise ValueError(f'{recording}: source contamination marker')
    if pc.file_hash(video) != provenance['source_video_identity']:
        raise ValueError(f'{recording}: source video changed after labelling')
    source,uncertainty = pc.source_labels(labels)
    starts,rejected = pc.admitted_starts(states,video_s,contacts,source,uncertainty,stride=stride)
    entry = dict(recording=recording, split=pc.split_for(recording), starts=starts, rejected_clips=rejected,
                 frames=f'frames/{name}.npz', labels=f'labels/{name}.npz', provenance=provenance,
                 gestures=int(sum(len(pc.runs(states[s:s + pc.FRAME_COUNT, 0, 0] > 0)) for s in starts)))
    if starts and not dry:
        count = decode(labels.with_name(labels.name.replace('.labels.npz', '.mp4')), out / entry['frames'])
        if count != len(video_s):
            raise ValueError(f'{recording}: {count} decoded frames, {len(video_s)} labelled')
        shutil.copyfile(labels, out / entry['labels'])
        entry['labels_sha256'] = pc.file_hash(out/entry['labels'])
        entry['frames_sha256'] = pc.frame_hash(out/entry['frames'])[0]
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=60)
    parser.add_argument('--jobs', type=int, default=4, choices=range(1,5))
    parser.add_argument('--dry-run', action='store_true', help='count clips only')
    args = parser.parse_args()
    labels = sorted(p for root in args.roots for p in root.glob('*.labels.npz'))
    names = [f'{p.parent.name}/{p.name.split(".")[0]}' for p in labels]
    if len(names) != len(set(names)): raise ValueError('duplicate recording roots')
    if not labels: raise ValueError('no corrected labels to bundle')
    if not args.dry_run:
        (args.out / 'frames').mkdir(parents=True, exist_ok=False)
        (args.out / 'labels').mkdir()
    with ProcessPoolExecutor(args.jobs) as pool:
        entries = [e for e in pool.map(one, [(p, args.out, args.stride, args.dry_run) for p in labels]) if e['starts']]
    counts = {s: dict(recordings=sum(e['split'] == s for e in entries),
                      clips=sum(len(e['starts']) for e in entries if e['split'] == s),
                      gestures=sum(e['gestures'] for e in entries if e['split'] == s)) for s in pc.SPLITS}
    index = dict(kind=pc.KIND, version=pc.VERSION, image_width=pc.IMAGE_WIDTH, image_height=pc.IMAGE_HEIGHT, stride=args.stride,
                 counts=counts, recordings=entries)
    if not args.dry_run:
        (args.out / 'bundle.json').write_text(json.dumps(index))
        pc.validate_bundle(args.out)
    print(json.dumps(dict(labelled=len(labels), counts=counts)))


if __name__ == '__main__':
    main()
