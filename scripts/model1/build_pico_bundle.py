#!/usr/bin/env python3
"""Build a Model 1 training bundle from labelled Pico recordings.

For every ``<segment>.labels.npz`` under the given collector folders, decode the video once
at the model's input size into ``frames/<id>.npz``, copy the labels, and list the clip
starts (pico_clips.clip_starts). Recordings with no admissible clip are skipped.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from trueskate_ai.model1 import pico_clips as pc


def decode(video: Path, out: Path, *, width=pc.IMAGE_WIDTH, height=pc.IMAGE_HEIGHT):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(video), '-map', '0:v:0', '-vf',
                                   f'scale={width}:{height}:flags=area', '-fps_mode', 'passthrough',
                                   '-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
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


EPISODE_QUOTA = {600: 333, 300: 334, 120: 333}


def episode_entry(labels, out, remaining, *, report=None):
    video = labels.with_name(labels.name.replace(".labels.npz", ".mp4"))
    states, times, contacts, provenance = pc.read_labels(labels)
    resolved = video.resolve()
    for path in (labels, resolved):
        if any((path.parent / marker).exists() or path.with_suffix(marker).exists()
               for marker in pc.MARKERS):
            raise ValueError("contaminated episode source")
    if pc.file_hash(video) != provenance["source_video_identity"]:
        raise ValueError("source video changed after labelling")
    source, evidence = pc.source_labels(labels)
    episodes = []
    free = np.ones(len(times), dtype=bool)
    for length, quota in remaining.items():
        if quota <= 0:
            continue
        starts, rejected = pc.admitted_starts(states, times, contacts, source, evidence,
                                       stride=1, frame_count=length)
        if report is not None:
            causes = Counter(r["reason"] for r in rejected)
            causes["contact, boundary or timestamp eligibility"] = max(0, len(times) - length + 1) - len(starts) - len(rejected)
            report[length] = dict(eligible=len(starts), rejected=dict(causes))
        for start in starts:
            if free[start:start+length].all():
                episodes.append([int(start), length])
                free[start:start+length] = False
                quota -= 1
                if quota == 0:
                    break
    if not episodes:
        return None
    recording = f"{labels.parent.name}/{labels.name.split('.')[0]}"
    name = pc.file_hash(video)
    entry = dict(recording=recording, split=pc.split_for(recording), episodes=sorted(episodes),
                 frames=f"frames/{name}.npz", labels=f"labels/{name}.npz", provenance=provenance)
    from trueskate_ai.collection.native_video import native_frames

    kept = np.empty((int((~free).sum()), 288, 128, 3), dtype=np.uint8)
    offset = 0
    for i, (timestamp, frame) in enumerate(native_frames(video)):
        if i >= len(times) or abs(timestamp - times[i]) > 1e-6:
            raise ValueError(f"label timestamp mismatch at frame {i}, PTS {timestamp}")
        if not free[i]:
            kept[offset] = frame.reformat(width=128, height=288, format="rgb24",
                                          interpolation="AREA").to_ndarray()
            offset += 1
    if i + 1 != len(times) or offset != len(kept):
        raise ValueError("incomplete episode export")
    np.savez_compressed(out / entry["frames"], frames=kept)
    entry["packed_frames"] = True
    shutil.copyfile(labels, out / entry["labels"])
    entry["labels_sha256"] = pc.file_hash(out / entry["labels"])
    entry["frames_sha256"] = pc.frame_hash(out / entry["frames"], width=128, height=288)[0]
    return entry


def build_episodes(labels, out):
    remaining = EPISODE_QUOTA.copy()
    entries = []
    for label in labels:
        entry = episode_entry(label, out, remaining)
        if entry:
            entries.append(entry)
            for _, length in entry["episodes"]:
                remaining[length] -= 1
        if not any(remaining.values()):
            break
    index = dict(kind=pc.KIND, version=pc.VERSION, image_width=128, image_height=288,
                 stride=1, recordings=entries, remaining=remaining)
    (out / "bundle.json").write_text(json.dumps(index))
    pc.validate_bundle(out)
    return remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=60)
    parser.add_argument('--jobs', type=int, default=4, choices=range(1,5))
    parser.add_argument('--variable-episodes', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='count clips only')
    args = parser.parse_args()
    labels = sorted(p for root in args.roots for p in root.glob('*.labels.npz'))
    names = [f'{p.parent.name}/{p.name.split(".")[0]}' for p in labels]
    if len(names) != len(set(names)): raise ValueError('duplicate recording roots')
    if not labels: raise ValueError('no corrected labels to bundle')
    if not args.dry_run:
        (args.out / 'frames').mkdir(parents=True, exist_ok=False)
        (args.out / 'labels').mkdir()
    if args.variable_episodes:
        if args.dry_run:
            parser.error("--variable-episodes requires an output directory")
        remaining = build_episodes(labels, args.out)
        print(json.dumps(dict(remaining=remaining)))
        return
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
