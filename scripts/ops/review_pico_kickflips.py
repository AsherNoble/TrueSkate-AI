#!/usr/bin/env python3
"""Review saved Pico MJPEG clips with the existing keyboard-first kickflip UI.

This makes no admission or outcome claim. Frame times are the encoded MP4
playback times, not precise phone capture timestamps.
"""
import argparse
from pathlib import Path
import cv2
from trueskate_ai.research import kickflip_review as review
from trueskate_ai.research.curve_protocol import digest


def prepare(root, pattern='attempt-*.mp4', experiment='PICO-PROBE-LINK-20261111'):
    samples, sources, bound = [], {}, []
    for number, video in enumerate(sorted(root.glob(pattern)), 1):
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = 0
        while cap.read()[0]:
            count += 1
        cap.release()
        if count < 2 or fps <= 0:
            raise ValueError(f'Unreadable recording: {video.name}')
        times = [i / fps for i in range(count)]
        sha = review.recipe.file_sha(video)
        samples.append(dict(id=number, code=f'{number:02d}', frame_times_s=times, marks=[]))
        sources[number] = dict(video=video, pts=times, first=0, last=count - 1, video_sha256=sha)
        bound.append([number, video.name, sha])
    if not samples:
        raise ValueError('No attempt recordings')
    return dict(experiment=experiment, sha256=digest(bound), samples=samples), sources


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--open', action='store_true')
    parser.add_argument('--pattern', default='attempt-*.mp4')
    parser.add_argument('--experiment', default='PICO-PROBE-LINK-20261111')
    args = parser.parse_args()
    print(review.serve(args.root, port=args.port, open_browser=args.open,
                       prepared=prepare(args.root.resolve(), args.pattern, args.experiment)), flush=True)
