#!/usr/bin/env python3
"""Bounded read-only MJPEG probe; no phone commands or service changes.

Arrival timestamps describe the receiver, not phone capture time. Pixel changes
are descriptive and require moving content before interpreting them as cadence.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import socket
import time

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', required=True)
    p.add_argument('--port', type=int, default=9100)
    p.add_argument('--seconds', type=float, default=12)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--ready-note', required=True)
    a = p.parse_args()
    if not a.out.is_absolute() or not 0 < a.seconds <= 20:
        p.error('absolute output path and duration in (0,20] required')
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    frames, pending, total, header = [], bytearray(), 0, False
    failure, stopped = None, 'duration'
    part = re.compile(rb'Content-Length:\s*(\d+)\r\n\r\n', re.I)
    try:
        with socket.create_connection((a.host, a.port), timeout=3) as sock:
            sock.settimeout(.5)
            sock.sendall(b'GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n')
            while time.monotonic() - started < a.seconds:
                try:
                    data = sock.recv(65536)
                except socket.timeout:
                    continue
                received = time.monotonic_ns()
                if not data:
                    raise ConnectionError('MJPEG socket closed')
                total += len(data)
                if total > 96 * 1024 * 1024:
                    stopped = '96MiB byte cap'
                    break
                pending += data
                if not header:
                    end = pending.find(b'\r\n\r\n')
                    if end < 0:
                        if len(pending) > 16384:
                            raise ValueError('oversized HTTP header')
                        continue
                    if b' 200 ' not in pending[:end].split(b'\r\n', 1)[0] + b' ':
                        raise ValueError('HTTP response was not 200')
                    del pending[:end + 4]
                    header = True
                while (match := part.search(pending)):
                    size = int(match[1])
                    if not 0 < size <= 4 * 1024 * 1024:
                        raise ValueError('invalid or oversized JPEG')
                    end = match.end() + size
                    if len(pending) < end:
                        break
                    jpeg = bytes(pending[match.end():end])
                    del pending[:end]
                    name = f'{len(frames):04d}.jpg'
                    (a.out / name).write_bytes(jpeg)
                    frames.append(dict(file=name, last_byte_observed_ns=received,
                                       bytes=size, sha256=hashlib.sha256(jpeg).hexdigest()))
                if len(pending) > 5 * 1024 * 1024:
                    raise ValueError('multipart buffer cap exceeded')
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
    elapsed = time.monotonic() - started
    # Analyse after capture, so image decoding does not compete with the reader.
    previous = None
    for frame in frames:
        try:
            with Image.open(io.BytesIO((a.out / frame['file']).read_bytes())) as im:
                frame['shape_hw'] = [im.height, im.width]
                image = np.asarray(im.convert('L').resize((104, 224)), dtype=np.int16)
            if previous is not None:
                delta = np.abs(image - previous)
                frame['mean_abs_grey_change'] = float(delta.mean())
                frame['share_pixels_change_gt8'] = float((delta > 8).mean())
            previous = image
        except Exception as exc:
            frame['decode_error'] = type(exc).__name__
    times = np.array([x['last_byte_observed_ns'] / 1e9 for x in frames])
    gaps = np.diff(times) * 1000
    summary = dict(ready_note=a.ready_note, requested_seconds=a.seconds,
                   elapsed_seconds=elapsed, frames=len(frames), wire_bytes=total,
                   stop_reason=stopped, error=failure,
                   receiver_frame_rate=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else None,
                   gap_ms={str(q):float(np.percentile(gaps,q)) for q in [50,95,100]} if len(gaps) else {},
                   identical_jpeg_pairs=sum(x['sha256']==y['sha256'] for x,y in zip(frames,frames[1:])),
                   limitations='No phone PTS or image-age measurement. Pixel/JPEG changes do not prove distinct game frames; inspect moving content. Last-byte times share a stamp for frames in the same recv batch. File writes are included in reader workload.')
    (a.out/'frames.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in frames))
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    return 1 if failure or not frames else 0


if __name__ == '__main__':
    raise SystemExit(main())
