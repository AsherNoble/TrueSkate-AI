#!/usr/bin/env python3
"""Rebuild a previously reviewed clip with isolated moving-trail labels.

The original video bytes and frame window are kept. This creates review material,
not a training admission; it refuses failed fits and mismatched sources/timestamps.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from trueskate_ai.model1 import pico_clips as pc
from trueskate_ai.model1.curved.capture import file_sha256
from trueskate_ai.model1.trick.contract import SCHEMA


def rebuild(source, alignment, out):
    source, alignment, out = map(Path, (source, alignment, out))
    original = json.loads((source/'meta.json').read_text())
    report = json.loads((alignment/'alignment.json').read_text())
    if not report['fit']['ok']:
        raise ValueError('refusing a failed alignment')
    recording = original['recording']
    segment = Path(report['source'])
    if recording != f'{segment.parent.name}/{segment.stem}':
        raise ValueError('alignment belongs to another recording')
    if file_sha256(source/'clip.mp4') != original['clip_sha256']:
        raise ValueError('original review video changed')
    start = original['source_start_frame']
    with np.load(alignment/'labels.npz') as labels:
        states, pts = labels['states'], labels['video_s']
        corrected='alignment_version' in labels
    complete_source=None;valid=None
    if corrected:
        states,pts,contacts,_=pc.read_labels(alignment/'labels.npz')
        complete_source,evidence=pc.source_labels(alignment/'labels.npz')
        valid=evidence['frame_valid'][start:start+pc.FRAME_COUNT]
        if not valid.all():
            raise ValueError('review window contains unsupported timing frames; use explicit rejected diagnostics')
    if (states.shape != (len(pts), 2, 3) or start < 0 or start+pc.FRAME_COUNT > len(pts)
            or not np.isfinite(states).all() or not np.isfinite(pts).all()):
        raise ValueError('invalid aligned frame labels')
    if not np.allclose(pts[start:start+pc.FRAME_COUNT]-pts[start],
                       original['frame_times_s'], atol=1e-6, rtol=0):
        raise ValueError('review frames and alignment timestamps differ')
    meta = dict(original)
    meta.update(pc.clip_meta(states, pts, start, recording=recording,source=complete_source))
    if corrected:
        meta['frame_states']=states[start:start+pc.FRAME_COUNT,0].tolist()
        meta['frame_valid']=valid.tolist()
        meta['quality_status']='Timing candidate only; independent clip admission and human review required'
    for stroke in meta['strokes']:
        stroke['schema'] = SCHEMA
    meta['alignment'] = {k: report[k] for k in ('method', 'drift', 'fit', 'advance_ms')}
    meta['alignment']['position_sampling'] = report.get('position_sampling', 'last-report')
    meta['run_kind'] = 'pico-motion-review-only'
    folder = out/'recordings'/recording.replace('/', '_')/source.name
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source/'clip.mp4', folder/'clip.mp4')
    (folder/'meta.json').write_text(json.dumps(meta)+'\n')
    admission = folder.parent/'admission.json'
    # This is only the viewer's list; training continues to use the untouched corpus.
    listed = json.loads(admission.read_text()) if admission.exists() else dict(accepted=True, admitted=[])
    listed['admitted'].append(start)
    listed['review_only'] = True
    admission.write_text(json.dumps(listed)+'\n')
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-clip', type=Path, required=True)
    parser.add_argument('--alignment', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(rebuild(args.source_clip, args.alignment, args.out))
