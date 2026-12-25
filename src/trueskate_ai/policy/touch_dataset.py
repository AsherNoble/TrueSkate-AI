"""Per-frame touch-state sequences for the chunked policy (operator's Feb-2026 design).

Each clip becomes frames (T, H, W, 3) uint8, their video times (T,) and touch states
(T, 7): finger 0 (down, x, y), finger 1 (down, x, y), spin held. The policy reads chunks of
CHUNK frames together with the touch states during them and predicts the touch states of
the CHUNK frames starting `lag` frames after the chunk ends, so a prediction lands when
it will actually take effect (command -> visible touch measured ~160 ms on the 60 fps
capture, 2026-10-29). Labels are effect-time states (IDM reads them from the trail).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .touch_states import touch_states
from trueskate_ai.excluded_footage import why_excluded
from trueskate_ai.idm.timed_contacts import SCHEMA as TIMED_SCHEMA, sample_states, support_mask, validate_labels

CHUNK = 6
STATE_DIM = 7
SIZE = (104, 224)          # width, height; live frames are 207x448 and halve to this
DEFAULT_LAG = 10           # frames at 60 fps: ~160 ms command->screen plus inference


def clip_states(gestures, times):
    """(T, 7) states. Timed labels retain explicit track identity and spin."""
    if isinstance(gestures, dict):
        validate_labels(gestures)
        return sample_states(gestures, np.rint(np.asarray(times) * 1e6).astype(np.int64))
    fingers = touch_states(gestures, times).reshape(len(times), 6)
    return np.concatenate([fingers, np.zeros((len(times), 1))], axis=1).astype(np.float32)


def decode_frames(video, size=SIZE):
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f'no frames decoded from {video}')
    return np.stack(frames)


def chunk_targets(states, lag=DEFAULT_LAG, chunk=CHUNK):
    """Inputs and targets per chunk k: inputs are states of frames [k*chunk, (k+1)*chunk);
    targets are states of frames [(k+1)*chunk+lag, (k+2)*chunk+lag). mask marks chunks
    whose whole target window lies inside the clip."""
    n = len(states)//chunk
    inputs = states[:n*chunk].reshape(n, chunk, -1)
    targets = np.zeros_like(inputs)
    mask = np.zeros(n, bool)
    for k in range(n):
        a = (k+1)*chunk+lag
        if a+chunk <= len(states):
            targets[k] = states[a:a+chunk]
            mask[k] = True
    return inputs, targets, mask


def build(recordings_path, raw_path, out, *, lag=DEFAULT_LAG, video_times=None):
    """Write one npz per clip plus manifest.json; returns the manifest."""
    from .scene.labelling import video_times as probe_times
    video_times = video_times or probe_times
    recordings = json.loads(Path(recordings_path).read_text())
    raw = json.loads(Path(raw_path).read_text())
    gesture_files = raw['gesture_files']
    excluded = {e['id'] for e in recordings.get('excluded', [])}
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for rec in recordings['recordings']:
        rid = rec['id']
        if rid in excluded or rid not in gesture_files:
            skipped.append(dict(id=rid, reason='excluded' if rid in excluded else 'no labels')); continue
        if why_excluded(rec['video']):
            skipped.append(dict(id=rid, reason=why_excluded(rec['video']))); continue
        gestures = json.loads(Path(gesture_files[rid]).read_text())
        timed = isinstance(gestures, dict)
        if timed:
            validate_labels(gestures)
        elif any('times_ms' not in g for g in gestures):
            skipped.append(dict(id=rid, reason='gesture without a timed path')); continue
        if timed:
            from trueskate_ai.collection.native_video import native_frames
            from trueskate_ai.idm.timed_dataset import file_hash
            if (gestures["source"].get("video_sha256") and
                    file_hash(rec["video"])!=gestures["source"]["video_sha256"]):
                raise ValueError(f"{rid}: teacher labels belong to another movie")
            decoded = [(t, cv2.resize(frame.to_ndarray(format='rgb24'), SIZE, interpolation=cv2.INTER_AREA))
                       for t, frame in native_frames(rec['video'], trimmed=True)]
            times = np.array([t for t, _ in decoded])
            frames = np.stack([frame for _, frame in decoded])
        else:
            frames = decode_frames(rec['video'])
            times = np.asarray(video_times(rec['video']), float)
        if len(times) != len(frames):
            raise ValueError(f'{rid}: {len(frames)} decoded frames but {len(times)} timestamps')
        states = clip_states(gestures, times)
        _, _, mask = chunk_targets(states, lag)
        extra = {}
        provenance = {}
        if timed:
            sidecar = f'{rid}.timed-contacts.json'
            (out / sidecar).write_text(json.dumps(gestures, allow_nan=False))
            supported = support_mask(np.rint(times * 1e6).astype(np.int64), gestures)
            extra["known_tracks"] = supported[:, None] & np.array(gestures["tracks_known"], bool)
            extra["roles_known"] = np.array(gestures["roles_known"], bool)
            provenance = dict(timed_contacts=sidecar, timed_contacts_sha256=file_hash(out/sidecar),
                              label_schema=TIMED_SCHEMA, source=gestures["source"])
        np.savez_compressed(out/f'{rid}.npz', frames=frames, times=times, states=states, **extra)
        rows.append(dict(id=rid, split=rec['split'], frames=len(frames), chunks=len(mask), target_chunks=int(mask.sum()),
                         touch_frames=int((states[:, 0] > 0).sum()+(states[:, 3] > 0).sum()),
                         **provenance, **({'outcome': rec['outcome']} if 'outcome' in rec else {})))
    manifest = dict(schema='touch_state_v1', chunk=CHUNK, lag=lag, size=list(SIZE), state_dim=STATE_DIM,
                    state_layout=['f0_down', 'f0_x', 'f0_y', 'f1_down', 'f1_x', 'f1_y', 'spin'],
                    recordings=rows, skipped=skipped)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=1))
    return manifest


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Import IDM gesture files for the chunk and plan policy loaders.")
    parser.add_argument("--recordings",type=Path,required=True)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--lag",type=int,default=DEFAULT_LAG)
    args=parser.parse_args()
    print(json.dumps(build(args.recordings,args.raw,args.out,lag=args.lag),indent=2))
