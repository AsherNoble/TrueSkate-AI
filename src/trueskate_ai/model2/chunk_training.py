"""Train the chunked touch-state Model 2 on a touch_state_v1 dataset directory.

Checkpoints are selected on validation loss only. Metrics per epoch: finger-down F1 over
target frames and position error (fraction of the screen) while the finger is down.

Optional training-only augmentations: `still_start` holds the board still for 0.5-3 s
before the first touch (live play starts from a settled, still screen; the routine clips
all start mid camera-settle), and `strong` varies colour, contrast and position per clip.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from .chunk_policy import DOWN, XY, ChunkPolicy, Config, decode, loss, save
from .touch_dataset import CHUNK, chunk_targets


class PolicyBatch(list):
    """Usual model tensors, plus the exact native timeline for each timed recording."""
    def __init__(self, tensors, clips):
        super().__init__(tensors)
        self.timelines = tuple(c.get("timeline") for c in clips)


def _timed_spans(directory, row, d):
    from trueskate_ai.model1.timed_contacts import sample_states, validate_labels
    from trueskate_ai.model1.timed_dataset import file_hash
    sidecar = (directory/row["timed_contacts"]).resolve()
    if not sidecar.is_relative_to(directory.resolve()):
        raise ValueError("timed contact file is outside the dataset")
    if row.get("timed_contacts_sha256") and row["timed_contacts_sha256"] != file_hash(sidecar):
        raise ValueError("timed contact sidecar changed after import")
    labels = validate_labels(json.loads(sidecar.read_text()))
    pts = np.rint(d["times"]*1e6).astype(np.int64)
    if (labels["source"] != row["source"] or not np.array_equal(labels["roles_known"], d["roles_known"])
            or np.any(np.diff(pts) <= 0) or not np.array_equal(sample_states(labels,pts), d["states"])):
        raise ValueError("timed timeline and cached frame-state targets disagree")
    known = d["known_tracks"].all(axis=1)
    for lo,hi in labels["valid_intervals_us"]:
        left,right = np.searchsorted(pts,lo), np.searchsorted(pts,hi,side="right")
        edges = np.diff(np.r_[False, known[left:right], False].astype(int))
        for a,b in zip(left+np.flatnonzero(edges==1), left+np.flatnonzero(edges==-1)):
            start,end = int(pts[a]), int(pts[b-1])
            contacts = [c for c in labels["contacts"] if c["down_us"] <= end and c["up_us"] >= start]
            yield a,b,dict(source=labels["source"], frame_us=pts[a:b], contacts=contacts,
                           roles_known=labels["roles_known"], tracks_known=labels["tracks_known"],
                           supported_us=(lo,hi))


def load_clips(directory, split, chunk=CHUNK):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    clips = []
    for row in manifest['recordings']:
        if row['split'] != split:
            continue
        d = np.load(directory/f"{row['id']}.npz")
        raw_frames,raw_states=d['frames'],d['states']
        spans=[(0,len(raw_states),None)]
        if row.get("timed_contacts"):
            spans=_timed_spans(directory,row,d)
        for a,b,timeline in spans:
            inputs,targets,valid=chunk_targets(raw_states[a:b],manifest['lag'],chunk)
            if row.get("timed_contacts") and not valid.any():
                continue
            k=len(valid)
            frames=raw_frames[a:a+k*chunk].reshape(k,chunk,*raw_frames.shape[1:])
            name=row["id"] if a==0 and b==len(raw_frames) else f"{row['id']}@{a}-{b}"
            clips.append(dict(id=name,frames=frames,inputs=inputs,targets=targets,valid=valid,
                              raw_frames=raw_frames[a:b],raw_states=raw_states[a:b],lag=manifest['lag'],chunk=chunk,
                              outcome=row.get('outcome',None if row.get("timed_contacts") else 'landed'),
                              timeline=timeline))
        d.close()
    return manifest, clips


STILL_FRAMES = (30, 180)        # 0.5-3 s at 60 fps


def still_start(frames, states, rng):
    """Insert a still board (the frame before the first touch, no touches) before the first touch.
    Half the time the clip also starts there, skipping the post-reset camera settle."""
    t0 = int(np.argmax(states[:, [0, 3]].max(1) > 0)) if states[:, [0, 3]].max() > 0 else len(states)
    if t0 == 0:
        return frames, states
    n = int(rng.integers(*STILL_FRAMES, endpoint=True))
    hold = np.repeat(frames[t0-1:t0], n, 0)
    head = 0 if rng.random() < .5 else t0-1
    frames = np.concatenate([frames[head:t0], hold, frames[t0:]])
    states = np.concatenate([states[head:t0], np.zeros((n, states.shape[1]), states.dtype), states[t0:]])
    return frames, states


def strong_jitter(f, rng):
    """Per-clip colour, contrast and position change on (k, chunk, 3, H, W) frames."""
    gain = torch.tensor(rng.uniform(.8, 1.2, 3), dtype=f.dtype).view(1, 1, 3, 1, 1)
    mean = f.mean()
    f = (f-mean)*rng.uniform(.8, 1.2)+mean
    f = f*gain+rng.uniform(-.06, .06)
    dy, dx = (int(v) for v in rng.integers(-4, 5, 2))
    f = torch.roll(f, (dy, dx), (-2, -1))
    return (f+torch.randn_like(f)*.01).clamp(0, 1)


def augmented(clip, rng, still):
    # A synthetic still has no native timestamps. Keep the original timeline
    # available for every timed minibatch; historical clips retain their augmentation.
    if not still or clip.get("timeline") is not None or rng.random() < 1/3:
        return clip
    frames, states = still_start(clip['raw_frames'], clip['raw_states'], rng)
    chunk = clip['chunk']
    inputs, targets, valid = chunk_targets(states, clip['lag'], chunk)
    k = len(valid)
    return dict(clip, frames=frames[:k*chunk].reshape(k, chunk, *frames.shape[1:]), inputs=inputs, targets=targets, valid=valid)


def batch(clips, device, augment=False, *, still=False, strong=False, rng=None):
    if augment and still:
        clips = [augmented(c, rng, still) for c in clips]
    k = max(len(c['valid']) for c in clips)
    chunk, h, w = clips[0]['frames'].shape[1:4]
    frames = torch.zeros(len(clips), k, chunk, 3, h, w)
    states = torch.zeros(len(clips), k, chunk, 7)
    targets = torch.zeros_like(states)
    valid = torch.zeros(len(clips), k, dtype=torch.bool)
    padding = torch.ones(len(clips), k, dtype=torch.bool)
    for i, c in enumerate(clips):
        n = len(c['valid'])
        f = torch.from_numpy(c['frames']).permute(0, 1, 4, 2, 3).float()/255
        if augment:
            f = strong_jitter(f, rng) if strong else (f*random.uniform(.85, 1.15)+random.uniform(-.05, .05)).clamp(0, 1)
        frames[i, :n] = f
        states[i, :n] = torch.from_numpy(c['inputs'])
        targets[i, :n] = torch.from_numpy(c['targets'])
        valid[i, :n] = torch.from_numpy(c['valid'])
        padding[i, :n] = False
    return PolicyBatch([t.to(device) for t in (frames, states, targets, valid, padding)],clips)


@torch.no_grad()
def evaluate(model, clips, device, batch_size=4):
    model.eval()
    totals = dict(loss=0., n=0, tp=0, fp=0, fn=0, xy_err=0., xy_n=0)
    for i in range(0, len(clips), batch_size):
        frames, states, targets, valid, padding = batch(clips[i:i+batch_size], device)
        raw = model(frames, states, padding)
        value, _ = loss(raw, targets, valid, bins=model.cfg.bins)
        totals['loss'] += float(value)*int(valid.sum()); totals['n'] += int(valid.sum())
        out = decode(raw, model.cfg.bins); v = valid[..., None]
        for d, (cx, cy) in zip(DOWN[:2], XY):
            pred, true = (out[..., d] > .5) & v, (targets[..., d] > .5) & v
            totals['tp'] += int((pred & true).sum()); totals['fp'] += int((pred & ~true).sum()); totals['fn'] += int((~pred & true).sum())
            err = (out[..., [cx, cy]]-targets[..., [cx, cy]]).norm(dim=-1)
            totals['xy_err'] += float(err[true].sum()); totals['xy_n'] += int(true.sum())
    p = totals['tp']/max(totals['tp']+totals['fp'], 1); r = totals['tp']/max(totals['tp']+totals['fn'], 1)
    return dict(loss=totals['loss']/max(totals['n'], 1), down_f1=2*p*r/max(p+r, 1e-9), down_precision=p, down_recall=r,
                xy_error=totals['xy_err']/max(totals['xy_n'], 1))


def selection(metrics, bins):
    """Higher is better. Binned positions: their cross-entropy keeps rising as the model grows confident
    while its decoded touches keep improving (v2-02, 2026-11-02), so score the decoded touches instead."""
    return metrics['down_f1']-metrics['xy_error'] if bins else -metrics['loss']


def lr_factor(progress, warmup=.1):
    """Warm up then cosine down to zero over progress 0..1 (steps or time, whichever is further)."""
    if progress < warmup:
        return .04+.96*progress/warmup
    return .5*(1+math.cos(math.pi*min(1., (progress-warmup)/(1-warmup))))


def train(dataset, out, *, epochs=60, batch_size=4, lr=3e-4, cfg=Config(), device='cpu', seed=0, log=print, max_seconds=None,
          still=False, strong=False):
    random.seed(seed); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest, train_clips = load_clips(dataset, 'train', cfg.chunk)
    _, val_clips = load_clips(dataset, 'validation', cfg.chunk)
    model = ChunkPolicy(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    steps, step = epochs*math.ceil(len(train_clips)/batch_size), 0
    max_chunks = max(len(c['valid']) for c in train_clips)+(STILL_FRAMES[1]//cfg.chunk+1 if still else 0)
    history, best = [], None
    start = time.monotonic()
    for epoch in range(epochs):
        model.train(); random.shuffle(train_clips); parts = []
        for i in range(0, len(train_clips), batch_size):
            progress = max(step/steps, (time.monotonic()-start)/max_seconds if max_seconds else 0)
            for g in opt.param_groups:
                g['lr'] = lr*lr_factor(progress)
            frames, states, targets, valid, padding = batch(train_clips[i:i+batch_size], device, augment=True,
                                                            still=still, strong=strong, rng=rng)
            value, part = loss(model(frames, states, padding), targets, valid, bins=cfg.bins)
            opt.zero_grad(); value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); step += 1; parts.append(float(value))
        metrics = evaluate(model, val_clips, device)
        row = dict(epoch=epoch, train_loss=float(np.mean(parts)), **{f'val_{k}': v for k, v in metrics.items()},
                   seconds=time.monotonic()-start)
        history.append(row); log(json.dumps(row))
        kept = dict(lag=manifest['lag'], dataset=str(dataset), val=metrics, max_chunks=max_chunks, still=still, strong=strong)
        if best is None or selection(metrics, cfg.bins) > selection({k[4:]: v for k, v in best.items() if k.startswith('val_')}, cfg.bins):
            best = row
            save(model, out/'best.pt', epoch=epoch, **kept)
        save(model, out/'last.pt', epoch=epoch, **kept)
        (out/'history.json').write_text(json.dumps(dict(best=best, history=history), indent=1))
        if max_seconds and time.monotonic()-start > max_seconds:
            log('time cap reached'); break
    return best, history
