"""Train the chunked touch-state Model 2 on a touch_state_v1 dataset directory.

Checkpoints are selected on validation loss only. Metrics per epoch: finger-down F1 over
target frames and position error (fraction of the screen) while the finger is down.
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


def load_clips(directory, split):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    clips = []
    for row in manifest['recordings']:
        if row['split'] != split:
            continue
        d = np.load(directory/f"{row['id']}.npz")
        inputs, targets, valid = chunk_targets(d['states'], manifest['lag'])
        k = len(valid)
        frames = d['frames'][:k*CHUNK].reshape(k, CHUNK, *d['frames'].shape[1:])
        clips.append(dict(id=row['id'], frames=frames, inputs=inputs, targets=targets, valid=valid))
    return manifest, clips


def batch(clips, device, augment=False):
    k = max(len(c['valid']) for c in clips)
    h, w = clips[0]['frames'].shape[2:4]
    frames = torch.zeros(len(clips), k, CHUNK, 3, h, w)
    states = torch.zeros(len(clips), k, CHUNK, 7)
    targets = torch.zeros_like(states)
    valid = torch.zeros(len(clips), k, dtype=torch.bool)
    padding = torch.ones(len(clips), k, dtype=torch.bool)
    for i, c in enumerate(clips):
        n = len(c['valid'])
        f = torch.from_numpy(c['frames']).permute(0, 1, 4, 2, 3).float()/255
        if augment:
            f = (f*random.uniform(.85, 1.15)+random.uniform(-.05, .05)).clamp(0, 1)
        frames[i, :n] = f
        states[i, :n] = torch.from_numpy(c['inputs'])
        targets[i, :n] = torch.from_numpy(c['targets'])
        valid[i, :n] = torch.from_numpy(c['valid'])
        padding[i, :n] = False
    return [t.to(device) for t in (frames, states, targets, valid, padding)]


@torch.no_grad()
def evaluate(model, clips, device, batch_size=4):
    model.eval()
    totals = dict(loss=0., n=0, tp=0, fp=0, fn=0, xy_err=0., xy_n=0)
    for i in range(0, len(clips), batch_size):
        frames, states, targets, valid, padding = batch(clips[i:i+batch_size], device)
        raw = model(frames, states, padding)
        value, _ = loss(raw, targets, valid)
        totals['loss'] += float(value)*int(valid.sum()); totals['n'] += int(valid.sum())
        out = decode(raw); v = valid[..., None]
        for d, (cx, cy) in zip(DOWN[:2], XY):
            pred, true = (out[..., d] > .5) & v, (targets[..., d] > .5) & v
            totals['tp'] += int((pred & true).sum()); totals['fp'] += int((pred & ~true).sum()); totals['fn'] += int((~pred & true).sum())
            err = (out[..., [cx, cy]]-targets[..., [cx, cy]]).norm(dim=-1)
            totals['xy_err'] += float(err[true].sum()); totals['xy_n'] += int(true.sum())
    p = totals['tp']/max(totals['tp']+totals['fp'], 1); r = totals['tp']/max(totals['tp']+totals['fn'], 1)
    return dict(loss=totals['loss']/max(totals['n'], 1), down_f1=2*p*r/max(p+r, 1e-9), down_precision=p, down_recall=r,
                xy_error=totals['xy_err']/max(totals['xy_n'], 1))


def train(dataset, out, *, epochs=60, batch_size=4, lr=3e-4, cfg=Config(), device='cpu', seed=0, log=print, max_seconds=None):
    random.seed(seed); torch.manual_seed(seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest, train_clips = load_clips(dataset, 'train')
    _, val_clips = load_clips(dataset, 'validation')
    model = ChunkPolicy(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    steps = epochs*math.ceil(len(train_clips)/batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    history, best = [], None
    start = time.monotonic()
    for epoch in range(epochs):
        model.train(); random.shuffle(train_clips); parts = []
        for i in range(0, len(train_clips), batch_size):
            frames, states, targets, valid, padding = batch(train_clips[i:i+batch_size], device, augment=True)
            value, part = loss(model(frames, states, padding), targets, valid)
            opt.zero_grad(); value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); sched.step(); parts.append(float(value))
        metrics = evaluate(model, val_clips, device)
        row = dict(epoch=epoch, train_loss=float(np.mean(parts)), **{f'val_{k}': v for k, v in metrics.items()},
                   seconds=time.monotonic()-start)
        history.append(row); log(json.dumps(row))
        if best is None or metrics['loss'] < best['val_loss']:
            best = row
            save(model, out/'best.pt', lag=manifest['lag'], epoch=epoch, dataset=str(dataset), val=metrics,
                 max_chunks=max(len(c['valid']) for c in train_clips))
        (out/'history.json').write_text(json.dumps(dict(best=best, history=history), indent=1))
        if max_seconds and time.monotonic()-start > max_seconds:
            log('time cap reached'); break
    return best, history
