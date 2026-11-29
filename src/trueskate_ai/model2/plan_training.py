"""Train the planning Model 2 (plan_policy) on a touch_state_v1 dataset directory.

Same clips, augmentations and learning-rate schedule as chunk_training; the planner is
trained with teacher forcing (each step is given the operator's previous state, lightly
jittered), or with cfg.flow by flow matching on whole plans. Checkpoints are selected on validation: F1 of presses and lifts (frames where the
finger state changes; plain down F1 rewards copying the given state) minus position error.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .chunk_policy import DOWN, XY, decode
from .chunk_training import PolicyBatch, STILL_FRAMES, load_clips, lr_factor, still_start, strong_jitter
from .plan_policy import OUTCOMES, PlanConfig, PlanPolicy, decode_plan, flow_targets, plan_loss, plan_targets, save

INPUT_JITTER = .01      # position noise on the planner's given states (fraction of the screen)
BLANK = (.5, .3, .9)    # blank: share of clips, and range of the share of their chunks whose frames are blanked


def batch(clips, model_cfg, device, augment=False, *, still=False, strong=False, blank=False, rng=None):
    """blank: hide the frames of random chunks so only the touch history tells the model where it is in
    the routine; otherwise the screen always does, and it never learns to use its own touches (it pushed
    a 4th time live, and deleting pushes from its history did not change its pop)."""
    chunk, lag = model_cfg.chunk, clips[0]['lag']
    rows = []
    for c in clips:
        frames, states = c['raw_frames'], c['raw_states']
        if augment and still and c.get("timeline") is None and rng.random() >= 1/3:
            frames, states = still_start(frames, states, rng)
        k = len(states)//chunk
        if model_cfg.flow:
            given, target, mask, end, valid = flow_targets(states, lag, chunk, model_cfg.flow)
        else:
            given, target, mask, end, valid = plan_targets(states, lag, chunk, model_cfg.horizon)
        rows.append((frames[:k*chunk].reshape(k, chunk, *frames.shape[1:]), states[:k*chunk].reshape(k, chunk, -1),
                     given, target, mask, end, valid))
    k = max(len(r[-1]) for r in rows)
    h, w = rows[0][0].shape[2:4]
    n, (g_steps, t_steps) = len(rows), (rows[0][2].shape[1], rows[0][3].shape[1])
    frames = torch.zeros(n, k, chunk, 3, h, w); states = torch.zeros(n, k, chunk, 7)
    given = torch.zeros(n, k, g_steps, 7); target = torch.zeros(n, k, t_steps, 7)
    mask = torch.zeros(n, k, t_steps, dtype=torch.bool); end = torch.zeros(n, k, t_steps)
    valid = torch.zeros(n, k, dtype=torch.bool); padding = torch.ones(n, k, dtype=torch.bool)
    if model_cfg.outcomes and any(c.get('outcome','landed') not in OUTCOMES for c in clips):
        raise ValueError("outcome-conditioned training requires a labelled outcome")
    outcome = torch.tensor([OUTCOMES.get(c.get('outcome','landed'),0) for c in clips])
    for i, (f, s, g, t, m, e, v) in enumerate(rows):
        m_ = len(v)
        f = torch.from_numpy(f).permute(0, 1, 4, 2, 3).float()/255
        if augment:
            f = strong_jitter(f, rng) if strong else (f*random.uniform(.85, 1.15)+random.uniform(-.05, .05)).clamp(0, 1)
        if augment and blank and rng.random() < BLANK[0]:
            f = f*torch.from_numpy(rng.random(m_) >= rng.uniform(*BLANK[1:])).float()[:, None, None, None, None]
        frames[i, :m_] = f; states[i, :m_] = torch.from_numpy(s)
        given[i, :m_] = torch.from_numpy(g); target[i, :m_] = torch.from_numpy(t)
        mask[i, :m_] = torch.from_numpy(m) & torch.from_numpy(v)[:, None]; end[i, :m_] = torch.from_numpy(e)
        valid[i, :m_] = torch.from_numpy(v); padding[i, :m_] = False
    if augment:
        for d, (cx, cy) in zip(DOWN[:2], XY):
            on = given[..., d:d+1]
            given[..., [cx, cy]] = (given[..., [cx, cy]]+torch.randn_like(given[..., [cx, cy]])*INPUT_JITTER*on).clamp(0, 1)
    return PolicyBatch([x.to(device) for x in (frames, states, given, target, mask, end, valid, padding, outcome)],clips)


def batch_loss(model, frames, states, given, target, mask, end, valid, padding, outcome):
    if model.cfg.flow:
        context = model(frames, states, padding, outcome)[valid]
        return model.flow.loss(context, given[valid], target[valid], mask[valid])
    return plan_loss(forward(model, frames, states, given, valid, padding, outcome), target[valid], mask[valid],
                     end[valid], model.cfg.bins, given[valid], model.cfg)[0]


def events(down, before, mask):
    """Presses and lifts: (N, W) bool downs after (N,) states -> (N, W) bool changes inside mask."""
    prev = torch.cat([before[:, None], down[:, :-1]], 1)
    return (down != prev) & mask


@torch.no_grad()
def evaluate_flow(model, clips, device, batch_size=4, tolerance=2, seed=0):
    """Fixed-noise flow loss, and sampled plans against the operator's: presses and lifts matched within
    `tolerance` frames (F1), mean position error where both are down. Keys as evaluate()."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    totals = dict(loss=0., n=0, tp=0, fp=0, fn=0, xy_err=0., xy_n=0, ctp=0, cfp=0, cfn=0)
    pool = lambda e: F.max_pool1d(e.float()[:, None], 2*tolerance+1, 1, tolerance)[:, 0] > 0
    for i in range(0, len(clips), batch_size):
        frames, states, given, target, mask, end, valid, padding, outcome = batch(clips[i:i+batch_size], model.cfg, device)
        context = model(frames, states, padding, outcome)[valid]
        given, target, mask = given[valid], target[valid], mask[valid]
        totals['loss'] += float(model.flow.loss(context, given, target, mask, g))*int(mask.sum()); totals['n'] += int(mask.sum())
        out = model.flow.sample(context, given, model.cfg.flow_steps, g)
        for d, (cx, cy) in zip(DOWN[:2], XY):
            pred, true = (out[..., d] > .5) & mask, (target[..., d] > .5) & mask
            before = given[:, -1, d] > .5
            pe, te = events(pred, before, mask), events(true, before, mask)
            totals['ctp'] += int((te & pool(pe)).sum()); totals['cfn'] += int((te & ~pool(pe)).sum())
            totals['cfp'] += int((pe & ~pool(te)).sum())
            totals['tp'] += int((pred & true).sum()); totals['fp'] += int((pred & ~true).sum()); totals['fn'] += int((~pred & true).sum())
            both = pred & true
            totals['xy_err'] += float((out[..., [cx, cy]]-target[..., [cx, cy]]).norm(dim=-1)[both].sum()); totals['xy_n'] += int(both.sum())
    p = totals['tp']/max(totals['tp']+totals['fp'], 1); r = totals['tp']/max(totals['tp']+totals['fn'], 1)
    cp = totals['ctp']/max(totals['ctp']+totals['cfp'], 1); cr = totals['ctp']/max(totals['ctp']+totals['cfn'], 1)
    return dict(loss=totals['loss']/max(totals['n'], 1), down_f1=2*p*r/max(p+r, 1e-9), down_precision=p, down_recall=r,
                change_f1=2*cp*cr/max(cp+cr, 1e-9), xy_error=totals['xy_err']/max(totals['xy_n'], 1))


def forward(model, frames, states, given, valid, padding, outcome=None):
    """Planner raw outputs for the valid chunks only: (V, H, outputs)."""
    context = model(frames, states, padding, outcome)
    return model.plan_raw(context[valid], given[valid])


@torch.no_grad()
def evaluate(model, clips, device, batch_size=4):
    model.eval()
    totals = dict(loss=0., n=0, tp=0, fp=0, fn=0, xy_err=0., xy_n=0, end_hit=0, end_n=0, ctp=0, cfp=0, cfn=0)
    for i in range(0, len(clips), batch_size):
        frames, states, given, target, mask, end, valid, padding, outcome = batch(clips[i:i+batch_size], model.cfg, device)
        raw = forward(model, frames, states, given, valid, padding, outcome)
        target, mask, end = target[valid], mask[valid], end[valid]
        given = given[valid]
        value, _ = plan_loss(raw, target, mask, end, model.cfg.bins, given, model.cfg)
        totals['loss'] += float(value)*int(mask.sum()); totals['n'] += int(mask.sum())
        out = decode_plan(raw, given, model.cfg)
        for d, (cx, cy) in zip(DOWN[:2], XY):
            pred, true = (out[..., d] > .5) & mask, (target[..., d] > .5) & mask
            before = given[..., d] > .5                    # presses and lifts: where copying the given state fails
            pc, tc = (pred != before) & mask, (true != before) & mask
            totals['ctp'] += int((pc & tc & (pred == true)).sum()); totals['cfp'] += int((pc & ~(tc & (pred == true))).sum())
            totals['cfn'] += int((tc & ~(pc & (pred == true))).sum())
            totals['tp'] += int((pred & true).sum()); totals['fp'] += int((pred & ~true).sum()); totals['fn'] += int((~pred & true).sum())
            err = (out[..., [cx, cy]]-target[..., [cx, cy]]).norm(dim=-1)
            totals['xy_err'] += float(err[true].sum()); totals['xy_n'] += int(true.sum())
        # plan length: the first step whose end probability passes 0.5 is the labelled last step
        ends = (torch.sigmoid(raw[..., -1]) > .5) & mask
        first = torch.where(ends.any(-1), ends.float().argmax(-1), torch.full_like(ends[:, 0], -1, dtype=torch.long))
        totals['end_hit'] += int((first == end.argmax(-1)).sum()); totals['end_n'] += len(first)
    p = totals['tp']/max(totals['tp']+totals['fp'], 1); r = totals['tp']/max(totals['tp']+totals['fn'], 1)
    cp = totals['ctp']/max(totals['ctp']+totals['cfp'], 1); cr = totals['ctp']/max(totals['ctp']+totals['cfn'], 1)
    return dict(loss=totals['loss']/max(totals['n'], 1), down_f1=2*p*r/max(p+r, 1e-9), down_precision=p, down_recall=r,
                change_f1=2*cp*cr/max(cp+cr, 1e-9), xy_error=totals['xy_err']/max(totals['xy_n'], 1), end_exact=totals['end_hit']/max(totals['end_n'], 1))


def train(dataset, out, *, epochs=60, batch_size=4, lr=3e-4, cfg=PlanConfig(), device='cpu', seed=0, log=print,
          max_seconds=None, still=False, strong=False, blank=False, saved=None):
    """Resumes from out/resume.pt when present (a preempted cloud worker restarts the call); saved() runs
    after each epoch's files are written (the cloud worker commits its volume there)."""
    random.seed(seed); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest, train_clips = load_clips(dataset, 'train', cfg.chunk)
    _, val_clips = load_clips(dataset, 'validation', cfg.chunk)
    model = PlanPolicy(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    steps, step = epochs*math.ceil(len(train_clips)/batch_size), 0
    max_chunks = max(len(c['valid']) for c in train_clips)+(STILL_FRAMES[1]//cfg.chunk+1 if still else 0)
    history, best, first = [], None, 0
    start = time.monotonic()
    if (out/'resume.pt').exists():
        r = torch.load(out/'resume.pt', map_location=device, weights_only=False)
        model.load_state_dict(r['model']); opt.load_state_dict(r['opt'])
        history, best, first, step = r['history'], r['best'], r['epoch']+1, r['step']
        random.setstate(r['random']); torch.set_rng_state(r['torch']); rng.bit_generator.state = r['numpy']
        start -= r['seconds']                         # the time cap and schedule count the earlier attempts too
        log(f'resumed after epoch {r["epoch"]}')
    for epoch in range(first, epochs):
        model.train(); random.shuffle(train_clips); parts = []
        for i in range(0, len(train_clips), batch_size):
            progress = max(step/steps, (time.monotonic()-start)/max_seconds if max_seconds else 0)
            for g in opt.param_groups:
                g['lr'] = lr*lr_factor(progress)
            value = batch_loss(model, *batch(train_clips[i:i+batch_size], cfg, device, augment=True, still=still,
                                             strong=strong, blank=blank, rng=rng))
            opt.zero_grad(); value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); step += 1; parts.append(float(value))
        metrics = (evaluate_flow if cfg.flow else evaluate)(model, val_clips, device)
        row = dict(epoch=epoch, train_loss=float(np.mean(parts)), **{f'val_{k}': v for k, v in metrics.items()},
                   seconds=time.monotonic()-start)
        history.append(row); log(json.dumps(row))
        kept = dict(lag=manifest['lag'], dataset=str(dataset), val=metrics, max_chunks=max_chunks, still=still, strong=strong, blank=blank)
        score = metrics['change_f1']-metrics['xy_error']   # presses and lifts; plain down F1 rewards copying the input
        if best is None or score > best['val_change_f1']-best['val_xy_error']:
            best = row
            save(model, out/'best.pt', epoch=epoch, **kept)
        save(model, out/'last.pt', epoch=epoch, **kept)
        (out/'history.json').write_text(json.dumps(dict(best=best, history=history), indent=1))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch, step=step, history=history, best=best,
                        random=random.getstate(), torch=torch.get_rng_state(), numpy=rng.bit_generator.state,
                        seconds=time.monotonic()-start), out/'resume.tmp')
        (out/'resume.tmp').replace(out/'resume.pt')
        if saved:
            saved()
        if max_seconds and time.monotonic()-start > max_seconds:
            log('time cap reached'); break
    return best, history
