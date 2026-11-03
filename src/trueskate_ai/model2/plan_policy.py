"""Planning Model 2: the chunked transformer's context, then a touch plan.

With cfg.flow the plan is the next `flow` frames after the committed ones, written all at once by
flow matching (FlowHead). Otherwise (checkpoints up to plan-06) it is written frame by frame:

The causal transformer over chunks (chunk_policy) reads the frames and own touches so far. A
planner then writes the touch states of the frames after the chunk one at a time, each step
seeing the state it wrote before (like a language model writing text), and decides itself
when the plan ends: it plans through the end of the touch it is in or about to start, and
stops early when nothing is due. Live play re-plans every chunk; the frames already committed
(the `lag` frames before a new plan takes effect) are fed to the planner as a fixed prefix, so
it always knows where its finger is.

Step j predicts the state of frame j after the chunk's last frame (frame 0); steps 1..lag are
the committed prefix and carry no loss.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .chunk_policy import DOWN, XY, ChunkPolicy, Config, _axis_logits, decode, soft_targets
from .touch_dataset import STATE_DIM

HORIZON = 60            # longest plan in frames (1 s at 60 fps)
OUTCOMES = {'failed': 0, 'landed': 1}   # attempt outcome input; live play always asks for 'landed'
MOTION_RANGE = .16      # motion: largest per-frame move per axis (operator p99.9 0.12, max 0.23)
FLOW_PREFIX = 32        # flow: most committed frames (lag+1) a plan can follow


@dataclass
class PlanConfig(Config):
    bins: int = 128
    horizon: int = HORIZON
    outcomes: bool = False  # condition on the attempt's outcome (failed attempts teach what not to do)
    motion: bool = False    # a held finger's position comes from a predicted per-frame move, not a fresh absolute
                            # cell each frame (absolute cells snapped between favourite spots: stair-step pushes)
    motion_bins: int = 64   # move cells per axis over +-MOTION_RANGE
    flow: int = 0           # >0: frames per plan, all written at once by FlowHead (no frame-by-frame GRU)
    flow_layers: int = 3
    flow_steps: int = 10    # refinement passes from noise to plan
    flow_relative: bool = False  # a finger down at the last committed frame plans offsets from there (plan-07's
                                 # absolute plans jumped where each new plan took over: p95 15% vs 6% inside)


class PlanPolicy(ChunkPolicy):
    def __init__(self, cfg: PlanConfig = PlanConfig()):
        if not cfg.bins:
            raise ValueError('the planner needs binned positions')
        super().__init__(cfg)
        w = cfg.width
        self.head = nn.Identity()
        if cfg.outcomes:
            self.outcome = nn.Embedding(len(OUTCOMES), w)
        if cfg.flow:
            self.flow = FlowHead(w, cfg.heads, cfg.flow_layers, cfg.dropout, cfg.flow, cfg.flow_relative)
            return
        self.step_state = nn.Linear(STATE_DIM, w)
        self.step_position = nn.Embedding(cfg.horizon+1, w)
        self.step_context = nn.Linear(w, w)
        self.start = nn.Linear(w, w)
        self.planner = nn.GRU(w, w, batch_first=True)
        self.out = nn.Linear(w, len(DOWN)+4*cfg.bins+(4*cfg.motion_bins if cfg.motion else 0)+1)
        # downs, x/y cells per finger, [x/y move cells per finger], plan ends here

    def forward(self, frames, states, padding=None, outcome=None):
        """Context per chunk; outcome (B,) long, OUTCOMES values (default landed)."""
        return self.readout(self.condition(self.tokens(frames, states), outcome), padding)

    def condition(self, tokens, outcome=None):
        """Add the outcome to every chunk token (B, K, w); no-op without cfg.outcomes."""
        if not self.cfg.outcomes:
            return tokens
        if outcome is None:
            outcome = torch.full(tokens.shape[:1], OUTCOMES['landed'], dtype=torch.long, device=tokens.device)
        return tokens+self.outcome(outcome)[:, None]

    def readout(self, tokens, padding=None):
        """Context per chunk (B, K, width)."""
        b, k = tokens.shape[:2]
        x = tokens+self.position(torch.arange(k, device=tokens.device))
        causal = torch.triu(torch.ones(k, k, dtype=torch.bool, device=x.device), 1)
        return self.transformer(x, mask=causal, src_key_padding_mask=padding)

    @torch.no_grad()
    def readout_step(self, token, cache):
        """Live play: the newest chunk's context (width,) from its token (width,), the same as readout()[-1] for
        the whole history but at a cost that does not grow with it (a growing re-read hit 42 ms a decision and
        starved the capture). cache: a list this fills, one tensor of normed keys per layer; reset it per episode."""
        layers = self.transformer.layers
        if not cache:
            cache.extend([None]*len(layers))
        k = 0 if cache[0] is None else len(cache[0])
        x = (token+self.position.weight[k])[None]
        for i, layer in enumerate(layers):            # norm_first: x + attn(norm1 x), then + ff(norm2 .)
            n = layer.norm1(x)
            cache[i] = n if cache[i] is None else torch.cat([cache[i], n])
            h = x+layer.self_attn(n[None], cache[i][None], cache[i][None], need_weights=False)[0][0]
            x = h+layer._ff_block(layer.norm2(h))
        if self.transformer.norm is not None:
            x = self.transformer.norm(x)
        return x[0]

    def _steps(self, context, given, first, hidden=None):
        """context (N, w); given (N, J, 7) states of frames first..first+J-1 -> raw for frames first+1.., hidden."""
        j = torch.arange(first, first+given.shape[1], device=given.device).clamp(max=self.cfg.horizon)
        x = self.step_state(given)+self.step_position(j)+self.step_context(context)[:, None]
        if hidden is None:
            hidden = torch.tanh(self.start(context))[None]
        y, hidden = self.planner(x, hidden)
        return self.out(y), hidden

    def plan_raw(self, context, given):
        """Teacher forcing: given (N, H, 7) states of frames 0..H-1 -> raw (N, H, outputs) for frames 1..H."""
        return self._steps(context, given, 0)[0]

    @torch.no_grad()
    def generate(self, context, last, prefix, threshold=.5, sample=None, max_steps=None, guide=None, keep=None,
                 noise=None, candidates=1):
        """context (w,); last (7,) state of the chunk's last frame; prefix (lag, 7) committed states of
        frames 1..lag. Returns (states (L, 7) for frames lag+1..lag+L with downs 0/1, down probabilities).
        sample: a torch.Generator to draw presses (a finger that was up) from their probability: a press
        is a rare per-frame event, so a 0.5 threshold almost never starts one. Holds and lifts, and
        everything when sample is None, use the threshold. max_steps: stop after this many frames (live play: the
        next decision replaces the plan a chunk later, and writing 50-frame plans took 46 ms a decision on the rig).
        Flow only: guide = (states (G, 7), weights (G,)) the plan's first G frames should keep to (FlowHead.sample);
        keep: a list that receives the whole unthresholded plan (W, 7), to guide the next one."""
        given = torch.cat([last[None], prefix])[None].float()
        if self.cfg.flow:
            return self._flow_generate(context, given, threshold, sample, max_steps, guide, keep, noise, candidates)
        before = given[0, -1].clone()
        raw, hidden = self._steps(context[None], given, 0)
        step, out, probs = given.shape[1], [], []
        while True:
            state = decode_plan(raw[:, -1:], before[None, None], self.cfg)[0, 0]
            p = state[list(DOWN)].clone()
            for i, d in enumerate(DOWN):
                if sample is not None and before[d] < .5:      # press: a rare per-frame event, so draw it
                    state[d] = float(torch.rand((), generator=sample) < state[d])
                else:                                          # hold or lift: likely either way, threshold it
                    state[d] = float(state[d] > threshold)
                if i < len(XY) and not state[d]:
                    state[list(XY[i])] = 0.
            out.append(state); probs.append(p); before = state
            ended = torch.sigmoid(raw[0, -1, -1]) > .5 and len(out) >= self.cfg.chunk   # cover the next decision
            if ended or step >= self.cfg.horizon or (max_steps and len(out) >= max_steps):
                break
            raw, hidden = self._steps(context[None], state[None, None], step, hidden)
            step += 1
        return torch.stack(out), torch.stack(probs)

    def _flow_generate(self, context, given, threshold, sample, max_steps, guide=None, keep=None, noise=None,
                       candidates=1, pull=False):
        """One whole plan; sample: the torch.Generator for its starting noise. noise: (G, 7) starting noise for the
        first G frames (the rest drawn). candidates > 1 with guide: draw that many, keep the one nearest the guide."""
        n = candidates if guide is not None else 1
        x0 = torch.randn((n, self.flow.window, STATE_DIM), generator=sample)
        if noise is not None:
            x0[:, :len(noise)] = noise[:self.flow.window]
        plans = self.flow.sample(context[None].expand(n, -1), given.expand(n, -1, -1), self.cfg.flow_steps, sample,
                                 (guide[0][None].expand(n, -1, -1), guide[1]) if guide is not None and pull else None, x0)
        i = 0
        if n > 1:
            g = min(len(guide[0]), plans.shape[1])
            i = int((((plans[:, :g]-guide[0][None, :g]).abs().amax(-1))*guide[1][None, :g]).sum(1).argmin())
        state = plans[i].clone()
        if keep is not None:
            keep.append(dict(plan=state.clone(), noise=x0[i]))
        probs = state[:, list(DOWN)].clone()
        for i, d in enumerate(DOWN):
            state[:, d] = (state[:, d] > threshold).float()
            if i < len(XY):
                state[:, list(XY[i])] *= state[:, d:d+1]
        return state[:max_steps], probs[:max_steps]


def time_features(t, width):
    """Flow time (N,) in 0..1 -> sinusoidal features (N, width)."""
    half = width//2
    f = torch.exp(-math.log(1000.)*torch.arange(half, device=t.device)/half)
    a = 1000*t[:, None]*f
    return torch.cat([a.sin(), a.cos()], -1)


def to_flow(states, shift=0.):
    """Touch states (downs 0/1, positions 0..1) -> flow units, about -1..1; shift from FlowHead.shift."""
    return 2*states-1-shift


def from_flow(x, shift=0.):
    """Flow units -> touch states with downs as probabilities."""
    return ((x+1+shift)/2).clamp(0, 1)


class FlowHead(nn.Module):
    """Writes a whole plan at once by flow matching (as Diffusion Policy and pi0 do): starting from noise,
    `steps` passes move every frame of the plan toward a likely one, each pass attending to the context, the
    committed frames and the whole plan so far. The frame-by-frame planner was handed its previous frame's
    answer, and at 60 fps 97% of finger-frames repeat it, so copying was nearly free: plan-06 never lifted its
    pop (FAST, Pertsch et al. 2025, show the same for per-step action tokens). Here no answer is given."""

    def __init__(self, width, heads, layers, dropout, window, relative=False):
        super().__init__()
        self.width, self.window, self.relative = width, window, relative
        self.context = nn.Linear(width, width)
        self.state = nn.Linear(STATE_DIM, width)       # committed frames
        self.noisy = nn.Linear(STATE_DIM, width)       # the plan being written
        self.position = nn.Embedding(1+FLOW_PREFIX+window, width)
        self.time = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4*width, dropout, batch_first=True, norm_first=True,
                                           activation='gelu')
        self.net = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(width, STATE_DIM)

    def velocity(self, context, prefix, x, t):
        """context (N, w); prefix (N, P, 7) committed states; x (N, W, 7) plan in flow units at flow time t (N,)
        (0 noise .. 1 plan) -> its direction of travel (N, W, 7)."""
        p, pos = prefix.shape[1], self.position.weight
        if p > FLOW_PREFIX:
            raise ValueError(f'{p} committed frames; at most {FLOW_PREFIX}')
        c = self.context(context)[:, None]+pos[0]
        pre = self.state(prefix)+pos[1+FLOW_PREFIX-p:1+FLOW_PREFIX]
        win = self.noisy(x)+pos[1+FLOW_PREFIX:1+FLOW_PREFIX+x.shape[1]]+self.time(time_features(t, self.width))[:, None]
        return self.out(self.net(torch.cat([c, pre, win], 1))[:, 1+p:])

    def shift(self, prefix):
        """relative: (N, 1, 7) that makes a finger held at the last committed frame plan its offset from there
        (flow units 2*(xy - held xy)); zero for downs, lifted fingers and absolute plans."""
        shift = torch.zeros_like(prefix[:, -1:])
        if self.relative:
            for d, (cx, cy) in zip(DOWN[:2], XY):
                held = (prefix[:, -1:, d:d+1] > .5).float()
                shift[..., [cx, cy]] = held*(2*prefix[:, -1:, [cx, cy]]-1)
        return shift

    def loss(self, context, prefix, target, mask, generator=None):
        """Mean squared error of the direction from noise to the operator's plan target (N, W, 7) over frames in
        mask (N, W). Flow time is drawn logit-normal (most passes are mid-way)."""
        x1 = to_flow(target, self.shift(prefix))
        x0 = torch.randn(x1.shape, generator=generator, device=x1.device)
        t = torch.sigmoid(torch.randn(len(x1), generator=generator, device=x1.device))
        v = self.velocity(context, prefix, (1-t[:, None, None])*x0+t[:, None, None]*x1, t)
        m = mask.float()
        return (((v-(x1-x0))**2).mean(-1)*m).sum()/m.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, context, prefix, steps, generator=None, guide=None, x0=None):
        """-> plans (N, W, 7), downs as probabilities. guide: (states (N, G, 7), weights (G,) in 0..1): each
        pass pulls the predicted finished plan's first G frames toward those states, so that over all passes
        frame j ends weights[j] of the way there (real-time chunking, Black et al. 2025, with the model's
        Jacobian taken as identity): consecutive live plans then agree unless the screen says otherwise."""
        shift = self.shift(prefix)
        x = torch.randn((len(context), self.window, STATE_DIM), generator=generator, device=context.device) if x0 is None else x0.clone()
        if guide is not None:
            target, w = guide
            g = min(target.shape[1], self.window)
            target = to_flow(target[:, :g], shift)
            per_pass = (1-(1-w[:g].clamp(0, .999))**(1/steps))[None, :, None]   # compounds to w over the passes
        for i in range(steps):
            t = torch.full((len(x),), i/steps, device=x.device)
            v = self.velocity(context, prefix, x, t)
            if guide is not None:
                end = x[:, :g]+(1-i/steps)*v[:, :g]                             # where this pass heads
                v[:, :g] = v[:, :g]+per_pass*(target-end)/(1-i/steps)
            x = x+v/steps
        return from_flow(x, shift)


def split(raw, cfg):
    """Raw planner outputs -> (downs + absolute cells, move cells or None, end logit)."""
    n = len(DOWN)+4*cfg.bins
    return raw[..., :n], (raw[..., n:-1].unflatten(-1, (4, cfg.motion_bins)) if cfg.motion else None), raw[..., -1]


def cell_values(logits, window=2):
    """(…, bins) logits -> value in 0..1: the most likely cell, refined within `window` cells (as decode)."""
    bins = logits.shape[-1]
    idx = torch.arange(bins, device=logits.device)
    near = (idx-logits.argmax(-1, keepdim=True)).abs() <= window
    p = torch.softmax(logits.masked_fill(~near, float('-inf')), -1)
    return (p*(idx+.5)/bins).sum(-1)


def decode_plan(raw, given, cfg):
    """Raw (…, outputs) and the previous frame's states (…, 7) -> touch states (…, 7), downs as probabilities.
    With cfg.motion, a finger down in `given` and still likely down moves from its given position."""
    base, motion, _ = split(raw, cfg)
    out = decode(base, cfg.bins)
    if motion is not None:
        move = cell_values(motion)*2*MOTION_RANGE-MOTION_RANGE           # (…, 4)
        for f, (d, (cx, cy)) in enumerate(zip(DOWN[:2], XY)):
            held = ((given[..., d] > .5) & (out[..., d] > .5))[..., None]
            moved = (given[..., [cx, cy]]+move[..., 2*f:2*f+2]).clamp(0, 1)
            out[..., [cx, cy]] = torch.where(held, moved, out[..., [cx, cy]])
    return out


def plan_targets(states, lag, chunk, horizon=HORIZON):
    """Per chunk k (last frame e = (k+1)*chunk-1): given (n, H, 7) = states of frames e..e+H-1,
    target (n, H, 7) = frames e+1..e+H, mask (n, H) = steps with a loss (lag < j <= length),
    end (n, H) = 1 at the plan's last step, valid (n,) = room for at least lag+chunk frames.
    A plan lasts through the end of the touch under way or starting within `chunk` frames after the
    lag (the first lifted frame after it), or lag+chunk frames when no touch is due yet; at most
    `horizon`. A touch further off is left to a later decision: planning it early taught the
    model to keep placing it near the end of every plan, so live it was postponed forever (plan-01)."""
    states = np.asarray(states, np.float32)
    t = len(states); n = t//chunk
    pad = np.concatenate([states, np.zeros((horizon+1, states.shape[1]), np.float32)])
    down = np.concatenate([states[:, list(DOWN)].max(1) > .5, np.zeros(horizon+1, bool)])
    given = np.zeros((n, horizon, states.shape[1]), np.float32); target = np.zeros_like(given)
    mask = np.zeros((n, horizon), bool); end = np.zeros((n, horizon), np.float32); valid = np.zeros(n, bool)
    for k in range(n):
        e = (k+1)*chunk-1
        given[k] = pad[e:e+horizon]; target[k] = pad[e+1:e+1+horizon]
        room = min(horizon, t-1-e)
        if room < lag+chunk:
            continue
        valid[k] = True
        steps = down[e+1:e+1+horizon]                     # steps[j-1] = frame e+j down
        later = np.flatnonzero(steps[lag:lag+chunk])     # a touch under way or due before the next decision
        length = lag+chunk
        if len(later):
            j0 = lag+later[0]                             # index of first down step at or after lag+1
            ups = np.flatnonzero(~steps[j0:])
            length = j0+ups[0]+1 if len(ups) else horizon
        length = min(max(length, lag+chunk), room)      # always cover frames up to the next decision
        mask[k, lag:length] = True; end[k, length-1] = 1.
    return given, target, mask, end, valid


def fill_lifted(states):
    """A lifted finger's position (0, 0 in the states) -> slides from where it last lifted to where it next
    presses (held before its first and after its last touch; centre if it never touches), so a flow plan is
    a smooth signal everywhere and its lifted frames say where the next touch lands."""
    s = np.array(states, np.float32)
    frames = np.arange(len(s))
    for d, (cx, cy) in zip(DOWN[:2], XY):
        on = s[:, d] > .5
        for c in (cx, cy):
            s[~on, c] = np.interp(frames[~on], frames[on], s[on, c]) if on.any() else .5
    return s


def flow_targets(states, lag, chunk, window):
    """Per chunk k (last frame e): given (n, lag+1, 7) = states of frames e..e+lag (the chunk's last frame and
    the committed ones), target (n, window, 7) = frames e+lag+1.. with lifted positions filled, mask (n, window)
    = frames inside the clip, end (n, window) zeros, valid (n,) as plan_targets."""
    states = np.asarray(states, np.float32)
    t = len(states); n = t//chunk
    pad = np.zeros((lag+1+window, states.shape[1]), np.float32)
    raw, filled = np.concatenate([states, pad]), np.concatenate([fill_lifted(states), pad])
    given = np.stack([raw[(k+1)*chunk-1:(k+1)*chunk+lag] for k in range(n)])
    target = np.stack([filled[(k+1)*chunk+lag:(k+1)*chunk+lag+window] for k in range(n)])
    first = (np.arange(n)+1)*chunk+lag                       # frame index of each plan's first frame
    mask = first[:, None]+np.arange(window)[None] < t
    valid = t-1-((np.arange(n)+1)*chunk-1) >= lag+chunk
    return given, target, mask & valid[:, None], np.zeros((n, window), np.float32), valid


def plan_loss(raw, target, mask, end, bins, given=None, cfg=None):
    """BCE on downs and on plan end, cross-entropy on cells where a finger is down; steps in mask. With
    cfg.motion, also cross-entropy on the move from the given state where the finger stays down."""
    motion = split(raw, cfg)[1] if cfg is not None and cfg.motion else None
    if cfg is not None:
        raw = torch.cat([split(raw, cfg)[0], raw[..., -1:]], -1)
    m = mask.float()
    downs = F.binary_cross_entropy_with_logits(raw[..., :len(DOWN)], target[..., list(DOWN)], reduction='none')
    down_loss = (downs*m[..., None]).sum()/(m.sum()*len(DOWN)).clamp(min=1)
    end_loss = (F.binary_cross_entropy_with_logits(raw[..., -1], end, reduction='none')*m).sum()/m.sum().clamp(min=1)
    ce, weight = 0., 0.
    for f, (d, (cx, cy)) in enumerate(zip(DOWN[:2], XY)):
        w = target[..., d]*m
        logits = _axis_logits(raw[..., :-1], bins)[..., 2*f:2*f+2, :]
        ce = ce+((-(soft_targets(target[..., [cx, cy]], bins)*F.log_softmax(logits, -1)).sum(-1)).sum(-1)*w).sum()
        weight = weight+2*w.sum()
    xy = ce/weight.clamp(min=1)
    parts = dict(down_bce=float(down_loss), end_bce=float(end_loss), xy_ce=float(xy))
    if motion is None:
        return down_loss+end_loss+xy, parts
    ce, weight = 0., 0.
    for f, (d, (cx, cy)) in enumerate(zip(DOWN[:2], XY)):
        w = target[..., d]*(given[..., d] > .5).float()*m
        move = ((target[..., [cx, cy]]-given[..., [cx, cy]])+MOTION_RANGE)/(2*MOTION_RANGE)
        logp = F.log_softmax(motion[..., 2*f:2*f+2, :], -1)
        ce = ce+((-(soft_targets(move, cfg.motion_bins)*logp).sum(-1)).sum(-1)*w).sum()
        weight = weight+2*w.sum()
    move_ce = ce/weight.clamp(min=1)
    parts['move_ce'] = float(move_ce)
    return down_loss+end_loss+xy+move_ce, parts


def save(model, path, **meta):
    torch.save(dict(kind='plan', config=asdict(model.cfg), state=model.state_dict(), meta=meta), path)


def load(path, map_location='cpu'):
    blob = torch.load(path, map_location=map_location)
    cfg = dict(blob['config']); cfg['image_hw'] = tuple(cfg['image_hw'])
    model = PlanPolicy(PlanConfig(**cfg))
    model.load_state_dict(blob['state'])
    return model, blob['meta']


def load_any(path, map_location='cpu'):
    """A planning or a plain chunked checkpoint."""
    if torch.load(path, map_location=map_location).get('kind') == 'plan':
        return load(path, map_location)
    from .chunk_policy import load as load_chunk
    return load_chunk(path, map_location)
