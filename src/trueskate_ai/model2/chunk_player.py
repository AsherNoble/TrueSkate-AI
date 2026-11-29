"""Live loop for the chunked Model 2: 60 fps capture in, BLE digitizer touches out.

Every `chunk` new frames (model.cfg.chunk) the model sees them plus the touch states that
took effect during them, and predicts the states of the `chunk` frames starting `lag` frames after the
chunk. Predictions are effect times; each state is sent `command_delay_s` early (the
measured command -> visible delay), so it lands on the frame it was predicted for. A
sender thread keeps sending the current state (which also keeps the board's 100 ms
auto-lift from firing). Fingers that would leave the usable region are lifted instead.
"""
from __future__ import annotations

import bisect
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from .chunk_policy import DOWN, XY, decode
from .touch_dataset import SIZE, STATE_DIM

FRAME_S = 1/60
EPS_S = 1e-6        # timeline times and lookups are sums of floats; compare with this slack
UP = np.zeros(STATE_DIM, np.float32)


def to_fingers(state, threshold=.5):
    """7-vector -> ([(down, x, y), (down, x, y)], spin) for LiveTouch.frame."""
    fingers = [(int(state[0] > threshold), float(np.clip(state[1], 0, 1)), float(np.clip(state[2], 0, 1))),
               (int(state[3] > threshold), float(np.clip(state[4], 0, 1)), float(np.clip(state[5], 0, 1)))]
    return fingers, bool(state[6] > threshold)


def binarize(state, threshold=.5):
    """What a planned state does on screen, in the training layout: down columns 0/1 and a
    lifted finger's position 0 (touch_states writes 0, 0 for lifted fingers)."""
    s = np.array(state, np.float32)
    for d in DOWN:
        s[d] = float(state[d] > threshold)
    for d, (cx, cy) in zip(DOWN[:2], XY):
        if not s[d]:
            s[cx] = s[cy] = 0.
    return s


PLAN_AHEAD = 4          # live plans cover this many decisions; only the first is played unless decisions run late
KEEP_TAU = 8.           # flow plans: frame j of a new plan keeps exp(-j/KEEP_TAU) of the previous plan's matching frame
                        # (fresh plans every 50 ms disagreed on 15-28% of shared frames: sporadic gestures, live-13)


@dataclass
class Timeline:
    """Effect-time touch states; later predictions replace earlier ones from their start on."""
    times: list = field(default_factory=list)
    states: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def plan(self, start_s, states, step_s=FRAME_S):
        with self.lock:
            cut = bisect.bisect_left(self.times, start_s-EPS_S)
            del self.times[cut:], self.states[cut:]
            for j, s in enumerate(states):
                self.times.append(start_s+j*step_s); self.states.append(np.asarray(s, np.float32))

    def at(self, t_s):
        """State in effect at time t_s: the last planned one at or before t_s, lifted after the plan ends."""
        with self.lock:
            i = bisect.bisect_right(self.times, t_s+EPS_S)-1
            if i < 0 or t_s-self.times[i] > 1.5*FRAME_S:
                return UP
            return self.states[i]

    def lift_fingers(self, t_s):
        """Record that the fingers were lifted for the state in effect at t_s (spin kept)."""
        with self.lock:
            i = bisect.bisect_right(self.times, t_s+EPS_S)-1
            if i >= 0 and t_s-self.times[i] <= 1.5*FRAME_S:
                s = self.states[i].copy(); s[:6] = 0; self.states[i] = s


def frame_input(rgb):
    """Live 207x448 RGB -> model frame (same size as the dataset)."""
    return cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA)


class Player:
    def __init__(self, model, lag, *, command_delay_s=.16, threshold=.5, release=None, device='cpu', max_chunks=300, seed=None,
                 keep_tau=KEEP_TAU, keep_mode='noise', candidates=8):
        """max_chunks: decisions per episode; keep it within the clip lengths seen in training, whose
        later position embeddings are untrained. release: a finger that is down stays down until its
        probability falls below this (default: threshold), so a hesitant model does not flicker.
        keep_tau: see KEEP_TAU; None plans each flow plan afresh."""
        self.model, self.lag, self.delay, self.threshold = model.eval(), lag, command_delay_s, threshold
        self.release = threshold if release is None else release
        self.sampler = None if seed is None else torch.Generator().manual_seed(seed)   # planner: sample presses and lifts
        self.device, self.max_chunks = device, max_chunks
        self.timeline = Timeline()
        self.chunk = model.cfg.chunk
        self.tokens, self.states = [], []          # per chunk: cached input token and (chunk, 7) fed-back states
        self.decisions, self.cache = [], []        # cache: planner's per-layer keys (readout_step)
        self.keep_tau, self.previous = keep_tau, None   # previous: (start_s, whole unthresholded flow plan, its noise)
        self.keep_mode, self.candidates = keep_mode, candidates

    def reset(self):
        self.tokens.clear(); self.states.clear(); self.decisions = []; self.timeline = Timeline(); self.cache = []
        self.previous = None

    @torch.no_grad()
    def decide(self, chunk):
        """chunk: self.chunk reader frames (arrival_s, index, rgb). Plans the next touches; returns the decision row."""
        t0 = time.monotonic()
        rgb = np.stack([frame_input(f[2]) for f in chunk])
        frames = (torch.from_numpy(rgb).permute(0, 3, 1, 2).float()/255)[None, None].to(self.device)
        # What actually took effect on these frames (the timeline at their arrival times).
        states = torch.from_numpy(np.stack([binarize(self.timeline.at(f[0]), self.threshold) for f in chunk]))
        self.states.append(states)
        token = self.model.tokens(frames, states[None, None].to(self.device))
        if hasattr(self.model, 'condition'):       # planner: ask for a landed attempt
            token = self.model.condition(token)
        self.tokens.append(token[0, 0])
        if len(self.tokens) > self.max_chunks:
            raise RuntimeError(f'episode longer than the {self.max_chunks} chunks of trained context')
        tokens = torch.stack(self.tokens)[None]
        last_arrival = chunk[-1][0]
        start = last_arrival+(self.lag+1)*FRAME_S
        if hasattr(self.model, 'generate'):        # planner: writes the plan step by step after the committed frames
            context = self.model.readout_step(token[0, 0], self.cache)   # same as readout(tokens)[0, -1], flat cost
            prefix = torch.from_numpy(np.stack([binarize(self.timeline.at(last_arrival+j*FRAME_S), self.threshold)
                                                for j in range(1, self.lag+1)]))
            guide, keep = self.guide(start), []
            noise = self.shifted_noise(start) if 'noise' in self.keep_mode else None
            planned, probs = self.model._flow_generate(context, torch.cat([states[-1][None], prefix])[None].float(),
                                                       self.threshold, self.sampler, PLAN_AHEAD*self.chunk, guide, keep,
                                                       noise, self.candidates if 'bid' in self.keep_mode else 1,
                                                       pull='guide' in self.keep_mode) \
                if getattr(self.model.cfg, 'flow', 0) else \
                self.model.generate(context, states[-1], prefix, self.threshold, sample=self.sampler,
                                    max_steps=PLAN_AHEAD*self.chunk)
            if keep:
                self.previous = (start, keep[0]['plan'], keep[0]['noise'])
            out = planned.cpu().numpy()
            self.timeline.plan(start, out)
        else:
            out = decode(self.model.readout(tokens), self.model.cfg.bins)[0, -1].cpu().numpy()
            self.timeline.plan(start, self.hold(out, self.timeline.at(start-FRAME_S)))   # the row keeps probabilities
        row = dict(chunk=len(self.tokens)-1, last_index=int(chunk[-1][1]), last_arrival_s=last_arrival,
                   effect_start_s=start, infer_ms=(time.monotonic()-t0)*1000, states=out.round(3).tolist())
        self.decisions.append(row)
        return row


    def guide(self, start):
        """The previous flow plan's frames from `start` on, and how much the new plan keeps to each."""
        if self.keep_tau is None or self.previous is None:
            return None
        start0, plan, _ = self.previous
        skip = round((start-start0)/FRAME_S)
        if skip < 0 or skip >= len(plan):
            return None
        rest = plan[skip:]
        return rest, torch.exp(-torch.arange(len(rest), dtype=torch.float32)/self.keep_tau)

    def shifted_noise(self, start):
        """The previous flow plan's starting noise from `start` on (the same draw continues the same gesture)."""
        if self.keep_tau is None or self.previous is None:
            return None
        start0, _, noise = self.previous
        skip = round((start-start0)/FRAME_S)
        return noise[skip:] if 0 <= skip < len(noise) else None

    def hold(self, planned, before):
        """Down columns -> 0/1: press above threshold, stay down while above release."""
        planned = planned.copy()
        for d in DOWN:
            down = before[d] > .5
            for j in range(len(planned)):
                down = planned[j, d] > self.threshold or (down and planned[j, d] > self.release)
                planned[j, d] = float(down)
        return planned


class Sender(threading.Thread):
    """Sends the timeline state due `delay` ahead, every ~frame, until stopped."""

    def __init__(self, touch, timeline_ref, delay_s, *, threshold=.5, period_s=FRAME_S, on_touch=None):
        super().__init__(daemon=True)
        self.touch, self.timeline_ref, self.delay = touch, timeline_ref, delay_s
        self.threshold, self.period, self.on_touch = threshold, period_s, on_touch
        self.stop_event, self.error, self.refusals, self.sent = threading.Event(), None, [], 0

    def run(self):
        was_down = False
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                fingers, spin = to_fingers(self.timeline_ref().at(now+self.delay), self.threshold)
                try:
                    self.touch.frame(fingers, spin)
                except ValueError as exc:             # would leave the usable region: lift that frame
                    self.refusals.append((now, str(exc), fingers))
                    self.touch.frame([(0, 0, 0), (0, 0, 0)], spin)
                    self.timeline_ref().lift_fingers(now+self.delay)   # feed back what really happened
                    fingers = [(0, 0, 0), (0, 0, 0)]
                down = any(f[0] for f in fingers) or spin
                if down and not was_down and self.on_touch:
                    self.on_touch(now)
                was_down = down; self.sent += 1
                time.sleep(max(0., self.period-(time.monotonic()-now)))
        except Exception as exc:
            self.error = exc
