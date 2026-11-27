"""Chunked touch-state Model 2: frames plus own touches in, the next frames' touches out.

The operator's Feb-2026 design with a causal transformer over chunks. Token k encodes
`chunk` frames and the touch states during them; its output is the touch states of the
`chunk` frames starting `lag` frames after the chunk (see touch_dataset). One decision per
chunk (`chunk` 6 = 100 ms, 3 = 50 ms at 60 fps); up to MAX_CHUNKS of context.

Positions are either regressed (bins=0: one value per axis, L1 loss, which settles between
the operator's alternatives) or classified (bins>0: each finger's x and y picked from
`bins` cells with soft neighbouring targets, so the model commits to one place).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .touch_dataset import CHUNK, STATE_DIM

MAX_CHUNKS = 300
DOWN = (0, 3, 6)      # state columns that say whether finger 0, finger 1, spin are down
XY = ((1, 2), (4, 5)) # position columns per finger


SIGMA_BINS = 1.        # soft-target width for position classification, in cells


@dataclass
class Config:
    width: int = 128
    layers: int = 4
    heads: int = 4
    dropout: float = .1
    image_hw: tuple = (224, 104)
    chunk: int = CHUNK     # frames per decision (checkpoints before 2026-11-02: 6)
    bins: int = 0          # 0: regressed positions (checkpoints before 2026-11-02); >0: cells per axis

    def outputs(self):
        """Raw outputs per frame: 7 state values, or 3 down logits plus x, y logits per finger."""
        return STATE_DIM if not self.bins else len(DOWN)+4*self.bins


class ChunkEncoder(nn.Module):
    """`chunk` RGB frames stacked as channels -> one vector, keeping coarse layout."""
    def __init__(self, width, image_hw, chunk=CHUNK):
        super().__init__()
        c = 3*chunk
        conv = nn.Sequential(
            nn.Conv2d(c, 32, 5, 2, 2), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.GELU(),
            nn.Conv2d(96, 128, 3, 2, 1), nn.GELU(),
            nn.AvgPool2d(2), nn.Flatten())   # fixed pool: Apple's MPS lacks non-divisible adaptive pooling
        with torch.no_grad():
            flat = conv(torch.zeros(1, c, *image_hw)).shape[1]
        self.net = nn.Sequential(conv, nn.Linear(flat, width))

    def forward(self, frames):                    # (N, chunk, 3, H, W) float 0..1
        return self.net(frames.flatten(1, 2))


class ChunkPolicy(nn.Module):
    def __init__(self, cfg: Config = Config()):
        super().__init__()
        self.cfg = cfg
        self.frames = ChunkEncoder(cfg.width, cfg.image_hw, cfg.chunk)
        self.touches = nn.Linear(cfg.chunk*STATE_DIM, cfg.width)
        self.position = nn.Embedding(MAX_CHUNKS, cfg.width)
        layer = nn.TransformerEncoderLayer(cfg.width, cfg.heads, 4*cfg.width, cfg.dropout, batch_first=True,
                                           norm_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(layer, cfg.layers)
        self.head = nn.Linear(cfg.width, cfg.chunk*cfg.outputs())

    def forward(self, frames, states, padding=None):
        """frames (B, K, chunk, 3, H, W) float 0..1; states (B, K, chunk, 7); padding (B, K) True = pad.
        Returns raw (B, K, chunk, cfg.outputs()); decode() turns it into touch states."""
        return self.readout(self.tokens(frames, states), padding)

    def tokens(self, frames, states):
        """Per-chunk input tokens (B, K, width); live play caches these so each decision encodes one chunk."""
        b, k = states.shape[:2]
        return self.frames(frames.flatten(0, 1)).view(b, k, -1)+self.touches(states.flatten(2))

    def readout(self, tokens, padding=None):
        b, k = tokens.shape[:2]
        if k > MAX_CHUNKS:
            raise ValueError(f'at most {MAX_CHUNKS} chunks of context')
        x = tokens+self.position(torch.arange(k, device=tokens.device))
        causal = torch.triu(torch.ones(k, k, dtype=torch.bool, device=x.device), 1)
        x = self.transformer(x, mask=causal, src_key_padding_mask=padding)
        return self.head(x).view(b, k, self.cfg.chunk, self.cfg.outputs())


def _axis_logits(raw, bins):
    """(…, 4, bins) logits for finger 0 x, y and finger 1 x, y."""
    return raw[..., len(DOWN):].unflatten(-1, (4, bins))


def decode(raw, bins=0, window=2):
    """Raw outputs -> touch states (…, 7): down as probability, positions in 0..1. With bins,
    each axis takes its most likely cell, refined by the probability-weighted mean of the
    cells within `window` of it (never an average across separate alternatives)."""
    if not bins:
        return torch.sigmoid(raw)
    logits = _axis_logits(raw, bins)
    best = logits.argmax(-1, keepdim=True)
    idx = torch.arange(bins, device=raw.device)
    near = (idx-best).abs() <= window
    p = torch.softmax(logits.masked_fill(~near, float('-inf')), -1)
    pos = (p*(idx+.5)/bins).sum(-1)                           # (…, 4)
    down = torch.sigmoid(raw[..., :len(DOWN)])
    return torch.stack([down[..., 0], pos[..., 0], pos[..., 1], down[..., 1], pos[..., 2], pos[..., 3], down[..., 2]], -1)


def soft_targets(values, bins, sigma=SIGMA_BINS):
    """Positions in 0..1 -> (…, bins) Gaussian targets centred on their cell."""
    centre = (values.clamp(0, 1-1e-6)*bins)[..., None]
    d = torch.arange(bins, device=values.device)+.5-centre
    w = torch.exp(-.5*(d/sigma)**2)
    return w/w.sum(-1, keepdim=True)


def loss(raw, target, valid, xy_weight=10., bins=0):
    """BCE on down columns; positions only where that finger is down: L1 (bins=0) or
    cross-entropy against soft cell targets (bins>0). valid (B, K) marks chunks with a full
    target window. Also reports xy_l1, the decoded position error, for comparison."""
    v = valid[..., None, None].float()
    down = list(DOWN)
    down_logits = raw[..., down] if not bins else raw[..., :len(DOWN)]
    bce = F.binary_cross_entropy_with_logits(down_logits, target[..., down], reduction='none')
    bce = (bce*v).sum()/(v.sum()*raw.shape[-2]*len(down)).clamp(min=1)
    decoded = decode(raw.detach(), bins) if bins else torch.sigmoid(raw)
    xy_terms, ce_terms, weight = 0., 0., 0.
    for f, (d, (cx, cy)) in enumerate(zip(DOWN[:2], XY)):
        m = target[..., d:d+1]*v
        if bins:
            logits = _axis_logits(raw, bins)[..., 2*f:2*f+2, :]
            ce = -(soft_targets(target[..., [cx, cy]], bins)*F.log_softmax(logits, -1)).sum(-1)
            ce_terms = ce_terms+(ce*m).sum()
        err = (decoded[..., [cx, cy]]-target[..., [cx, cy]]).abs()
        xy_terms = xy_terms+(err*m).sum()
        weight = weight+m.sum()*2
    xy = xy_terms/weight.clamp(min=1) if torch.is_tensor(weight) else torch.zeros((), device=raw.device)
    if bins:
        ce = ce_terms/weight.clamp(min=1) if torch.is_tensor(weight) else torch.zeros((), device=raw.device)
        return bce+ce, dict(down_bce=float(bce), xy_ce=float(ce), xy_l1=float(xy))
    return bce+xy_weight*xy, dict(down_bce=float(bce), xy_l1=float(xy))


def save(model, path, **meta):
    torch.save(dict(config=asdict(model.cfg), state=model.state_dict(), meta=meta), path)


def load(path, map_location='cpu'):
    blob = torch.load(path, map_location=map_location)
    model = ChunkPolicy(Config(**blob['config']))
    model.load_state_dict(blob['state'])
    return model, blob['meta']
