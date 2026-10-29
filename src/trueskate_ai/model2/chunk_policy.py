"""Chunked touch-state Model 2: frames plus own touches in, the next frames' touches out.

The operator's Feb-2026 design with a causal transformer over chunks. Token k encodes
CHUNK frames and the touch states during them; its output is the touch states of the
CHUNK frames starting `lag` frames after the chunk (see touch_dataset). One decision per
chunk (100 ms at 60 fps); up to MAX_CHUNKS of context (~30 s).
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


@dataclass
class Config:
    width: int = 128
    layers: int = 4
    heads: int = 4
    dropout: float = .1
    image_hw: tuple = (224, 104)


class ChunkEncoder(nn.Module):
    """CHUNK RGB frames stacked as channels -> one vector, keeping coarse layout."""
    def __init__(self, width, image_hw):
        super().__init__()
        c = 3*CHUNK
        conv = nn.Sequential(
            nn.Conv2d(c, 32, 5, 2, 2), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.GELU(),
            nn.Conv2d(96, 128, 3, 2, 1), nn.GELU(),
            nn.AvgPool2d(2), nn.Flatten())   # fixed pool: Apple's MPS lacks non-divisible adaptive pooling
        with torch.no_grad():
            flat = conv(torch.zeros(1, c, *image_hw)).shape[1]
        self.net = nn.Sequential(conv, nn.Linear(flat, width))

    def forward(self, frames):                    # (N, CHUNK, 3, H, W) float 0..1
        return self.net(frames.flatten(1, 2))


class ChunkPolicy(nn.Module):
    def __init__(self, cfg: Config = Config()):
        super().__init__()
        self.cfg = cfg
        self.frames = ChunkEncoder(cfg.width, cfg.image_hw)
        self.touches = nn.Linear(CHUNK*STATE_DIM, cfg.width)
        self.position = nn.Embedding(MAX_CHUNKS, cfg.width)
        layer = nn.TransformerEncoderLayer(cfg.width, cfg.heads, 4*cfg.width, cfg.dropout, batch_first=True,
                                           norm_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(layer, cfg.layers)
        self.head = nn.Linear(cfg.width, CHUNK*STATE_DIM)

    def forward(self, frames, states, padding=None):
        """frames (B, K, CHUNK, 3, H, W) float 0..1; states (B, K, CHUNK, 7); padding (B, K) True = pad.
        Returns raw (B, K, CHUNK, 7): logits in DOWN columns, positions (pre-sigmoid) elsewhere."""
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
        return self.head(x).view(b, k, CHUNK, STATE_DIM)


def decode(raw):
    """Raw outputs -> touch states: down as probability, positions in 0..1."""
    return torch.sigmoid(raw)


def loss(raw, target, valid, xy_weight=10.):
    """BCE on down columns; L1 on each finger's position only where that finger is down.
    valid (B, K) marks chunks with a full target window."""
    v = valid[..., None, None].float()
    down = list(DOWN)
    bce = F.binary_cross_entropy_with_logits(raw[..., down], target[..., down], reduction='none')
    bce = (bce*v).sum()/(v.sum()*CHUNK*len(down)).clamp(min=1)
    xy_terms, weight = 0., 0.
    for d, (cx, cy) in zip(DOWN[:2], XY):
        m = target[..., d:d+1]*v
        err = (torch.sigmoid(raw[..., [cx, cy]])-target[..., [cx, cy]]).abs()
        xy_terms = xy_terms+(err*m).sum()
        weight = weight+m.sum()*2
    xy = xy_terms/weight.clamp(min=1) if torch.is_tensor(weight) else torch.zeros((), device=raw.device)
    return bce+xy_weight*xy, dict(down_bce=float(bce), xy_l1=float(xy))


def save(model, path, **meta):
    torch.save(dict(config=asdict(model.cfg), state=model.state_dict(), meta=meta), path)


def load(path, map_location='cpu'):
    blob = torch.load(path, map_location=map_location)
    model = ChunkPolicy(Config(**blob['config']))
    model.load_state_dict(blob['state'])
    return model, blob['meta']
