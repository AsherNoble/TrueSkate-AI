"""Video network that recovers every finger's path from a long clip.

Frames keep their layout (a 36 by 16 map) instead of being squeezed into one
vector. The same filters read every part of the screen, so a touch learned in
one place is recognised in another. Attention then runs across the whole clip:
first through time at each place on the map, then between the finger outputs.
Nothing about the game's touch trail is written in; the labels teach it.

Outputs are two unnamed board fingers and spin, each independently down or up.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

STRIDE = 8


def rotate(x, frame_s):
    """Rotary time encoding: attention sees how far apart two moments are, never the clip position."""
    half = x.shape[-1]//2
    rate = 60*torch.exp(-torch.arange(half, device=x.device)*(6.9/max(1, half-1)))  # one frame up to about 1000
    angle = frame_s[..., None].float()*rate
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a*cos-b*sin, a*sin+b*cos], -1)


class TimeAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3*dim, bias=False)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, times):
        """``x`` is (sequences, tokens, dim); ``times`` holds each token's seconds."""
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q, times), rotate(k, times), v)
        return x+self.out(y.transpose(1, 2).reshape(b, n, d))


def mlp(dim):
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 3*dim), nn.GELU(), nn.Linear(3*dim, dim))


class MapBlock(nn.Module):
    """Look around each place, then along time at that place."""
    def __init__(self, dim, heads):
        super().__init__()
        self.near = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.time = TimeAttention(dim, heads)
        self.mix = mlp(dim)

    def forward(self, x, times):
        t, h, w, d = x.shape
        x = x+self.near(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        y = self.time(x.reshape(t, h*w, d).transpose(0, 1), times).transpose(0, 1)
        return (y+self.mix(y)).reshape(t, h, w, d)


class FingerBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.time = TimeAttention(dim, heads)
        self.mix = mlp(dim)

    def forward(self, x, times):
        x = self.time(x, times)
        return x+self.mix(x)


class Follow(nn.Module):
    """Each finger finds its own place in every frame and remembers where it was.

    Without this a finger's memory holds what it saw but not where, so two
    moving fingers can trade paths half way. It starts by changing nothing.
    """
    waves = 6

    def __init__(self, dim, finger_dim):
        super().__init__()
        self.ask = nn.Sequential(nn.LayerNorm(finger_dim), nn.Linear(finger_dim, dim))
        self.tell = nn.Linear(dim+2+4*self.waves, finger_dim)
        nn.init.zeros_(self.tell.weight)
        nn.init.zeros_(self.tell.bias)

    def forward(self, fingers, places, size):
        """``fingers`` is (frames, 3, finger_dim) and ``places`` (frames, cells, dim)."""
        share = (self.ask(fingers)@places.transpose(1, 2)/places.shape[-1]**.5).float().softmax(-1).to(places.dtype)
        xy = share@centres(*size, places)
        angle = xy[..., None]*torch.pi*2**torch.arange(self.waves, device=xy.device)
        return fingers+self.tell(torch.cat([share@places, xy, angle.sin().flatten(-2), angle.cos().flatten(-2)], -1))


def centres(h, w, like):
    """The middle of every map place as (x, y), in the order places are flattened."""
    y, x = torch.meshgrid((torch.arange(h, device=like.device)+.5)/h,
                          (torch.arange(w, device=like.device)+.5)/w, indexing="ij")
    return torch.stack([x, y], -1).reshape(-1, 2).to(like.dtype)


class VideoIDM(nn.Module):
    unnamed_fingers = True
    commit = 0.                  # inference: only average places this close to the favourite (0: all)
    window, context = 360, 120   # inference: 6 s answered at a time, 2 s seen either side

    def __init__(self, dim=64, map_blocks=4, finger_dim=128, finger_blocks=3, follow=False):
        super().__init__()
        self.shape = dict(dim=dim, map_blocks=map_blocks, finger_dim=finger_dim, finger_blocks=finger_blocks,
                          **({"follow": True} if follow else {}))
        self.stem = nn.Sequential(
            nn.Conv2d(6, dim//2, 5, stride=2, padding=2), nn.GroupNorm(4, dim//2), nn.GELU(),
            nn.Conv2d(dim//2, dim, 3, stride=2, padding=1), nn.GroupNorm(8, dim), nn.GELU(),
            nn.Conv2d(dim, dim, 3, stride=2, padding=1))
        self.map_blocks = nn.ModuleList(MapBlock(dim, 4) for _ in range(map_blocks))
        self.map_norm = nn.LayerNorm(dim)
        self.look = nn.Linear(dim, 3)
        self.spin_place = nn.Parameter(torch.zeros(36, 16))  # the spin button never moves
        self.gather = nn.Linear(dim, finger_dim)
        # Where any finger is in each frame. A touch covers a few places in 576, so
        # without being taught this directly the network learns to ignore the video.
        self.where = nn.Linear(dim, 1)
        nn.init.constant_(self.where.bias, -6.)
        self.found = nn.Linear(dim+3, 3*finger_dim)
        self.finger = nn.Parameter(torch.randn(3, finger_dim)*.02)
        self.finger_blocks = nn.ModuleList(FingerBlock(finger_dim, 4) for _ in range(finger_blocks))
        self.follow = nn.ModuleList(Follow(dim, finger_dim) for _ in range(finger_blocks if follow else 0))
        self.query = nn.Sequential(nn.Linear(2*finger_dim+2, finger_dim), nn.GELU(), nn.LayerNorm(finger_dim))
        self.touch = nn.Linear(finger_dim, 5)       # down now, touch-down, lift and the two edge times
        self.spin_touch = nn.Linear(finger_dim, 5)
        self.point = nn.Linear(finger_dim, dim)     # which place on the map the finger is at
        self.nudge = nn.Linear(dim, 2)              # where inside that place

    def forward(self, video, frame_s, query_s):
        if len(video) != 1:
            raise ValueError("one clip at a time")
        x = video[0].float()/255
        times = frame_s[0]
        change = torch.cat([torch.zeros_like(x[:1]), x[1:]-x[:-1]])
        grid = self.stem(torch.cat([x-.5, change], 1)).permute(0, 2, 3, 1)
        for block in self.map_blocks:
            grid = block(grid, times)
        t, h, w, d = grid.shape
        places = self.map_norm(grid).reshape(t, h*w, d)
        look = self.look(places)
        spin = F.interpolate(self.spin_place[None, None], (h, w), mode="bilinear", align_corners=False).reshape(-1)
        look = torch.cat([look[..., :2], look[..., 2:]+spin[:, None]], -1)
        fingers = self.gather(look.softmax(1).transpose(1, 2)@places)+self.finger  # (frames, 3, finger_dim)
        where = self.where(places)[..., 0]
        where = torch.cat([where, where.new_zeros(t, 1)], 1)  # the last entry means "no finger"
        near = where.softmax(1)[:, :-1]
        found = torch.cat([(near[:, None]@places)[:, 0], near.sum(1, keepdim=True), near@centres(h, w, near)], 1)
        fingers = fingers+self.found(found).reshape(t, 3, -1)
        flat, flat_times = fingers.reshape(1, 3*t, -1), times.repeat_interleave(3)
        for i, block in enumerate(self.finger_blocks):
            if self.follow:
                flat = self.follow[i](flat.reshape(t, 3, -1), places, (h, w)).reshape(1, 3*t, -1)
            flat = block(flat, flat_times)
        fingers = flat.reshape(t, 3, -1)
        q = query_s[0]
        right = torch.searchsorted(times.contiguous(), q.contiguous()).clamp(1, t-1)
        left = right-1
        gap = times[right]-times[left]
        frac = ((q-times[left])/gap).clamp(0, 1)
        timing = torch.stack([frac, gap*60], -1)[:, None].expand(-1, 3, -1)
        ctx = self.query(torch.cat([fingers[left], fingers[right], timing], -1))
        touch = torch.cat([self.touch(ctx[:, :2]), self.spin_touch(ctx[:, 2:])], 1).float()
        xy, choice = self._positions(places, self.point(ctx[:, :2]), left, right, frac, (h, w))
        return dict(**({"where": where, "choice": choice} if self.training else {}), level=touch[None, ..., 0], edges=touch[None, ..., 1:3], offsets=touch[None, ..., 3:].sigmoid(),
                    xy=xy[None], edge_xy=xy[None, :, :, None].expand(-1, -1, -1, 2, -1))

    def _positions(self, places, point, left, right, frac, size):
        """Each finger's place: attention over the map in the frames either side of the moment."""
        t, cells, d = places.shape
        # Queries of one frame interval share a map, so score them together.
        first = torch.searchsorted(left.contiguous(), left.contiguous())
        order = torch.arange(len(left), device=left.device)-first
        slots = int(order.max())+1
        packed = point.new_zeros(t, slots, 2, d)
        packed[left, order] = point
        packed = packed.reshape(t, 2*slots, d)
        here = torch.einsum("tqd,tcd->tqc", packed, places)
        after = torch.einsum("tqd,tcd->tqc", packed[:-1], places[1:])
        after = torch.cat([after, here[-1:]])
        def take(score):
            return score.reshape(t, slots, 2, cells)[left, order].float()/d**.5
        score = take(here)*(1-frac)[:, None, None]+take(after)*frac[:, None, None]
        h, w = size
        middle = centres(h, w, places).float()
        choice = score.log_softmax(-1) if self.training else None
        if self.commit and not self.training:
            # Averaging two fingers' places would point at the empty space between them.
            far = torch.cdist(middle, middle)[score.argmax(-1)] > self.commit
            score = score.masked_fill(far, -torch.inf)
        share = score.softmax(-1)
        # Half a place at most, so an answer can never leave the screen.
        inside = torch.tanh(self.nudge(places).float())*middle.new_tensor([.5/w, .5/h])
        near = inside[left]*(1-frac)[:, None, None]+inside[right]*frac[:, None, None]
        with torch.autocast(places.device.type, enabled=False):  # half precision would round positions by up to 0.4%
            return (share@middle+torch.einsum("nkc,ncd->nkd", share, near)).clamp(0, 1), choice
