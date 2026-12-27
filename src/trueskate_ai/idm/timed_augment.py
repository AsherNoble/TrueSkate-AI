"""Vary one training window's picture so the teacher cannot memorise recordings.

One look and one shift apply to the whole window: changes between frames are the
evidence of a touch, so they must come only from the game. Never mirror a window;
that would move the spin button and exchange the fingers' usual sides.
"""
from __future__ import annotations

import random

import torch

SETTINGS = dict(version="look-and-shift-v1", gain=.25, channel_gain=.08, contrast=.2, saturation=.4,
                gamma=.2, shift_x=.06, shift_y=.05)


def _active_points(item):
    """Every taught board position, so a shift can keep them all on the screen."""
    held = item["level"][..., :2].bool()
    edges = item["edges"][..., :2, :].bool()
    moves = item["moves"].bool()
    return torch.cat([item["xy_lower"][held], item["xy_upper"][held],
                      item["edge_xy"][edges], item["move_xy"][moves]])


def _look(video, rng):
    x = video.float()/255
    def around_one(spread):
        return 1+rng.uniform(-spread, spread)
    grey = x.mean(2, keepdim=True)
    x = grey+(x-grey)*around_one(SETTINGS["saturation"])
    channels = [around_one(SETTINGS["channel_gain"]) for _ in range(3)]
    x = x*x.new_tensor(channels)[:, None, None]*around_one(SETTINGS["gain"])
    x = ((x-.5)*around_one(SETTINGS["contrast"])+.5).clamp(0, 1)
    return (x**around_one(SETTINGS["gamma"])*255).round().to(torch.uint8)


def _shift(item, rng):
    """Move the picture by whole pixels, and every taught position with it."""
    video = item["video"]
    points = _active_points(item)
    moved, offset = video, []
    for axis, (dim, limit) in enumerate(((-1, SETTINGS["shift_x"]), (-2, SETTINGS["shift_y"]))):
        size = video.shape[dim]
        low, high = -int(limit*size), int(limit*size)
        if len(points):
            low = min(0, max(low, -int(float(points[:, axis].min())*size)))
            high = max(0, min(high, int((1-float(points[:, axis].max()))*size)))
        pixels = rng.randint(low, high)
        source = (torch.arange(size, device=video.device)-pixels).clamp(0, size-1)
        moved = moved.index_select(dim, source)
        offset.append(pixels/size)
    item["video"] = moved
    for key in ("xy", "xy_lower", "xy_upper", "edge_xy", "move_xy"):
        item[key] = item[key]+item[key].new_tensor(offset)


def augment_window(item, seed):
    """Return a varied copy of one batched window; the same seed gives the same copy."""
    rng = random.Random(seed)
    item = dict(item)
    item["video"] = _look(item["video"], rng)
    _shift(item, rng)
    return item
