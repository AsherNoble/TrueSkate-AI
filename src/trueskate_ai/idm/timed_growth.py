"""Grow a timed teacher checkpoint into a bigger one that computes the same function (Net2Net).

Widening duplicates units through a random mapping: a copy takes its original's
incoming weights, and every layer reading the copies divides the original's
outgoing weight among them, so the sum is unchanged. Group norms weight each
copy's statistics by 1/copies (``WeightedGroupNorm``), so group means and
variances are unchanged too. Deepening appends residual temporal blocks whose
last convolution is zero, so each starts as the identity.

Copies with identical weights would stay identical under training, so
``noise`` adds a small perturbation to the copies' incoming weights. It is zero
mean across each set of copies, which cancels its first-order effect on the
outputs.
"""
from __future__ import annotations

import copy

import torch

from .timed_teacher import TimedTeacher, architecture

HEADS = ("occupancy", "edges", "offset", "board_xy", "board_edge_xy", "moves", "move_offset", "move_xy")


def parameter_count(arch):
    return sum(p.numel() for p in TimedTeacher(**arch).parameters())


def target_width(arch, params_factor, extra_depth):
    """Width whose grown model (with ``extra_depth`` more blocks) is closest to ``params_factor`` × parameters."""
    base = parameter_count(arch)
    def ratio(w):
        return parameter_count(dict(arch, width=w, extra_temporal=arch["extra_temporal"]+extra_depth,
                                    weighted_norm=True))/base
    return min(range(arch["width"], 4*arch["width"]+1), key=lambda w: abs(ratio(w)-params_factor))


def _mapping(old, new, gen):
    """New unit -> original unit (originals first), and each new unit's copy count."""
    if new < old:
        raise ValueError("growth cannot narrow a layer")
    extra = new-old
    picks = (torch.randperm(old, generator=gen)[:extra] if extra <= old
             else torch.randint(old, (extra,), generator=gen))
    index = torch.cat([torch.arange(old), picks])
    return index, torch.bincount(index, minlength=old)[index].float()


def _noisy_rows(weight, index, scale, gen):
    """Zero-mean (within each set of copies) noise on the rows of duplicated units."""
    if scale <= 0:
        return weight
    eps = torch.randn(weight.shape, generator=gen, dtype=weight.dtype)*scale*weight.std()
    flat = eps.reshape(len(index), -1)
    sums = torch.zeros(int(index.max())+1, flat.shape[1], dtype=flat.dtype).index_add_(0, index, flat)
    counts = torch.bincount(index).to(flat.dtype)
    flat = flat-(sums/counts[:, None])[index]
    flat[(counts[index] == 1)] = 0  # an unduplicated unit keeps its exact weights
    return weight+flat.reshape(weight.shape)


def _layer(old, new, key, out_map, in_map, noise, gen):
    """Copy a conv/linear: duplicate output rows, divide input columns among copies."""
    weight, bias = old[f"{key}.weight"], old[f"{key}.bias"]
    if in_map is not None:
        index, divide = in_map
        weight = weight[:, index]/divide.view(1, -1, *([1]*(weight.dim()-2)))
    if out_map is not None:
        index, _ = out_map
        weight, bias = _noisy_rows(weight[index], index, noise, gen), bias[index]
    new[f"{key}.weight"], new[f"{key}.bias"] = weight.clone(), bias.clone()


def _norm(old, new, key, out_map, groups):
    index, copies = out_map
    channels = old[f"{key}.weight"].numel()
    size = channels//groups
    group = old.get(f"{key}.group", torch.arange(channels)//size)
    stat = old.get(f"{key}.stat_weight", torch.full((channels,), 1/size))
    new[f"{key}.weight"] = old[f"{key}.weight"][index].clone()
    new[f"{key}.bias"] = old[f"{key}.bias"][index].clone()
    new[f"{key}.group"] = group[index].clone()
    new[f"{key}.stat_weight"] = stat[index]/copies


def grow_state(state, arch, width, extra_depth, *, noise=.01, seed=0):
    """Return (state_dict, arch) of the grown model."""
    w, big = arch["width"], dict(width=width, extra_temporal=arch["extra_temporal"]+extra_depth, weighted_norm=True)
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    fresh = TimedTeacher(**big).state_dict()  # initial weights of the new blocks
    old = {k: v.detach().float().cpu() for k, v in state.items()}
    new = {}
    enc = [_mapping(k*w, k*width, gen) for k in (1, 2, 3)]
    feat, query = _mapping(4*w, 4*width, gen), _mapping(4*w, 4*width, gen)
    inputs = None
    for (conv, norm), out_map, groups in zip(((0, 1), (3, 4), (6, 7)), enc, (1, 2, 3)):
        _layer(old, new, f"encoder.{conv}", out_map, inputs, noise, gen)
        _norm(old, new, f"encoder.{norm}", out_map, groups)
        inputs = out_map
    # Flatten of the (8,4) pool: column = channel*32 + cell.
    index, divide = enc[2]
    cells = torch.arange(32)
    flat = ((index[:, None]*32+cells).reshape(-1), divide[:, None].expand(-1, 32).reshape(-1))
    _layer(old, new, "encoder.11", feat, flat, noise, gen)
    blocks = ["temporal"]+[f"temporal_extra.{i}" for i in range(arch["extra_temporal"])]
    for block in blocks:
        hidden = _mapping(4*w, 4*width, gen)
        _layer(old, new, f"{block}.0", hidden, feat, noise, gen)
        _layer(old, new, f"{block}.2", feat, hidden, noise, gen)
    for i in range(arch["extra_temporal"], big["extra_temporal"]):
        new[f"temporal_extra.{i}.0.weight"] = fresh[f"temporal_extra.{i}.0.weight"]
        new[f"temporal_extra.{i}.0.bias"] = fresh[f"temporal_extra.{i}.0.bias"]
        new[f"temporal_extra.{i}.2.weight"] = torch.zeros_like(fresh[f"temporal_extra.{i}.2.weight"])
        new[f"temporal_extra.{i}.2.bias"] = torch.zeros_like(fresh[f"temporal_extra.{i}.2.bias"])
    ends = torch.tensor([8*w, 8*w+1])
    pair = (torch.cat([feat[0], feat[0]+4*w, ends]), torch.cat([feat[1], feat[1], torch.ones(2)]))
    _layer(old, new, "query.0", query, pair, noise, gen)
    for head in HEADS:
        _layer(old, new, head, None, query, noise, gen)
    if new.keys() != fresh.keys() or any(new[k].shape != fresh[k].shape for k in new):
        raise ValueError("grown state does not match the grown architecture")
    return new, big


def grow_checkpoint(ckpt, *, params_factor=2., width=None, extra_depth=1, noise=.01, seed=0, source_sha256=None):
    """A timed checkpoint grown by Net2Net; its config rebuilds the bigger model and records the recipe."""
    arch = architecture(ckpt["config"])
    width = target_width(arch, params_factor, extra_depth) if width is None else int(width)
    state, big = grow_state(ckpt["model"], arch, width, extra_depth, noise=noise, seed=seed)
    config = copy.deepcopy(ckpt["config"])
    config.update(big)
    recipe = dict(method="net2net-v1", from_width=arch["width"], from_extra_temporal=arch["extra_temporal"],
                  width=width, extra_depth=extra_depth, noise=noise, seed=seed,
                  params_from=parameter_count(arch), params_to=parameter_count(big),
                  from_epoch=ckpt.get("epoch"), **({"from_sha256": source_sha256} if source_sha256 else {}))
    config["growth"] = list(config.get("growth", []))+[recipe]
    return dict(schema=ckpt["schema"], config=config, model=state, epoch=ckpt.get("epoch", 0))
