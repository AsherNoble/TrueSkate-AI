import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from trueskate_ai.idm.timed_growth import grow_checkpoint, parameter_count
from trueskate_ai.idm.timed_teacher import TimedTeacher, WeightedGroupNorm, architecture
from trueskate_ai.idm.timed_training import CHECKPOINT, load_model


def random_teacher(width, seed=0):
    torch.manual_seed(seed)
    model = TimedTeacher(width)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "encoder.1" in name or "encoder.4" in name or "encoder.7" in name:
                p.normal_(1. if name.endswith("weight") else 0., .3)  # non-trivial norm affine
            elif name.endswith("bias"):
                p.normal_(0., .1)
    return model.eval()


def checkpoint(model):
    return dict(schema=CHECKPOINT, config=dict(width=model.width, step_us=2000, bundle="b"*64),
                model=model.state_dict(), epoch=7)


def inputs(seed=1, b=2, t=10, n=30):
    torch.manual_seed(seed)
    video = torch.randint(0, 256, (b, t, 3, 48, 24), dtype=torch.uint8)
    frame_s = (torch.arange(t)/60.)[None].repeat(b, 1)
    return video, frame_s, torch.sort(torch.rand(b, n)*(t-1)/60, dim=1).values


def max_diff(a, b, x):
    with torch.no_grad():
        ya, yb = a(*x), b(*x)
    return max((ya[k]-yb[k]).abs().max().item() for k in ya), max(ya[k].abs().max().item() for k in ya)


def rebuild(ckpt):
    model = TimedTeacher.from_config(ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.eval()


@pytest.mark.parametrize("groups,channels", [(1, 6), (2, 10), (3, 12)])
def test_weighted_group_norm_equals_group_norm_by_default(groups, channels):
    plain, weighted = nn.GroupNorm(groups, channels), WeightedGroupNorm(groups, channels)
    with torch.no_grad():
        plain.weight.normal_(); plain.bias.normal_()
    weighted.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randn(3, channels, 5, 4)*2+1
    assert torch.allclose(plain(x), weighted(x), atol=1e-5)


@pytest.mark.parametrize("extra_depth", [0, 1, 2])
def test_grown_teacher_computes_the_same_function_without_noise(extra_depth):
    small = random_teacher(8)
    grown = grow_checkpoint(checkpoint(small), extra_depth=extra_depth, noise=0.)
    big = rebuild(grown)
    assert big.width > small.width and len(big.temporal_extra) == extra_depth
    diff, scale = max_diff(small, big, inputs())
    assert diff <= 1e-5*max(1., scale)
    # The grown config rebuilds the bigger model and records the recipe.
    assert architecture(grown["config"])["weighted_norm"] and grown["config"]["growth"][-1]["from_width"] == 8
    assert grown["epoch"] == 7


def test_parameters_roughly_double_and_noise_stays_small():
    small = random_teacher(24)
    grown = grow_checkpoint(checkpoint(small))  # defaults: ×2 parameters, one extra block, noise 0.01
    recipe = grown["config"]["growth"][-1]
    ratio = recipe["params_to"]/recipe["params_from"]
    assert 1.85 < ratio < 2.15 and recipe["params_to"] == parameter_count(architecture(grown["config"]))
    big = rebuild(grown)
    diff, scale = max_diff(small, big, inputs())
    assert 0 < diff <= 1e-2*max(1., scale)
    # Noise is what separates duplicated units; an exact copy would never diverge.
    w = big.encoder[0].weight
    assert not any(torch.equal(w[i], w[j]) for i in range(len(w)) for j in range(i))


def test_regrowing_a_grown_teacher_still_matches():
    once = grow_checkpoint(checkpoint(random_teacher(6)), extra_depth=1, noise=0.)
    # As if trained: the added block is no longer the identity.
    torch.manual_seed(2)
    for key in ("temporal_extra.0.2.weight", "temporal_extra.0.2.bias"):
        once["model"][key] = torch.randn_like(once["model"][key])*.05
    twice = grow_checkpoint(once, extra_depth=1, noise=0., seed=3)
    big = rebuild(twice)
    assert len(big.temporal_extra) == 2 and len(twice["config"]["growth"]) == 2
    diff, scale = max_diff(rebuild(once), big, inputs())
    assert diff <= 1e-5*max(1., scale)


def test_grow_cli_writes_a_loadable_checkpoint(tmp_path, capsys):
    small = random_teacher(8)
    source = tmp_path/"v2.pt"
    torch.save(checkpoint(small), source)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"/"idm"))
    try:
        from grow_checkpoint import main
        main(["--in", str(source), "--out", str(tmp_path/"v3-init.pt"), "--noise", "0"])
    finally:
        sys.path.pop(0)
    model, data = load_model(tmp_path/"v3-init.pt", "cpu")
    assert data["config"]["growth"][-1]["from_sha256"] and "random_input_max_abs_diff" in capsys.readouterr().out
    diff, scale = max_diff(small, model, inputs())
    assert diff <= 1e-5*max(1., scale)
