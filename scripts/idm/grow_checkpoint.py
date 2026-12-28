"""Grow a timed IDM checkpoint (Net2Net) so the next version starts from the last one.

  grow_checkpoint.py --in v2.pt --out v3-init.pt [--params-factor 2] [--extra-depth 1] [--noise 0.01]

The output loads with ``timed_training.load_model`` and warm-starts training:
upload it to the models volume (e.g. ``pico-timed-model1/v3-init/best.pt``) and pass
``train_trick_modal.py train --timed --init v3-init/best.pt``; the architecture comes
from the checkpoint. Prints the recipe and the output difference on random inputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))


def main(argv=None):
    import torch
    from trueskate_ai.idm.timed_dataset import file_hash
    from trueskate_ai.idm.timed_growth import grow_checkpoint
    from trueskate_ai.idm.timed_training import atomic_save, load_model

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--params-factor", type=float, default=2.)
    p.add_argument("--width", type=int, help="explicit grown width (overrides --params-factor)")
    p.add_argument("--extra-depth", type=int, default=1, help="identity-initialised temporal blocks to add")
    p.add_argument("--noise", type=float, default=.01, help="symmetry-breaking noise, relative to each weight's std")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    old_model, ckpt = load_model(args.source, "cpu")
    if "width" not in ckpt["config"]:
        raise SystemExit("only V1-V4 timed checkpoints can be grown, not the video network")
    grown = grow_checkpoint(ckpt, params_factor=args.params_factor, width=args.width, extra_depth=args.extra_depth,
                            noise=args.noise, seed=args.seed, source_sha256=file_hash(args.source))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(grown, args.out)
    new_model, _ = load_model(args.out, "cpu")
    torch.manual_seed(0)
    video = torch.randint(0, 256, (2, 12, 3, 288, 128), dtype=torch.uint8)
    frame_s = (torch.arange(12)/60.)[None].repeat(2, 1)
    query_s = torch.sort(torch.rand(2, 64)*11/60).values
    with torch.no_grad():
        a, b = old_model(video, frame_s, query_s), new_model(video, frame_s, query_s)
    diff = max((a[k]-b[k]).abs().max().item() for k in a)
    print(json.dumps(dict(out=str(args.out), sha256=file_hash(args.out), recipe=grown["config"]["growth"][-1],
                          random_input_max_abs_diff=diff), indent=2))


if __name__ == "__main__":
    main()
