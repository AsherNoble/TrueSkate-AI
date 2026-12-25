"""Charge Drive staging and bundle assembly to the same ledger as V4 training."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

from train_trick_modal import DATA_VOLUME, ROOT, reserve_cloud_cost


def verify_hash(value):
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected exact timed bundle digest")
    return value


def stage(args):
    # Invoke the storage release's own dry run and use its resource reservation.
    script = args.storage_release / "scripts/idm/stage_drive_bundle.py"
    cmd = [sys.executable, str(script), "--bundle-hash", args.bundle_hash,
           "--volume", args.volume, "--expected-index", args.expected_index,
           "--max-seconds", str(args.max_seconds),
           "--approved-budget-usd", str(args.cap)]
    env = dict(os.environ, PYTHONPATH=str(args.storage_release / "src"))
    plan = json.loads(subprocess.check_output([*cmd, "--plan"], env=env))
    if plan["bundle_hash"] != args.bundle_hash or plan["volume"] != args.volume:
        raise ValueError("staging plan differs from requested bundle")
    reserve_cloud_cost(args.ledger, "stage-"+args.bundle_hash, args.max_seconds,
                       plan["reserved_usd"], args.cap)
    subprocess.run([*cmd, "--allow-scoped-access-token"], check=True, env=env)


def assemble(args):
    import modal
    if len(args.hashes) < 2 or len(set(args.hashes)) != len(args.hashes):
        raise ValueError("expected distinct V3 and V4 bundle digests")
    seconds = args.max_seconds
    if not 60 <= seconds <= 10800:
        raise ValueError("assembly reservation must be 60–10800 seconds")
    cost = math.ceil(100 * (seconds * (4 * .0000131 + 16 * .00000222) + .05)) / 100
    app = modal.App("trueskate-v4-assemble")
    volume = modal.Volume.from_name(args.volume, create_if_missing=False)
    image = (modal.Image.debian_slim(python_version="3.11")
             .apt_install("ffmpeg", "libglib2.0-0")
             .pip_install("numpy==2.4.6", "torch==2.12.0", "pillow==12.2.0",
                          "opencv-python-headless==4.13.0.92", "scipy==1.17.1")
             .env({"PYTHONPATH": "/root/src"})
             .add_local_dir(str(ROOT/"src/trueskate_ai"), remote_path="/root/src/trueskate_ai"))

    @app.function(image=image, volumes={"/data": volume}, cpu=(4,4), memory=(16384,16384),
                  timeout=seconds, retries=0, max_containers=1, scaledown_window=2, serialized=True)
    def combine(hashes):
        from trueskate_ai.idm.timed_dataset import combine_bundles, excluded_recordings, load_bundle
        root = Path("/data")
        sources = [root/h/"bundle.json" for h in hashes]
        temp = root / (".assembling-v4-" + uuid.uuid4().hex)
        result = combine_bundles(sources, temp, expected_digests=hashes, exclude=excluded_recordings())
        dest = root / result["bundle"]
        if dest.exists():
            if load_bundle(dest/"bundle.json")[0] != result["bundle"]:
                raise ValueError("existing final training bundle differs")
            import shutil
            shutil.rmtree(temp)
        else:
            temp.rename(dest)
        volume.commit()
        return result

    reserve_cloud_cost(args.ledger, "combine-v4", seconds, cost, args.cap)
    with app.run():
        print(json.dumps(combine.remote(args.hashes)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--cap", type=float, default=25.)
    p.add_argument("--volume", default=DATA_VOLUME)
    sub = p.add_subparsers(dest="action", required=True)
    one = sub.add_parser("stage")
    one.add_argument("--storage-release", required=True, type=Path)
    one.add_argument("--bundle-hash", required=True, type=verify_hash)
    one.add_argument("--expected-index", required=True, type=verify_hash, help="independent bundle receipt index_sha256")
    one.add_argument("--max-seconds", type=int, default=1800)
    group = sub.add_parser("assemble")
    group.add_argument("hashes", nargs="+", type=verify_hash)
    group.add_argument("--max-seconds", type=int, default=10800)
    args = p.parse_args(argv)
    (stage if args.action == "stage" else assemble)(args)


if __name__ == "__main__":
    main()
