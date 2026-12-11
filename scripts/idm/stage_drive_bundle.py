#!/usr/bin/env python3
"""Stage an archived timed IDM training bundle directly from Drive into Modal.

Step before the existing train_trick_modal.py train --timed --bundle-hash
workflow. CPU only, explicit spend ceiling, no named long-lived OAuth secret.
Do not run two staging jobs for the same destination bundle simultaneously.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil

from trueskate_ai.data import drive_archive as archive, drive_stage as stage

ROOT = Path(__file__).resolve().parents[2]
CPU_RATE = 0.0000131
MEMORY_RATE = 0.00000222
LAUNCH_ALLOWANCE = 0.05


def reserved_cost(seconds):
    # One physical core, 1 GiB, no GPU. Include a visible launch allowance.
    return math.ceil(100 * (seconds * (CPU_RATE + MEMORY_RATE) + LAUNCH_ALLOWANCE)) / 100


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--remote-root", default=os.environ.get("TRUESKATE_ARCHIVE_REMOTE", archive.DEFAULT_REMOTE))
    p.add_argument("--bundle-hash", required=True)
    p.add_argument("--expected-index", help="independent archive-index SHA-256 from the verified storage receipt")
    p.add_argument("--volume", required=True, help="existing Modal data volume used by the trainer")
    p.add_argument("--rclone", default=shutil.which("rclone") or str(Path.home()/".local/bin/rclone"))
    p.add_argument("--rclone-config", type=Path, default=Path.home()/".config/rclone/rclone.conf")
    p.add_argument("--max-seconds", required=True, type=int, help="bounded CPU job runtime (up to 1800s)")
    p.add_argument("--approved-budget-usd", required=True, type=float)
    p.add_argument("--plan", action="store_true", help="verify remote listing and budget only; do not refresh credentials or launch Modal")
    p.add_argument("--allow-scoped-access-token", action="store_true", help="explicitly authorize the temporary Drive access token in Modal")
    args = p.parse_args(argv)
    if not archive._digest_ok(args.bundle_hash) or not 1 <= args.max_seconds <= 1800:
        p.error("exact bundle SHA-256 and 1–1800 sec maximum required")
    if args.expected_index is not None and not archive._digest_ok(args.expected_index):
        p.error("expected archive index must be an exact SHA-256")
    reserve = reserved_cost(args.max_seconds)
    if not math.isfinite(args.approved_budget_usd) or args.approved_budget_usd < reserve:
        p.error(f"approved budget must cover the conservative ${reserve:.2f} CPU reservation")
    remote = archive.remote_path(args.remote_root, "bundles", args.bundle_hash)
    store = archive.Rclone(args.rclone, args.rclone_config)
    index = archive.load_remote_index(store, remote)
    if args.expected_index is not None and archive.identity(index) != args.expected_index:
        raise ValueError("Drive archive index differs from the independent storage receipt")
    if index["metadata"].get("bundle_digest") != args.bundle_hash:
        raise ValueError("archive key does not identify the expected learner input")
    specs = stage.download_plan(index, store.list(archive.remote_path(remote, archive.PAYLOAD)))
    if args.plan:
        print(json.dumps(dict(bundle_hash=args.bundle_hash, volume=args.volume, files=len(specs),
                             bytes=sum(r["bytes"] for r in specs), reserved_usd=reserve, planned=True), indent=2))
        return
    if not args.allow_scoped_access_token:
        p.error("explicit temporary access-token authorization required before Modal staging")
    token = stage.mint_access_token(args.rclone_config, args.remote_root.split(":", 1)[0],
                                    required_seconds=args.max_seconds + 120)
    import modal
    # Existing trainer volume: never create/replace one because of a typo.
    volume = modal.Volume.from_name(args.volume, create_if_missing=False)
    app = modal.App("trueskate-drive-timed-stage")
    image = (modal.Image.debian_slim(python_version="3.11")
             .env({"PYTHONPATH": "/root/src"})
             .add_local_dir(str(ROOT/"src/trueskate_ai"), remote_path="/root/src/trueskate_ai"))
    secret = modal.Secret.from_dict({"TRUESKATE_STAGE_ACCESS_TOKEN": token})

    @app.function(image=image, volumes={"/data": volume}, secrets=[secret], cpu=1, memory=1024,
                  timeout=args.max_seconds, retries=0, max_containers=1, serialized=True)
    def worker(index, specs, seconds):
        import os
        from pathlib import Path
        from trueskate_ai.data.drive_stage import stage_bundle
        return stage_bundle(Path("/data"), index, specs, os.environ["TRUESKATE_STAGE_ACCESS_TOKEN"],
                            seconds=seconds, commit=volume.commit)

    with app.run():
        result = worker.remote(index, specs, args.max_seconds)
    print(json.dumps(dict(result, volume=args.volume, reserved_usd=reserve), indent=2))


if __name__ == "__main__":
    main()
