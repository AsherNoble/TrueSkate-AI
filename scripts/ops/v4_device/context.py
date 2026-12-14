"""Checks shared by the GUI-only V4 transaction, independent of Desktop access."""

import os
import time
from datetime import datetime, timezone
from pathlib import Path

from v4_names import dated_name
from v4_runtime import Rig, read, regular, require, sha

IMAGE_SHA = "07cba6b83a07d7ec2d58d977c8222759ec115afa8282787c760a37f4d0313ba9"
STOCK_SHA = "83491c606a353300b2e6c243c20d65a61360ab868807023aa6030259475fb29f"
PILOT = "M1-RECURSIVE-PILOT-20261129"
QUAL = "M1-ROUND4-TEN-PARK-QUAL-20261212-R3"
STAGED = "Staged for verified storage handback and park qualification"


def active_root():
    root = Path(__file__).resolve().parents[4]
    require(
        __debug__
        and os.getenv("TRUESKATE_PARK_PROFILE") == "round4"
        and root.parent == Rig().evidence
        and root.name.startswith("M1-RECURSIVE-ROUND4")
        and Path(__file__).resolve() == root / "release/scripts/ops/v4_device/context.py",
        "require isolated round4 deployment",
    )
    dated_name(root.name.removeprefix("M1-RECURSIVE-").lower())
    return root


def marker(root):
    owner = "codex " + root.name.removeprefix("M1-RECURSIVE-").lower()
    control = root / "controller"
    path = regular(control / "owner")
    require(
        path.samefile(regular(Rig().marker))
        and path.stat().st_nlink == 2
        and path.read_bytes() == (owner + "\n").encode(),
        "wrong rig marker",
    )
    return owner


def guard(root, *, paused=False):
    owner = marker(root)
    control = root / "controller"
    permit = read(control / "supervision.json")
    book = read(control / "booking.json", permit["booking"])
    require(
        owner == book["owner"]
        and permit["token"] == book["token"]
        and 0 <= time.time() - permit["time"] < 70
        and datetime.now(timezone.utc) < datetime.fromisoformat(book["until"]),
        "lost supervisor",
    )
    require(
        sha(regular(root / "manifest.json")) == book["manifest_sha256"]
        and regular(root / "decode-threads").read_text().strip() == "2",
        "changed manifest or thread limit",
    )
    rig = Rig()
    rig.holds(
        (
            root / "STOP",
            root / "PAUSE",
            root / "captures/STOP",
            rig.evidence / QUAL / "PAUSE",
            rig.evidence / QUAL / "qualification/STOP",
        )
    )
    hold = root / "captures/PAUSE"
    if paused:
        regular(hold)
    else:
        require(not os.path.lexists(hold), "collector paused")
        require(time.time() < book["physical_deadline"], "physical deadline passed")
    rig.free()
    return book
