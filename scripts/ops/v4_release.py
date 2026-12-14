"""One immutable Git archive and finite, digest-bound V4 launch inputs."""

from __future__ import annotations

import os
import re
import tarfile
from pathlib import PurePosixPath

from v4_names import dated_name, position
from v4_runtime import read, regular, require, sha, write

TREES = ("config", "scripts/ops", "src")
MAX_HOURS = 24


def safe_relative(name):
    p = PurePosixPath(name)
    require(
        not p.is_absolute()
        and p.parts
        and ".." not in p.parts
        and str(p) == name
        and "\\" not in name,
        "untrusted component",
    )
    return p


def check_files(root, pins):
    require(
        root.resolve(strict=True) == root and root.is_dir() and pins,
        "missing release root",
    )
    for entry in root.rglob("*"):
        require(
            not entry.is_symlink()
            and (entry.is_dir() or entry.relative_to(root).as_posix() in pins),
            "unexpected deployment member",
        )
    for name, pin in pins.items():
        require(
            sha(regular(root / safe_relative(name))) == pin, "changed deployment member"
        )
    return pins


def install(path, identity, root):
    require(sha(regular(path)) == identity, "release tar changed")
    root.mkdir(mode=0o700, exist_ok=True)
    require(root.resolve(strict=True) == root, "aliased release")
    pins = {}
    total = 0
    with tarfile.open(path, "r:gz") as packet:
        for entry in packet:
            name = entry.name
            target = root / safe_relative(name)
            require(
                any(name == t or name.startswith(t + "/") for t in TREES)
                or (name == "scripts" and entry.isdir()),
                "unexpected deployment tree",
            )
            if entry.isdir():
                target.mkdir(mode=0o700, parents=True, exist_ok=True)
                require(target.resolve(strict=True) == target, "release alias")
                continue
            total += entry.size
            require(
                entry.isfile() and name not in pins and total < 64 * 2**20,
                "unsupported release entry",
            )
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            pins[name] = write(target, packet.extractfile(entry).read())
            if entry.mode & 0o111:
                target.chmod(0o700)
    return check_files(root, pins)


def campaign(root, key):
    require(
        root.resolve(strict=True) == root
        and root.stat().st_uid == os.getuid()
        and root.stat().st_mode & 0o077 == 0,
        "private deployment required",
    )
    packet = read(root / "campaign.json", key)
    require(
        packet["schema"] == "v4-rig-1"
        and re.fullmatch("[0-9a-f]{32}", packet["run"])
        and re.fullmatch("[0-9a-f]{40}", packet["commit"])
        and packet["profile"] == "round4"
        and all(
            packet.get(flag, True) is True
            for flag in ("fixed_storage", "exclude_h_pause")
        )
        and packet["reclamation"] in ("reclaim", "retain")
        and 1 <= len(packet["cycles"]) <= 12
        and type(packet["hours"]) is int
        and 1 <= packet["hours"] <= MAX_HOURS,
        "invalid campaign envelope",
    )
    i = len(packet["prior"])
    for cycle in packet["cycles"]:
        require(
            position(dated_name(cycle["tranche"])) == i
            and type(cycle["limit"]) is int
            and 1 <= cycle["limit"] <= 1500,
            "nonconsecutive or unbounded campaign",
        )
        i += 1
    require(
        sha(regular(root / "release.tar.gz")) == packet["archive_sha256"],
        "changed collector archive",
    )
    require("identity" not in packet or packet.get("rolling_pair") is True,
            "temporary runner outside a rolling pilot")
    if "rolling_pair" in packet:
        require(bool(packet.get("failures")), "missing prior stopped runs")
    if "failures" in packet or "validation_after" in packet:
        from v4_exclusions import check_selection, exclusions, validation

        lost = exclusions(packet["failures"], set())
        require(
            not {x + ".json" for x in lost}.intersection(packet["indexes"]),
            "withheld recording in prepared stock",
        )
        check_selection(packet["preview"], validation(packet)[0], lost)
    check_files(root / "release", packet["files"])
    check_files(root / "inputs", packet["indexes"])
    return packet
