"""Portable lossless ZIP storage for a closed recording's original file bytes."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from pathlib import Path
import shutil
import stat
import zipfile

from . import drive_archive as ar

SCHEMA = "trueskate-drive-recording-zip-v1"
MEDIA = {".mp4", ".mov", ".png", ".jpg", ".jpeg", ".webp", ".npz", ".gz", ".zip"}
BLOCK = 1024**2


def pack_name(row):
    name = row["path"]
    if row["bytes"] >= 8 * BLOCK:
        return hashlib.sha256(name.encode()).hexdigest() + ".zip"
    if Path(name).suffix.lower() in MEDIA:
        return "small-media.zip"
    return "metadata.zip"


def groups(rows):
    out = defaultdict(list)
    for row in rows:
        out[pack_name(row)].append(row)
    return out


def validate(index):
    packs = index["packs"]
    if index["kind"] != "recording" or not isinstance(packs, list):
        raise ValueError("invalid recording pack declaration")
    names = []
    for p in packs:
        if (not isinstance(p, dict) or set(p) != {"name", "bytes", "sha256"}
                or type(p["bytes"]) is not int or p["bytes"] <= 0 or not ar._digest_ok(p["sha256"])):
            raise ValueError("invalid recording pack receipt")
        names.append(p["name"])
    if names != sorted(groups(index["files"])):
        raise ValueError("missing, unexpected, or repeated recording pack")


def check_zip(path, rows, *, target=None, wanted=None, guard=lambda: None):
    """Check the directory and hash decompressed data without trusting ZIP paths."""
    with zipfile.ZipFile(path, "r") as z:
        entries = z.infolist()
        if [e.filename for e in entries] != [r["path"] for r in rows]:
            raise ValueError("unexpected ZIP members or member order")
        for entry, row in zip(entries, rows):
            if (entry.file_size != row["bytes"] or entry.is_dir() or entry.flag_bits & 1
                    or stat.S_ISLNK(entry.external_attr >> 16)
                    or entry.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED)):
                raise ValueError("invalid ZIP member")
            if wanted is not None and entry.filename not in wanted:
                continue
            guard()
            output = None
            if target is not None:
                leaf = ar.member(target, row["path"], missing=True)
                leaf.parent.mkdir(parents=True, exist_ok=True)
                output = ar.member(target, row["path"], missing=True).open("xb")
            try:
                h = hashlib.sha256(); count = 0
                with z.open(entry) as stream:
                    while block := stream.read(BLOCK):
                        count += len(block)
                        if count > row["bytes"]:
                            raise ValueError("ZIP member exceeds indexed size")
                        h.update(block)
                        if output is not None:
                            output.write(block)
                if count != row["bytes"] or h.hexdigest() != row["sha256"]:
                    raise ValueError("decompressed ZIP member differs from source SHA-256")
            finally:
                if output is not None:
                    output.close()


def build(root, index, stage, *, guard=lambda: None):
    if index["schema"] != ar.SCHEMA or index["kind"] != "recording":
        raise ValueError("lossless packs require an ordinary recording source index")
    rows = ar.members(index)
    if shutil.disk_usage(stage).free < sum(row["bytes"] for row in rows)*1.02 + 2*1024**3:
        raise OSError("insufficient temporary space for a recording and 2 GiB reserve")
    packs = []
    for name, group in sorted(groups(rows).items()):
        path = stage / name
        with zipfile.ZipFile(path, "x", allowZip64=True) as z:
            for row in group:
                guard()
                info = zipfile.ZipInfo(row["path"], date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                info.file_size = row["bytes"]
                info.compress_type = (zipfile.ZIP_STORED if Path(row["path"]).suffix.lower() in MEDIA
                                      else zipfile.ZIP_DEFLATED)
                # Python 3.11 ZipInfo exposes this as a private field. Level 1
                # is lossless and keeps CPU use low on the Intel capture rig.
                info._compresslevel = 1
                with ar.member(root, row["path"]).open("rb") as raw, z.open(info, "w") as sink:
                    shutil.copyfileobj(raw, sink, length=BLOCK)
        check_zip(path, group, guard=guard)
        packs.append(dict(name=name, bytes=path.stat().st_size, sha256=ar.digest(path)))
    return ar.validate_index(dict(index, schema=SCHEMA, packs=packs))


def verify_cloud(store, remote, index):
    expected = {p["name"]:p for p in index["packs"]}
    listing = store.list(ar.remote_path(remote, "packs"))
    seen = set()
    for item in listing:
        name = item.get("Path")
        if (name not in expected or name in seen or item.get("IsDir") or item.get("Size") != expected[name]["bytes"]
                or item.get("Hashes", {}).get("sha256") != expected[name]["sha256"]):
            raise ValueError("remote pack name, size or SHA-256 differs")
        seen.add(name)
    if seen != set(expected):
        raise ValueError("missing remote recording pack")


def unpack(store, remote, index, stage, wanted, cache):
    """If stage is None, verify the decompressed members without publishing them."""
    group = groups(index["files"])
    names = {pack_name(r) for r in index["files"] if r["path"] in wanted}
    store.copy_members(ar.remote_path(remote, "packs"), cache, sorted(names))
    for p in index["packs"]:
        if p["name"] not in names:
            continue
        local = ar.member(cache, p["name"])
        if local.stat().st_size != p["bytes"] or ar.digest(local) != p["sha256"]:
            raise ValueError("downloaded pack failed SHA-256 verification")
        check_zip(local, group[p["name"]], target=stage, wanted=wanted, guard=getattr(store, "guard", lambda: None))
