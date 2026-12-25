"""Immutable, checked file archives over rclone (no sync or remote deletion).

Archive indices are published last, after all listed payload files agree with
local SHA-256 values. Paths are relative to a caller-selected local tree so
restores can retain the original directory relationships without rewriting
research evidence. A partial upload is never a committed archive.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import tempfile
import time
from typing import Callable, Iterable

from . import drive_folders, drive_packs

SCHEMA = "trueskate-drive-archive-v1"
INDEX = "archive-index.json"
PAYLOAD = "files"
KINDS = {"recording", "timed-bundle", "idm-retention"}
DEFAULT_REMOTE = "trueskate-drive-personal:TrueSkate-AI-Archive/synthetic-idm"
_SECRET_NAMES = {".env", ".env.local", "rclone.conf", "credentials.json", "client_secret.json"}
_SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}


def relative(value: str) -> str:
    """Refuse paths that rclone or a local restore could interpret differently."""
    if (not isinstance(value, str) or not value or value.startswith("/") or "\\" in value
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValueError(f"unsafe archive relative path: {value!r}")
    p = PurePosixPath(value)
    if str(p) != value or any(part in (".", "..") for part in p.parts) or not p.parts:
        raise ValueError(f"noncanonical archive relative path: {value!r}")
    if any(part == ".git" or part in _SECRET_NAMES or part.startswith(".env.")
           or part.startswith("client_secret_") or PurePosixPath(part).suffix.lower() in _SECRET_SUFFIXES
           for part in p.parts):
        raise ValueError(f"credential or Git metadata is not archive material: {value!r}")
    return value


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(path: Path) -> tuple[int, ...]:
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"not a regular archive file: {path.name}")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def member(root: Path, name: str, *, missing: bool = False) -> Path:
    """Check every component, not only the leaf, for symlinks."""
    root = Path(root).resolve(strict=True)
    path = root
    parts = PurePosixPath(relative(name)).parts
    for i, piece in enumerate(parts):
        path = path / piece
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            if missing:
                return root.joinpath(*parts)
            raise
        if stat.S_ISLNK(mode) or not (stat.S_ISREG(mode) if i == len(parts) - 1 else stat.S_ISDIR(mode)):
            raise ValueError(f"unsafe archive member: {name}")
    return path


def tree_names(root: Path, subtree: Path) -> list[str]:
    root = Path(root).resolve(strict=True)
    subtree = Path(subtree)
    if subtree.is_symlink() or not subtree.is_dir():
        raise ValueError("archive subtree must be a real directory")
    subtree = subtree.resolve(strict=True)
    if not subtree.is_relative_to(root):
        raise ValueError("archive subtree outside archive root")
    out = []
    for directory, dirs, files in os.walk(subtree, followlinks=False):
        directory = Path(directory)
        for name in dirs:
            p = directory / name
            if p.is_symlink():
                raise ValueError(f"archive directory contains a symlink: {p.name}")
            relative(p.relative_to(root).as_posix())
        for name in files:
            p = directory / name
            rel = relative(p.relative_to(root).as_posix())
            member(root, rel)
            out.append(rel)
    return sorted(out)


def _digest_ok(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def canonical(index: dict) -> bytes:
    return (json.dumps(index, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def identity(index: dict) -> str:
    return hashlib.sha256(canonical(index)).hexdigest()


def validate_index(index: dict) -> dict:
    packed = isinstance(index, dict) and index.get("schema") == drive_packs.SCHEMA
    fields = {"schema", "kind", "metadata", "files"} | ({"packs"} if packed else set())
    if (not isinstance(index, dict) or set(index) != fields
            or index["schema"] not in (SCHEMA, drive_packs.SCHEMA) or index["kind"] not in KINDS
            or not isinstance(index["metadata"], dict) or not isinstance(index["files"], list)
            or not index["files"]):
        raise ValueError("invalid archive index")
    seen = set(); folded = set(); ordered = []
    for row in index["files"]:
        if (not isinstance(row, dict) or set(row) != {"path", "bytes", "sha256"}
                or type(row["bytes"]) is not int or row["bytes"] < 0 or not _digest_ok(row["sha256"])):
            raise ValueError("invalid archive member metadata")
        name = relative(row["path"])
        if name in seen or name.casefold() in folded:
            raise ValueError(f"duplicate or case-colliding archive member: {name}")
        seen.add(name); folded.add(name.casefold()); ordered.append(name)
    if ordered != sorted(ordered):
        raise ValueError("archive index files must have stable sorted paths")
    for name in seen:
        if any(str(p) in seen for p in PurePosixPath(name).parents if str(p) != "."):
            raise ValueError("archive contains file/directory path conflict")
    if packed:
        drive_packs.validate(index)
    return index


def build_index(root: Path, names: Iterable[str], kind: str, metadata: dict, *, verified_members=None) -> tuple[dict, dict]:
    """Reuse a digest only for the same file signature seen by its verifier."""
    root = Path(root).resolve(strict=True)
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError("duplicate input files")
    verified_members = verified_members or {}
    rows, saved = [], {}
    for name in sorted(names):
        path = member(root, name)
        before = signature(path)
        if name in verified_members:
            sha, checked = verified_members[name]
            if before != checked:
                raise ValueError(f"archive source changed after verification: {name}")
        else:
            sha = digest(path)
        if signature(path) != before:
            raise ValueError(f"archive source changed while hashing: {name}")
        rows.append({"path": name, "bytes": before[2], "sha256": sha})
        saved[name] = before
    return validate_index(dict(schema=SCHEMA, kind=kind, metadata=metadata, files=rows)), saved


def unchanged(root: Path, saved: dict) -> bool:
    try:
        return all(signature(member(root, name)) == before for name, before in saved.items())
    except (OSError, ValueError):
        return False


def members(index: dict, selected: Iterable[str] | None = None) -> list[dict]:
    validate_index(index)
    want = {r["path"] for r in index["files"]} if selected is None else set(selected)
    rows = [row for row in index["files"] if row["path"] in want]
    if not rows or {r["path"] for r in rows} != want:
        raise ValueError("selection names absent from committed archive")
    return rows


def match_file(root: Path, row: dict) -> bool:
    try:
        p = member(root, row["path"])
        return p.stat().st_size == row["bytes"] and digest(p) == row["sha256"]
    except (OSError, ValueError):
        return False


def remote_path(base: str, *parts: str) -> str:
    # Explicit rclone remote, never a local destination or an option.
    if (not isinstance(base, str) or ":" not in base or base.startswith("-")
            or any(ord(c) < 32 for c in base)):
        raise ValueError("expected rclone remote:folder")
    alias, sub = base.split(":", 1)
    if not alias or not all(c.isalnum() or c in "_-" for c in alias) or not sub.strip("/"):
        raise ValueError("archive remote must have a dedicated non-root folder")
    relative(sub.rstrip("/"))
    return "/".join([base.rstrip("/"), *(relative(x) for x in parts)])


class Rclone:
    """Small injectable adapter; it never invokes sync, move, purge or delete."""
    def __init__(self, binary="rclone", config=None, *, timeout=1800, folders=None, guard: Callable[[], None] | None = None):
        self.binary = str(binary)
        self.config = str(config) if config is not None else None
        self.timeout = timeout
        self.folders = drive_folders.validate({} if folders is None else folders)
        self.guard = guard or (lambda: None)

    def run(self, *args: str, missing_ok=False) -> bytes | None:
        self.guard()
        flags, args = drive_folders.anchored(args, self.folders)
        command = [self.binary, *flags, *( ["--config", self.config] if self.config else []),
                   "--contimeout", "20s", "--timeout", "120s", "--retries", "2",
                   "--low-level-retries", "3", *map(str, args)]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.monotonic() + self.timeout
        try:
            while True:
                self.guard()
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"rclone {args[0]} exceeded its wall-clock limit")
                try:
                    out, err = proc.communicate(timeout=min(1, left))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            proc.terminate()
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.communicate()
            raise
        self.guard()
        if missing_ok and proc.returncode == 3:
            return None
        if proc.returncode:
            # Don't dump API response bodies, headers, config or token.
            raise RuntimeError(f"rclone {args[0]} failed (exit {proc.returncode}): {err.decode(errors='replace')[-500:]}")
        return out

    def list(self, remote: str, *, recursive=True, missing_ok=False):
        data = self.run("lsjson", remote, "--files-only", "--hash", *(["--recursive"] if recursive else []),
                        missing_ok=missing_ok)
        return [] if data is None else json.loads(data)

    def cat(self, remote: str) -> bytes:
        return self.run("cat", remote)

    def copy_members(self, source, target, names: Iterable[str]) -> None:
        names = list(names)
        if not names:
            return
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as selection:
            selection.write("\n".join(relative(n) for n in names) + "\n"); selection.flush()
            # The rig uploads a few large movies/arrays alongside many tiny
            # receipts. Keep both sizes moving and bound Drive chunk buffers
            # to 8 * 16 MiB. Other remotes and restores keep their old settings.
            personal_upload = isinstance(source, Path) and str(target).startswith(DEFAULT_REMOTE + "/")
            tuning = (["--transfers", "8", "--drive-chunk-size", "16Mi", "--order-by", "size,mixed,50"]
                      if personal_upload else ["--transfers", "4"])
            if personal_upload and str(target).endswith("/packs"):
                # Four recording workers need at most 4 * 4 * 16 MiB
                # of nominal Drive chunk buffers when uploading ZIPs.
                tuning[1] = "4"
            # Compare contents, not dates: a retry rebuilds identical ZIPs with new dates.
            self.run("copy", str(source), str(target), "--files-from-raw", selection.name,
                     "--immutable", "--checksum", *tuning, "--checkers", "4", "--stats", "0")

    def copy_from_drive(self, source: str, target: str) -> None:
        base = DEFAULT_REMOTE + "/recordings/"
        if source == target or not all(p.startswith(base) and relative(p[len(base):]) for p in (source, target)):
            raise ValueError("pack reuse requires two distinct archive locations")
        self.run("copyto", source, target, "--immutable", "--checksum", "--stats", "0")

    def copy_index(self, content: bytes, remote: str) -> None:
        with tempfile.NamedTemporaryFile() as f:
            f.write(content); f.flush()
            self.run("copyto", f.name, remote, "--immutable", "--checksum", "--stats", "0")


def verify_listing(index: dict, listing: list[dict]) -> dict:
    rows = {r["path"]: r for r in members(index)}
    found = {}
    for item in listing:
        name = relative(item["Path"])
        if name in found or name not in rows:
            raise ValueError(f"archive remote has duplicate or unexpected payload: {name}")
        expected = rows[name]
        if (item.get("IsDir") or item.get("Size") != expected["bytes"]
                or item.get("Hashes", {}).get("sha256") != expected["sha256"]):
            raise ValueError(f"remote size or SHA-256 missing/different: {name}")
        found[name] = item
    if set(found) != set(rows):
        raise ValueError("archive payload is incomplete")
    return found


def load_remote_index(store, remote: str) -> dict:
    root = store.list(remote, recursive=False)
    if sum(r.get("Path") == INDEX for r in root) != 1:
        raise ValueError("archive index absent or ambiguous (upload not committed)")
    index_bytes = store.cat(remote_path(remote, INDEX))
    index = validate_index(json.loads(index_bytes))
    if canonical(index) != index_bytes:
        raise ValueError("archive index is not canonical")
    return index


def verify_payload(store, remote, index):
    if index["schema"] == drive_packs.SCHEMA:
        drive_packs.verify_cloud(store, remote, index)
    else:
        verify_listing(index, store.list(remote_path(remote, PAYLOAD)))


def publish(store, remote: str, root: Path, index: dict, snapshot: dict, *, recheck=None, packed=False,
            pack_receipts=None, include_committed_index=False) -> dict:
    """Upload, verify the commit marker, and optionally return its readback to the receipt writer."""
    rows = members(index)
    if set(snapshot) != {row["path"] for row in rows} or not unchanged(root, snapshot):
        raise ValueError("archive source changed before upload")
    existing = store.list(remote, recursive=False, missing_ok=True)
    reused = 0
    found = sum(row.get("Path") == INDEX for row in existing)
    if found:
        committed = load_remote_index(store, remote)
        same_source = {k: committed[k] for k in ("kind", "metadata", "files")} == {k: index[k] for k in ("kind", "metadata", "files")}
        if found != 1 or not same_source:
            raise ValueError("remote key already commits different material; use a new explicit key")
        index = committed
    elif packed:
        with tempfile.TemporaryDirectory(prefix="drive-zip-") as scratch:
            stage = Path(scratch)
            index = drive_packs.build(root, index, stage, guard=getattr(store, "guard", lambda: None))
            reused = drive_packs.upload(store, stage, remote, index, pack_receipts)
    else:
        store.copy_members(root, remote_path(remote, PAYLOAD), (r["path"] for r in rows))
    verify_payload(store, remote, index)
    if found and index["schema"] == drive_packs.SCHEMA:
        # A previous receipt might not have survived interruption. Re-establish
        # the link between the current source hashes and the actual cloud ZIP
        # contents before issuing another receipt for an existing object.
        with tempfile.TemporaryDirectory(prefix="drive-zip-recheck-") as scratch:
            drive_packs.unpack(store, remote, index, None, {r["path"] for r in rows}, Path(scratch))
    if not unchanged(root, snapshot) or (recheck is not None and not recheck()):
        raise ValueError("source changed during archive upload; no commit published")
    if not found:
        store.copy_index(canonical(index), remote_path(remote, INDEX))
    committed = load_remote_index(store, remote)
    if committed != index:
        raise ValueError("published index differs from checked archive")
    return dict(archive=remote, index_sha256=identity(index), files=len(rows),
                bytes=sum(r["bytes"] for r in rows), verified=True,
                **({"committed_index": committed} if include_committed_index else {}),
                **({"copied_from_drive_bytes": reused} if reused else {}),
                **({"stored_bytes": sum(p["bytes"] for p in index["packs"]), "encoding": drive_packs.SCHEMA}
                   if index["schema"] == drive_packs.SCHEMA else {}))


def restore(store, remote: str, target: Path, *, selected=None, expected_index=None) -> dict:
    """Restore missing exact members, never overwrite a different local file."""
    index = load_remote_index(store, remote)
    if expected_index is not None and identity(index) != expected_index:
        raise ValueError("archive index identity differs from requested receipt")
    rows = members(index, selected)
    # Recheck remote payload even on a cache hit. Duplicate Drive names are
    # not an acceptable way to pick which bytes count as the archive.
    verify_payload(store, remote, index)
    target = Path(target)
    if target.is_symlink():
        raise ValueError("restore target must not be a symlink")
    target.mkdir(parents=True, exist_ok=True)
    target = target.resolve(strict=True)
    missing = []
    for row in rows:
        p = member(target, row["path"], missing=True)
        if not p.exists():
            missing.append(row)
        elif not match_file(target, row):
            raise ValueError(f"refusing to overwrite differing local file: {row['path']}")
    if missing:
        with tempfile.TemporaryDirectory(prefix=".archive-restore-", dir=target) as temp:
            stage = Path(temp)
            if index["schema"] == drive_packs.SCHEMA:
                with tempfile.TemporaryDirectory(prefix=".archive-packs-", dir=target) as temp_packs:
                    drive_packs.unpack(store, remote, index, stage, {r["path"] for r in missing}, Path(temp_packs))
            else:
                store.copy_members(remote_path(remote, PAYLOAD), stage, (r["path"] for r in missing))
            if any(not match_file(stage, r) for r in missing):
                raise ValueError("downloaded archive member failed SHA-256 verification")
            # Publish each verified leaf without overwriting a pre-existing file,
            # including one created by another cooperating process meanwhile.
            for row in missing:
                p = member(target, row["path"], missing=True)
                p.parent.mkdir(parents=True, exist_ok=True)
                p = member(target, row["path"], missing=True)
                try:
                    os.link(member(stage, row["path"]), p)
                except FileExistsError:
                    if not match_file(target, row):
                        raise ValueError("restore destination appeared with different bytes")
    if any(not match_file(target, row) for row in rows):
        raise ValueError("restored member changed during publication")
    return dict(index_sha256=identity(index), files=len(rows), bytes=sum(r["bytes"] for r in rows),
                downloaded_files=len(missing), downloaded_bytes=sum(r["bytes"] for r in missing), verified=True,
                **({"downloaded_pack_bytes": sum(p["bytes"] for p in index["packs"]
                                                 if p["name"] in {drive_packs.pack_name(r) for r in missing})}
                   if index["schema"] == drive_packs.SCHEMA else {}))
