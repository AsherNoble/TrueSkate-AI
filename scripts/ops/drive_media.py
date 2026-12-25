#!/usr/bin/env python3
"""Free rig space by deleting media files whose exact bytes are already on Drive.

Recordings, frame arrays and screenshots are matched by SHA-256 against restore
catalogues (SQLite: files(path, bytes, sha), objects(sha, remote, member)).
The December catalogue already holds most of the rig. Contents it lacks are
uploaded first, in the same blob/tar layout, to a new catalogue that also
records every path deleted here, so any deleted path can be restored.

  scan     list and hash candidate media under named folders (no deletion)
  upload   upload hashed contents absent from every catalogue
  cloud    list Drive now and check every object a deletion would rely on
  evict    delete files whose object passed `cloud` (dry run unless --apply)
  sample   download a few deleted files' objects and check their SHA-256

Nothing on Drive is ever deleted or overwritten. Run on the rig with
PYTHONPATH=src:scripts/ops and the exclusive storage booking.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import stat
import tarfile
import tempfile
import time
import zipfile

MEDIA = {".mp4", ".mov", ".npy", ".npz", ".png", ".jpg", ".jpeg"}
# Software, browser data and live environments are never media evidence.
ALWAYS_SKIP = ("*/site-packages/*", "*/.venv/*", "*/deps/*", "*.app/*", "*/profile/*", "*/node_modules/*")
BATCH = 512 * 1024**2
SCHEMA = """
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, bytes INTEGER NOT NULL, sha TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS objects(sha TEXT PRIMARY KEY, remote TEXT NOT NULL, member TEXT);
CREATE TABLE IF NOT EXISTS pins(remote TEXT PRIMARY KEY, bytes INTEGER NOT NULL, sha TEXT NOT NULL);
"""


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(path: Path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode):
        raise ValueError(f"not a regular file: {path}")
    return s.st_ino, s.st_size, s.st_mtime_ns


def is_sha(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


# ---------------------------------------------------------------- inventory

def kept_paths(home: Path, lines) -> set:
    """Relative paths of the kept files; a folder keeps everything inside it."""
    out = set()
    for line in lines:
        name = line.strip()
        if not name:
            continue
        p = Path(os.path.normpath(home / name))
        if not p.is_relative_to(home) or p == home or not os.path.lexists(p):
            raise ValueError(f"keep entry matches no file under {home}: {name}")
        inside = p.rglob("*") if p.is_dir() and not p.is_symlink() else ()
        out.update(q.relative_to(home).as_posix() for q in (p, *inside))
    return out


def inventory(home: Path, trees, *, keep=(), skip=(), quiet_seconds=6 * 3600, clock=time.time):
    """Yield (relative path, Path) for media files that may leave the rig."""
    keep = kept_paths(home, keep)
    patterns = (*ALWAYS_SKIP, *skip)
    newest = clock() - quiet_seconds
    for tree in trees:
        top = home / tree
        if top.is_symlink() or not top.is_dir():
            raise ValueError(f"not a real folder: {tree}")
        for folder, dirs, names in os.walk(top, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not (Path(folder) / d).is_symlink())
            for name in sorted(names):
                p = Path(folder) / name
                rel = p.relative_to(home).as_posix()
                if (p.suffix.lower() not in MEDIA or rel in keep or p.is_symlink()
                        or any(fnmatch.fnmatch("/" + rel, pat) for pat in patterns)):
                    continue
                s = p.lstat()
                if stat.S_ISREG(s.st_mode) and s.st_size > 0 and s.st_mtime < newest:
                    yield rel, p


def open_scan(path: Path):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS scan(path TEXT PRIMARY KEY, ino INTEGER, bytes INTEGER, "
               "mtime_ns INTEGER, sha TEXT NOT NULL)")
    return db


def scan(home: Path, trees, db, *, keep=(), skip=(), quiet_seconds=6 * 3600, workers=4, guard=lambda: None):
    known = {r[0]: r[1:] for r in db.execute("SELECT path, ino, bytes, mtime_ns, sha FROM scan")}
    todo, seen = [], set()
    for rel, p in inventory(home, trees, keep=keep, skip=skip, quiet_seconds=quiet_seconds):
        seen.add(rel)
        sig = signature(p)
        if known.get(rel, (None,) * 4)[:3] != sig:
            todo.append((rel, p, sig))

    def one(item):
        guard()
        rel, p, sig = item
        sha = digest(p)
        if signature(p) != sig:
            raise ValueError(f"changed while hashing: {rel}")
        return rel, *sig, sha

    # A path now kept, skipped, changed recently or gone must not stay eligible for deletion.
    dropped = [(rel,) for rel in known if rel not in seen]
    db.executemany("DELETE FROM scan WHERE path=?", dropped)
    db.commit()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, row in enumerate(pool.map(one, todo), 1):
            db.execute("INSERT OR REPLACE INTO scan VALUES(?,?,?,?,?)", row)
            if n % 200 == 0:
                db.commit()
    db.commit()
    return dict(hashed=len(todo), dropped=len(dropped), **totals(db))


def totals(db):
    files, size = db.execute("SELECT COUNT(*), COALESCE(SUM(bytes),0) FROM scan").fetchone()
    return dict(files=files, bytes=size)


# ---------------------------------------------------------------- catalogues

class Catalogs:
    """Old verified catalogues are read only; the last one is this run's, writable."""

    def __init__(self, old, new: Path):
        self.old = [sqlite3.connect(f"file:{Path(p).resolve()}?mode=ro", uri=True) for p in old]
        self.new = sqlite3.connect(new)
        self.new.executescript(SCHEMA)

    def all(self):
        return [*self.old, self.new]

    def object(self, sha):
        for db in self.all():
            row = db.execute("SELECT remote, member FROM objects WHERE sha=?", (sha,)).fetchone()
            if row:
                return row
        return None

    def pins(self):
        # The oldest pin was verified first; a later listing must not replace it.
        out = {}
        for db in reversed(self.all()):
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='pins'").fetchone():
                out.update({r: (n, s) for r, n, s in db.execute("SELECT remote, bytes, sha FROM pins")})
        return out


def pins_from_listing(listing, base):
    """Saved rclone lsjson rows, already verified, become remote -> (bytes, sha)."""
    out = {}
    for row in listing:
        sha = row.get("Hashes", {}).get("sha256")
        if not row.get("IsDir") and is_sha(sha):
            out[base.rstrip("/") + "/" + row["Path"]] = (row["Size"], sha)
    return out


def expected(remote, member, sha, pins):
    """The SHA-256 the Drive object itself must have today, or None if unknown."""
    name = remote.rsplit("/", 1)[-1]
    if member is None:
        return sha  # the object is the file
    if name.endswith(".tar") and is_sha(name[:-4]):
        return name[:-4]  # content-addressed tar
    pin = pins.get(remote)
    return pin[1] if pin else None


# ---------------------------------------------------------------- Drive

class Drive:
    def __init__(self, rclone, *, guard=lambda: None):
        self.rclone = rclone
        self.guard = guard

    def listing(self, remote):
        data = self.rclone.run("lsjson", remote, "--files-only", "--hash", "--recursive", missing_ok=True)
        rows = [] if data is None else json.loads(data)
        return {remote.rstrip("/") + "/" + r["Path"]: (r["Size"], r.get("Hashes", {}).get("sha256")) for r in rows}

    def put(self, local: Path, remote):
        self.guard()
        self.rclone.run("copyto", str(local), remote, "--immutable", "--checksum", "--stats", "0")

    def get(self, remote, local: Path):
        self.guard()
        self.rclone.run("copyto", remote, str(local), "--stats", "0")


def verified_put(drive, local: Path, remote, sha, size):
    drive.put(local, remote)
    found = drive.listing(remote.rsplit("/", 1)[0]).get(remote)
    if found != (size, sha):
        raise ValueError(f"uploaded object size or SHA-256 differs: {remote}")


def batches(rows, limit=BATCH):
    batch, total = [], 0
    for row in rows:
        if batch and (total + row[1] > limit or len(batch) >= 2000):
            yield batch
            batch, total = [], 0
        batch.append(row)
        total += row[1]
    if batch:
        yield batch


def upload(home: Path, scan_db, cats: Catalogs, drive, remote_base, work: Path, guard=lambda: None):
    """Upload each content no catalogue holds; commit it only after a Drive readback."""
    missing = {}
    for path, size, sha in scan_db.execute("SELECT path, bytes, sha FROM scan ORDER BY path"):
        if sha not in missing and cats.object(sha) is None:
            missing[sha] = (path, size)
    rows = sorted(((sha, size, path) for sha, (path, size) in missing.items()), key=lambda r: r[2])
    done = 0
    for batch in batches(rows):
        guard()
        sources = []
        for sha, size, path in batch:
            p = home / path
            if p.stat().st_size != size or digest(p) != sha:
                raise ValueError(f"source changed since scan: {path}")
            sources.append((sha, size, p))
        if len(sources) == 1:
            sha, size, p = sources[0]
            remote = f"{remote_base}/blobs/{sha}"
            verified_put(drive, p, remote, sha, size)
            located = [(sha, remote, None)]
            pin = (remote, size, sha)
        else:
            with tempfile.TemporaryDirectory(dir=work, prefix="pack-") as scratch:
                tar_path = Path(scratch) / "data.tar"
                with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as out:
                    for sha, size, p in sources:
                        guard()
                        info = tarfile.TarInfo(sha)
                        info.size, info.mode = size, 0o600
                        with p.open("rb") as f:
                            out.addfile(info, f)
                check_tar(tar_path, {sha: size for sha, size, _ in sources})
                pack = digest(tar_path)
                remote = f"{remote_base}/packs/{pack}.tar"
                verified_put(drive, tar_path, remote, pack, tar_path.stat().st_size)
                located = [(sha, remote, sha) for sha, _, _ in sources]
                pin = (remote, tar_path.stat().st_size, pack)
        with cats.new:
            cats.new.executemany("INSERT OR IGNORE INTO objects VALUES(?,?,?)", located)
            cats.new.execute("INSERT OR REPLACE INTO pins VALUES(?,?,?)", pin)
        done += len(batch)
    return dict(uploaded_contents=done, uploaded_bytes=sum(r[1] for r in rows))


def check_tar(path: Path, want: dict):
    seen = set()
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if not member.isfile() or member.name not in want or member.name in seen or member.size != want[member.name]:
                raise ValueError("unexpected tar member")
            with archive.extractfile(member) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != member.name:
                    raise ValueError("tar member SHA-256 differs")
            seen.add(member.name)
    if seen != set(want):
        raise ValueError("incomplete tar")


# ---------------------------------------------------------------- cloud check and eviction

def cloud(scan_db, cats: Catalogs, drive, folders, out: Path):
    """Every object a scanned file depends on must be on Drive now with its pinned SHA-256."""
    needed = {}
    for (sha,) in scan_db.execute("SELECT DISTINCT sha FROM scan"):
        obj = cats.object(sha)
        if obj:
            needed.setdefault(obj[0], set()).add((sha, obj[1]))
    live = {}
    for folder in folders:
        live.update(drive.listing(folder))
    pins = cats.pins()
    good, problems = [], []
    for remote, uses in sorted(needed.items()):
        found = live.get(remote)
        want = {expected(remote, member, sha, pins) for sha, member in uses}
        if found is None:
            problems.append(dict(remote=remote, problem="missing"))
        elif len(want) != 1 or None in want:
            problems.append(dict(remote=remote, problem="no pinned SHA-256"))
        elif found[1] != want.pop():
            problems.append(dict(remote=remote, problem="SHA-256 differs"))
        else:
            good.append(remote)
    result = dict(as_of=now(), objects_needed=len(needed), objects_verified=len(good), problems=problems)
    out.write_text(json.dumps(dict(result, verified=good)) + "\n")
    return result


def evict(home: Path, scan_db, cats: Catalogs, cloud_file: Path, log: Path, *, apply=False,
          max_age=6 * 3600, guard=lambda: None):
    state = json.loads(cloud_file.read_text())
    age = dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(state["as_of"])
    if age.total_seconds() > max_age:
        raise ValueError("Drive check is too old; run `cloud` again")
    verified = set(state["verified"])
    freed = removed = 0
    kept = {}
    by_top = {}
    with log.open("a") as out:
        rows = list(scan_db.execute("SELECT path, ino, bytes, mtime_ns, sha FROM scan ORDER BY path"))
        for path, ino, size, mtime, sha in rows:
            guard()
            p = home / path
            obj = cats.object(sha)
            reason = (None if obj and obj[0] in verified else "no verified Drive object")
            if reason is None:
                try:
                    if signature(p) != (ino, size, mtime):
                        reason = "changed since scan"
                except FileNotFoundError:
                    reason = "already gone"
            if reason:
                kept[reason] = kept.get(reason, 0) + 1
                continue
            if apply:
                # Record the path before deleting so restore-by-path always works.
                with cats.new:
                    cats.new.execute("INSERT OR REPLACE INTO files VALUES(?,?,?)", (path, size, sha))
                if signature(p) != (ino, size, mtime):
                    kept["changed since scan"] = kept.get("changed since scan", 0) + 1
                    continue
                links = p.lstat().st_nlink
                p.unlink()
                freed += size if links == 1 else 0
                out.write(json.dumps(dict(path=path, bytes=size, sha=sha, object=obj[0], time=now())) + "\n")
            removed += 1
            top = "/".join(path.split("/")[:2])
            by_top[top] = by_top.get(top, 0) + size
    return dict(apply=apply, files=removed, bytes=sum(by_top.values()), freed_unlinked_bytes=freed,
                kept=kept, by_folder=by_top)


def sample(cats: Catalogs, drive, log: Path, work: Path, n=3, seed=None):
    """Restore a few deleted files from Drive into scratch and check their bytes."""
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    kinds = {}
    for row in rows:
        kind = "tar" if row["object"].endswith(".tar") else "zip" if row["object"].endswith(".zip") else "file"
        kinds.setdefault(kind, []).append(row)
    rng = random.Random(seed)
    # One of each storage kind, then random extras up to n.
    picked = [rng.choice(v) for _, v in sorted(kinds.items())]
    while rows and len(picked) < n:
        picked.append(rng.choice(rows))
    results = []
    for row in picked:
        remote, member = cats.object(row["sha"])
        with tempfile.TemporaryDirectory(dir=work, prefix="sample-") as scratch:
            local = Path(scratch) / "object"
            drive.get(remote, local)
            if member is None:
                sha = digest(local)
            elif remote.endswith(".tar"):
                with tarfile.open(local, "r:") as t, t.extractfile(t.getmember(member)) as f:
                    sha = hashlib.file_digest(f, "sha256").hexdigest()
            else:
                with zipfile.ZipFile(local) as z, z.open(member) as f:
                    sha = hashlib.file_digest(f, "sha256").hexdigest()
        results.append(dict(path=row["path"], object=remote, ok=sha == row["sha"]))
    return dict(checked=len(results), all_ok=all(r["ok"] for r in results), results=results)


def publish(cats: Catalogs, drive, remote, work: Path):
    """Upload one self-contained restore catalogue: every deleted path and the object holding it."""
    out = work / "restore.sqlite"
    out.unlink(missing_ok=True)
    db = sqlite3.connect(out)
    db.executescript(SCHEMA)
    rows = cats.new.execute("SELECT path, bytes, sha FROM files").fetchall()
    missing = 0
    with db:
        db.executemany("INSERT INTO files VALUES(?,?,?)", rows)
        for sha in sorted({r[2] for r in rows}):
            obj = cats.object(sha)
            if obj is None:
                missing += 1
                continue
            db.execute("INSERT OR IGNORE INTO objects VALUES(?,?,?)", (sha, *obj))
        db.executemany("INSERT OR IGNORE INTO pins VALUES(?,?,?)",
                       [(r, n, h) for r, (n, h) in cats.pins().items()])
    db.close()
    if missing:
        out.unlink()
        raise ValueError(f"{missing} deleted contents have no Drive object")
    sha, size = digest(out), out.stat().st_size
    target = f"{remote}/catalogs/{sha}.sqlite"
    verified_put(drive, out, target, sha, size)
    return dict(files=len(rows), catalog=target, sha256=sha, bytes=size)


# ---------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True, help="run folder for scan.sqlite, catalogue and logs")
    p.add_argument("--home", type=Path, default=Path.home())
    p.add_argument("--catalog", type=Path, action="append", default=[], help="verified older catalogue(s)")
    p.add_argument("--remote-base", default="trueskate-drive-personal:TrueSkate-AI-Archive/synthetic-idm")
    p.add_argument("--run-name", default="rig-media-" + dt.date.today().strftime("%Y%m%d"))
    p.add_argument("--rclone", default=str(Path.home() / ".local/bin/rclone"))
    p.add_argument("--rig-lease-owner", help="exact own busy-marker text (required on the rig)")
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--tree", action="append", required=True)
    s.add_argument("--keep-file", type=Path, help="relative paths that must stay, one per line")
    s.add_argument("--skip", action="append", default=[])
    s.add_argument("--quiet-hours", type=float, default=6)
    sub.add_parser("upload")
    c = sub.add_parser("cloud")
    c.add_argument("--pin-listing", action="append", default=[], metavar="BASE=FILE",
                   help="saved verified lsjson listing and the remote folder it lists")
    e = sub.add_parser("evict")
    e.add_argument("--apply", action="store_true", help="really delete (otherwise only report)")
    m = sub.add_parser("sample")
    m.add_argument("--n", type=int, default=3)
    sub.add_parser("publish", help="upload the restore catalogue after evict --apply")
    args = p.parse_args(argv)

    from drive_archive import rig_guard
    from trueskate_ai.data import drive_archive as archive

    if (args.home / "trueskate-ai-runtime").is_dir() and args.action != "scan" and not args.rig_lease_owner:
        p.error("book the rig and pass --rig-lease-owner")
    guard = rig_guard(args.rig_lease_owner)
    guard()
    args.work.mkdir(parents=True, exist_ok=True)
    scan_db = open_scan(args.work / "scan.sqlite")
    cats = Catalogs(args.catalog, args.work / "catalog.sqlite")
    rclone = archive.Rclone(args.rclone, timeout=3600, guard=guard)
    drive = Drive(rclone, guard=guard)
    remote = f"{args.remote_base}/source-files/{args.run_name}"
    if args.action == "scan":
        keep = args.keep_file.read_text().split("\n") if args.keep_file else ()
        result = scan(args.home, args.tree, scan_db, keep=[k for k in keep if k], skip=args.skip,
                      quiet_seconds=args.quiet_hours * 3600, guard=guard)
    elif args.action == "upload":
        result = upload(args.home, scan_db, cats, drive, remote, args.work, guard=guard)
    elif args.action == "cloud":
        for item in args.pin_listing:
            base, _, file = item.partition("=")
            with cats.new:
                cats.new.executemany("INSERT OR IGNORE INTO pins VALUES(?,?,?)",
                                     [(r, n, s) for r, (n, s) in
                                      pins_from_listing(json.loads(Path(file).read_text()), base).items()])
        folders = [f"{args.remote_base}/recordings", f"{args.remote_base}/source-files"]
        result = cloud(scan_db, cats, drive, folders, args.work / "cloud.json")
    elif args.action == "evict":
        result = evict(args.home, scan_db, cats, args.work / "cloud.json", args.work / "evicted.jsonl",
                       apply=args.apply, guard=guard)
    elif args.action == "publish":
        result = publish(cats, drive, remote, args.work)
    else:
        result = sample(cats, drive, args.work / "evicted.jsonl", args.work, n=args.n)
    guard()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
