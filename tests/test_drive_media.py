import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import drive_media as dm  # noqa: E402

BASE = "drive:Archive/idm"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeRclone:
    """Maps drive:<path> onto a local folder; copyto honours --immutable."""

    def __init__(self, root: Path):
        self.root = root
        self.calls = []

    def local(self, remote):
        return self.root / remote.split(":", 1)[1]

    def run(self, *args, missing_ok=False):
        self.calls.append(args)
        if args[0] == "lsjson":
            top = self.local(args[1])
            if not top.exists():
                return None if missing_ok else b"[]"
            rows = [dict(Path=p.relative_to(top).as_posix(), Size=p.stat().st_size, IsDir=False,
                         Hashes=dict(sha256=sha(p.read_bytes())))
                    for p in sorted(top.rglob("*")) if p.is_file()]
            return json.dumps(rows).encode()
        if args[0] == "copyto":
            src, dst = args[1], args[2]
            if ":" in src and not src.startswith("/"):
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.local(src), dst)
            else:
                target = self.local(dst)
                if target.exists() and "--immutable" in args and target.read_bytes() != Path(src).read_bytes():
                    raise RuntimeError("immutable")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
            return b""
        raise AssertionError(args)


def write(path: Path, data: bytes, age=7 * 3600):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    old = time.time() - age
    os.utime(path, (old, old))
    return path


@pytest.fixture
def rig(tmp_path):
    home = tmp_path / "home"
    work = tmp_path / "work"
    work.mkdir()
    fake = FakeRclone(tmp_path / "cloud")
    return home, work, fake


def old_catalog(path: Path, files, objects):
    db = sqlite3.connect(path)
    db.executescript("CREATE TABLE files(path TEXT PRIMARY KEY, bytes INTEGER NOT NULL, sha TEXT NOT NULL);"
                     "CREATE TABLE objects(sha TEXT PRIMARY KEY, remote TEXT NOT NULL, member TEXT);")
    db.executemany("INSERT INTO files VALUES(?,?,?)", files)
    db.executemany("INSERT INTO objects VALUES(?,?,?)", objects)
    db.commit(); db.close()
    return path


def test_inventory_selects_only_old_media_outside_keep_and_software(rig):
    home, _, _ = rig
    write(home / "ev/A/native.mp4", b"movie")
    write(home / "ev/A/frames.npy", b"frames")
    write(home / "ev/A/labels.json", b"{}")
    write(home / "ev/A/keep.png", b"kept")
    write(home / "ev/A/deps/lib/site-packages/x/test.npz", b"pkg")
    write(home / "ev/A/Chrome.app/icon.png", b"app")
    write(home / "ev/A/fresh.mov", b"new", age=60)
    write(home / "ev/A/empty.png", b"")
    os.symlink(home / "ev/A/native.mp4", home / "ev/A/link.mp4")
    found = [rel for rel, _ in dm.inventory(home, ["ev"], keep={"ev/A/keep.png"})]
    assert found == ["ev/A/frames.npy", "ev/A/native.mp4"]


def test_scan_hashes_and_rescans_only_changed_files(rig):
    home, work, _ = rig
    write(home / "ev/a.mp4", b"one")
    db = dm.open_scan(work / "scan.sqlite")
    assert dm.scan(home, ["ev"], db)["hashed"] == 1
    assert dm.scan(home, ["ev"], db)["hashed"] == 0
    write(home / "ev/a.mp4", b"two!", age=8 * 3600)
    assert dm.scan(home, ["ev"], db)["hashed"] == 1
    assert db.execute("SELECT sha FROM scan").fetchone()[0] == sha(b"two!")
    # Adding a path to the keep list later removes it from the deletion candidates.
    write(home / "ev/b.png", b"shot")
    assert dm.scan(home, ["ev"], db)["files"] == 2
    again = dm.scan(home, ["ev"], db, keep=["ev/b.png"])
    assert again["dropped"] == 1 and again["files"] == 1
    assert [r[0] for r in db.execute("SELECT path FROM scan")] == ["ev/a.mp4"]


def run_all(home, work, fake, catalogs=(), pins=()):
    db = dm.open_scan(work / "scan.sqlite")
    dm.scan(home, ["ev"], db)
    cats = dm.Catalogs(list(catalogs), work / "catalog.sqlite")
    with cats.new:
        cats.new.executemany("INSERT OR IGNORE INTO pins VALUES(?,?,?)", pins)
    drive = dm.Drive(fake)
    return db, cats, drive


def test_upload_then_evict_removes_files_and_records_paths(rig):
    home, work, fake = rig
    write(home / "ev/A/big.mp4", b"x" * 100)
    write(home / "ev/A/s1.png", b"a")
    write(home / "ev/B/s2.png", b"b")
    write(home / "ev/B/copy-of-s1.png", b"a")  # duplicate content, one object
    db, cats, drive = run_all(home, work, fake)
    remote = BASE + "/source-files/run"
    up = dm.upload(home, db, cats, drive, remote, work)
    assert up["uploaded_contents"] == 3
    dry_cloud = dm.cloud(db, cats, drive, [BASE + "/source-files"], work / "cloud.json")
    assert dry_cloud["problems"] == [] and dry_cloud["objects_verified"] >= 1
    dry = dm.evict(home, db, cats, work / "cloud.json", work / "evicted.jsonl")
    assert dry["files"] == 4 and (home / "ev/A/big.mp4").exists()
    done = dm.evict(home, db, cats, work / "cloud.json", work / "evicted.jsonl", apply=True)
    assert done["files"] == 4 and not list(home.rglob("*.png")) and not (home / "ev/A/big.mp4").exists()
    paths = {r[0] for r in cats.new.execute("SELECT path FROM files")}
    assert paths == {"ev/A/big.mp4", "ev/A/s1.png", "ev/B/s2.png", "ev/B/copy-of-s1.png"}
    check = dm.sample(cats, drive, work / "evicted.jsonl", work, n=4, seed=1)
    assert check["all_ok"] and check["checked"] == 4


def test_old_catalogue_avoids_upload_and_pins_zip_objects(rig, tmp_path):
    home, work, fake = rig
    write(home / "ev/A/native.mp4", b"movie")
    # Drive already holds it inside a recording ZIP, verified earlier.
    zip_remote = BASE + "/recordings/r1/x/packs/media.zip"
    z = fake.local(zip_remote); z.parent.mkdir(parents=True)
    with zipfile.ZipFile(z, "w") as out:
        out.writestr("old/path/native.mp4", b"movie")
    cat = old_catalog(tmp_path / "old.sqlite", [("old/path/native.mp4", 5, sha(b"movie"))],
                      [(sha(b"movie"), zip_remote, "old/path/native.mp4")])
    db, cats, drive = run_all(home, work, fake, [cat])
    assert dm.upload(home, db, cats, drive, BASE + "/source-files/run", work)["uploaded_contents"] == 0
    # Without a pinned SHA-256 for the ZIP, deletion is not allowed.
    assert dm.cloud(db, cats, drive, [BASE + "/recordings"], work / "cloud.json")["problems"][0]["problem"] == "no pinned SHA-256"
    assert dm.evict(home, db, cats, work / "cloud.json", work / "e.jsonl", apply=True)["files"] == 0
    with cats.new:
        cats.new.execute("INSERT INTO pins VALUES(?,?,?)", (zip_remote, z.stat().st_size, sha(z.read_bytes())))
    assert dm.cloud(db, cats, drive, [BASE + "/recordings"], work / "cloud.json")["problems"] == []
    assert dm.evict(home, db, cats, work / "cloud.json", work / "e.jsonl", apply=True)["files"] == 1
    assert dm.sample(cats, drive, work / "e.jsonl", work, n=1)["all_ok"]
    # The published restore catalogue names the old ZIP, so it alone restores the path.
    pub = dm.publish(cats, drive, BASE + "/source-files/run", work)
    assert pub["files"] == 1 and fake.local(pub["catalog"]).read_bytes() == (work / "restore.sqlite").read_bytes()
    restore = sqlite3.connect(work / "restore.sqlite")
    assert restore.execute("SELECT remote, member FROM objects").fetchall() == [(zip_remote, "old/path/native.mp4")]
    assert restore.execute("SELECT count(*) FROM pins").fetchone() == (1,)


def test_changed_or_missing_drive_object_blocks_deletion(rig, tmp_path):
    home, work, fake = rig
    write(home / "ev/a.mp4", b"movie")
    blob = BASE + "/source-files/old/blobs/" + sha(b"movie")
    cat = old_catalog(tmp_path / "old.sqlite", [], [(sha(b"movie"), blob, None)])
    db, cats, drive = run_all(home, work, fake, [cat])
    assert dm.cloud(db, cats, drive, [BASE + "/source-files"], work / "c.json")["problems"][0]["problem"] == "missing"
    p = fake.local(blob); p.parent.mkdir(parents=True); p.write_bytes(b"corrupt")
    assert dm.cloud(db, cats, drive, [BASE + "/source-files"], work / "c.json")["problems"][0]["problem"] == "SHA-256 differs"
    assert dm.evict(home, db, cats, work / "c.json", work / "e.jsonl", apply=True)["files"] == 0
    assert (home / "ev/a.mp4").exists()


def test_file_changed_after_scan_is_kept(rig):
    home, work, fake = rig
    write(home / "ev/a.mp4", b"movie")
    db, cats, drive = run_all(home, work, fake)
    dm.upload(home, db, cats, drive, BASE + "/source-files/run", work)
    dm.cloud(db, cats, drive, [BASE + "/source-files"], work / "c.json")
    write(home / "ev/a.mp4", b"edited", age=9 * 3600)
    result = dm.evict(home, db, cats, work / "c.json", work / "e.jsonl", apply=True)
    assert result["files"] == 0 and result["kept"] == {"changed since scan": 1}
    assert (home / "ev/a.mp4").read_bytes() == b"edited"


def test_stale_drive_check_is_refused(rig):
    home, work, fake = rig
    write(home / "ev/a.mp4", b"movie")
    db, cats, _ = run_all(home, work, fake)
    (work / "c.json").write_text(json.dumps(dict(as_of="2026-01-01T00:00:00+00:00", verified=[])))
    with pytest.raises(ValueError, match="too old"):
        dm.evict(home, db, cats, work / "c.json", work / "e.jsonl")


def test_upload_refuses_source_changed_since_scan(rig):
    home, work, fake = rig
    write(home / "ev/a.mp4", b"movie")
    db, cats, drive = run_all(home, work, fake)
    write(home / "ev/a.mp4", b"other", age=9 * 3600)
    with pytest.raises(ValueError, match="changed since scan"):
        dm.upload(home, db, cats, drive, BASE + "/source-files/run", work)
    assert cats.new.execute("SELECT COUNT(*) FROM objects").fetchone()[0] == 0


def test_pins_from_saved_listing():
    rows = [dict(Path="a/x.zip", Size=3, IsDir=False, Hashes=dict(sha256="a" * 64)),
            dict(Path="a", Size=0, IsDir=True), dict(Path="b", Size=1, IsDir=False, Hashes={})]
    assert dm.pins_from_listing(rows, BASE + "/recordings/") == {BASE + "/recordings/a/x.zip": (3, "a" * 64)}


def test_keep_entries_cover_folders_and_must_match_something(rig):
    home, _, _ = rig
    write(home / "ev/A/one.mp4", b"1"); write(home / "ev/A/sub/two.mp4", b"2"); write(home / "ev/B/three.mp4", b"3")
    def left(*keep):
        return [rel for rel, _ in dm.inventory(home, ["ev"], keep=keep)]
    assert left("ev/A") == left("./ev/A/\r") == left(str(home / "ev/A")) == ["ev/B/three.mp4"]
    assert left("ev/A/one.mp4") == ["ev/A/sub/two.mp4", "ev/B/three.mp4"]
    for wrong in ("A/one.mp4", "ev/missing.mp4", "../outside", "."):
        with pytest.raises(ValueError, match="keep entry"):
            left(wrong)


def test_a_new_listing_cannot_replace_an_older_verified_pin(tmp_path):
    first = dm.Catalogs([], tmp_path / "first.sqlite")
    with first.new:
        first.new.execute("INSERT INTO pins VALUES('drive:a.zip',3,'verified')")
    second = dm.Catalogs([tmp_path / "first.sqlite"], tmp_path / "second.sqlite")
    with second.new:
        second.new.executemany("INSERT INTO pins VALUES(?,?,?)",
                               [("drive:a.zip", 3, "changed"), ("drive:b.zip", 4, "new")])
    assert second.pins() == {"drive:a.zip": (3, "verified"), "drive:b.zip": (4, "new")}
