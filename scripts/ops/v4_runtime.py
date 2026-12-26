"""Shared, bounded V4 rig bookings and durable operational records.

One controller chooses the phase. A collector and a Drive worker never own
the board simultaneously. A crashed owner leaves a marker for reconciliation.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

# Previously reviewed inactive board entries. No authorization is derived
# from the current board, old heartbeats, an expired booking or a clock.
REVIEWED_BOARD = (
    "197712d5fe138525d3d31a25adfeaf212ae92432a9f43242c345376071d60bb1",
    "727fa0df9e95669d0225927200b555052820e6d31ffaf99bce5651e1c19d8b52",
)
FLOOR = 50 * 2**30
STORAGE_RESERVE = 8 * 2**30


class Blocked(RuntimeError):
    """The phase must stop and retain the cause for the operator."""


def require(test, reason):
    if not test:
        raise Blocked(reason)


def utc():
    return datetime.now(UTC).isoformat()


def encode(data):
    return (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def regular(path):
    require(
        path.absolute() == path.resolve(strict=True)
        and stat.S_ISREG(path.lstat().st_mode),
        f"unsafe file {path.name}",
    )
    return path


def read(path, expected=None):
    def distinct(items):
        result = dict(items)
        require(len(items) == len(result), "duplicate control field")
        return result

    body = regular(path).read_bytes()
    require(expected is None or digest(body) == expected, f"changed {path.name}")
    data = json.loads(body, object_pairs_hook=distinct)
    encode(data)  # Reject nonfinite control values.
    return data


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path, data, *, previous=None):
    """Publish a complete file. Same bytes may replay. Replacements need a prior digest."""
    body = data if isinstance(data, bytes) else encode(data)
    if previous is None and os.path.lexists(path):
        require(regular(path).read_bytes() == body, f"conflicting receipt {path.name}")
        return digest(body)
    require(
        path.parent.resolve(strict=True) == path.parent.absolute(),
        "aliased output directory",
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        out.write(body)
        out.flush()
        os.fsync(out.fileno())
    try:
        if previous is None:
            os.link(tmp, path)
        else:
            require(sha(regular(path)) == previous, f"concurrent change to {path.name}")
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    sync_dir(path.parent)
    return digest(body)


def replace(path, data):
    return write(
        path, data, previous=sha(regular(path)) if os.path.lexists(path) else None
    )


@contextmanager
def locked(path, *, shared=False, existing=False):
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    if not existing:
        flags |= os.O_CREAT
    with os.fdopen(os.open(path, flags, 0o600), "r+b") as handle:
        fcntl.flock(
            handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB
        )
        require(
            os.path.samestat(regular(path).stat(), os.fstat(handle.fileno())),
            "lock changed",
        )
        yield handle


def append(path, row):
    with locked(path) as out:
        out.seek(0, os.SEEK_END)
        out.write(encode(row))
        out.flush()
        os.fsync(out.fileno())


def check_board(state, booking=None):
    require(not state.get("operator_hold"), "operator hold on rig board")
    pending = []
    schedule = []
    for item in state["requests"]:
        require(not item.get("operator_hold"), "operator hold on booking")
        if item["status"] == "scheduled":
            schedule.append(item)
        elif item["status"] not in (
            "done",
            "declined",
            "cancelled",
            "canceled",
            "expired",
            "blocked",
        ):
            pending.append(item)
    require(
        len(schedule) == 1
        and schedule[0].get("exclusive") is False
        and (digest(encode(schedule[0])), digest(encode(state.get("now"))))
        == REVIEWED_BOARD,
        "unreviewed schedule or rig advisory",
    )
    require(
        pending == ([] if booking is None else [booking]),
        "another booking or changed owner",
    )
    if booking is not None:
        require(
            booking["exclusive"] is True
            and booking["status"] == "running"
            and datetime.fromisoformat(booking["earliest"])
            <= datetime.now(UTC)
            < datetime.fromisoformat(booking["until"]),
            "expired or invalid booking",
        )


class Rig:
    def __init__(self, home=None):
        self.home = Path.home() if home is None else home
        self.runtime = self.home / "trueskate-ai-runtime"
        self.evidence = self.home / "trueskate-evidence"
        self.releases = self.home / "trueskate-ai-releases"
        self.board = self.home / "Desktop/RIG-BOARD.json"
        self.marker = self.runtime / "tmp/RIG-BUSY-curved-recording"
        self.stop = self.runtime / "tmp/STOP-v4"

    def free(self, reserve=0):
        available = shutil.disk_usage(self.evidence).free
        require(
            available >= FLOOR + reserve, "insufficient V4 scratch above 50 GiB floor"
        )
        return available

    def holds(self, holds):
        for path in (self.stop, self.runtime / "tmp/PAUSE-v4", *holds):
            require(not os.path.lexists(path), f"held by {path.name}")

    def idle(self, holds=()):
        self.holds(holds)
        require(not os.path.lexists(self.marker), "rig marker present")
        check_board(read(self.board))
        require(not os.path.lexists(self.marker), "rig acquired during inspection")


class Lease:
    """Explicitly release only after the worker and its children have joined."""

    def __init__(self, rig, directory, holds=()):
        self.rig = rig
        self.directory = directory
        self.holds = tuple(holds)
        self.owner_file = directory / "owner"
        self.released = directory / "released-marker"
        self.record = directory / "rig-lease.json"
        self.end = 0.0

    def acquire(self, name, purpose, minutes, token=None):
        require(
            type(minutes) is int and 1 <= minutes <= 480, "invalid booking duration"
        )
        self.rig.idle(self.holds)
        # The marker is a second link to owner and must be renamed back
        # on release. Refuse an incompatible mount before creating either file.
        require(
            self.directory.stat().st_dev == self.rig.marker.parent.stat().st_dev,
            "lease owner and rig marker must be on the same filesystem",
        )
        require(
            not any(
                os.path.lexists(p)
                for p in (self.record, self.owner_file, self.released)
            ),
            "previous lease exists in that folder",
        )
        earlier = sha(self.rig.board)
        data = read(self.rig.board, earlier)
        check_board(data)
        at = datetime.now(UTC)
        self.end = time.monotonic() + minutes * 60
        token = token or at.isoformat()
        require(
            not any(r.get("v4_token") == token for r in data["requests"]),
            "duplicate token",
        )
        row = {
            "who": name,
            "need": purpose,
            "earliest": at.isoformat(),
            "minutes": minutes,
            "exclusive": True,
            "until": (at + timedelta(minutes=minutes)).isoformat(),
            "status": "running",
            "v4_token": token,
        }
        data["requests"].append(row)
        check_board(data, row)
        self.row = row
        write(self.record, row)
        write(self.owner_file, (name + "\n").encode())
        self.signature = self.owner_file.stat()
        self.rig.holds(self.holds)
        os.link(self.owner_file, self.rig.marker)
        sync_dir(self.rig.marker.parent)
        write(self.rig.board, data, previous=earlier)
        self.guard()
        return row

    def _identity(self):
        require(
            read(self.record) == self.row and not os.path.lexists(self.released),
            "changed or released booking",
        )
        owner = regular(self.owner_file)
        marker = regular(self.rig.marker)
        require(
            os.path.samestat(marker.stat(), self.signature)
            and owner.samefile(marker)
            and owner.stat().st_nlink == 2
            and owner.read_bytes() == (self.row["who"] + "\n").encode(),
            "changed physical rig marker",
        )

    def guard(self):
        self._identity()
        check_board(read(self.rig.board), self.row)
        self.rig.holds(self.holds)
        require(time.monotonic() < self.end, "booking timed out")

    def release(self, note, *, completed_only=False):
        self._identity()
        previous = sha(self.rig.board)
        state = read(self.rig.board, previous)
        rows = [
            r for r in state["requests"] if r.get("v4_token") == self.row["v4_token"]
        ]
        require(
            len(rows) == 1
            and self.row["status"] == "running"
            and self.row["exclusive"] is True,
            "cannot release another booking",
        )
        row = rows[0]
        if encode(row) == encode(self.row):
            require(not completed_only, "storage worker has not completed its booking")
            row.update(status="done", done_at=utc(), done_note=note)
            self._identity()
            write(self.rig.board, state, previous=previous)
        else:
            # A crash can leave our completed row but the original marker.
            # Replay only the rename, preserving the first completion time.
            expected = dict(
                self.row, status="done", done_at=row.get("done_at"), done_note=note
            )
            require(encode(row) == encode(expected), "cannot release another booking")
            _release_time(row)
            check_board(state)
            self.rig.holds(self.holds)
            require(sha(regular(self.rig.board)) == previous, "changed rig board")
            sync_dir(self.rig.board.parent)
        self._identity()
        self.rig.marker.rename(self.released)
        sync_dir(self.rig.marker.parent)
        sync_dir(self.directory)
        return released(self.rig, self.directory, self.row["who"], self.row["v4_token"])


def released(rig, directory, owner, token):
    """Observe real release, including the original inode and exactly one completed row."""
    source = regular(directory / "owner")
    require(
        source.read_text().strip() == owner
        and source.stat().st_nlink == 2
        and source.samefile(regular(directory / "released-marker")),
        "missing released marker",
    )
    rig.idle()
    rows = [r for r in read(rig.board)["requests"] if r.get("v4_token") == token]
    require(
        len(rows) == 1
        and rows[0]["who"] == owner
        and rows[0]["exclusive"] is True
        and rows[0]["status"] == "done",
        "release row missing",
    )
    return _release_time(rows[0])


def _release_time(row):
    try:
        valid = (
            datetime.fromisoformat(row["earliest"])
            <= datetime.fromisoformat(row["done_at"])
            <= datetime.now(UTC)
        )
    except (KeyError, TypeError, ValueError):
        valid = False
    require(valid, "invalid release time")
    return row["done_at"]
