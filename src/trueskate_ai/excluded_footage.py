"""The operator's own footage that is ruled out of every corpus.

The files stay on disk for the record, but nothing may label them, train on them or
plan replays from them. They are identified by content, so a renamed or copied file is
still recognised. Add a row here; every intake path checks this list. Rig recordings are
excluded separately, by ID (``idm/excluded_recordings.json``).
"""
from hashlib import file_digest
from pathlib import Path

EXCLUDED = {
    "474d398d68946df9cf0f3c139d5d9d7025e7ab6e20f5c0cc503ca99b78325486": dict(
        file="RPReplay_Final1692488183.mp4", bytes=3593953, date="2026-12-25",
        reason="in-game replay filmed from the side; live gameplay never shows this camera"),
}


def why_excluded(video=None, *, sha256=None):
    """The operator's reason, or None if the recording may be used."""
    if sha256 is None:
        # Only a file of exactly the right size is worth hashing.
        if Path(video).stat().st_size not in {row["bytes"] for row in EXCLUDED.values()}:
            return None
        with open(video, "rb") as handle:
            sha256 = file_digest(handle, "sha256").hexdigest()
    row = EXCLUDED.get(sha256)
    return row and row["reason"]
