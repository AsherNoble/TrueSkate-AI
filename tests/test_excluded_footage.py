import hashlib

from trueskate_ai import excluded_footage as footage


def test_a_renamed_copy_is_recognised_and_other_footage_is_not(tmp_path, monkeypatch):
    movie, other = tmp_path / "renamed copy.mp4", tmp_path / "other.mp4"
    movie.write_bytes(b"side camera")
    other.write_bytes(b"live camera")  # the same size, so only its content tells them apart
    digest = hashlib.sha256(b"side camera").hexdigest()
    monkeypatch.setattr(footage, "EXCLUDED", {digest: dict(bytes=11, reason="side")})
    assert footage.why_excluded(movie) == "side" == footage.why_excluded(sha256=digest)
    assert footage.why_excluded(other) is None and footage.why_excluded(sha256="") is None


def test_every_row_is_complete():
    for digest, row in footage.EXCLUDED.items():
        assert len(digest) == 64 and row["bytes"] > 0 and row["reason"] and row["file"] and row["date"]
