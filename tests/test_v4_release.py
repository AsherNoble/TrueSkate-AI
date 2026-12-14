"""Synthetic launch packets. No rig access or corpus inputs."""

import io
import os
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt
from test_v4_handback import batch
from trueskate_ai.collection import skateboards
from v4_release import campaign, install
from v4_schedule import NJ, history, route

# Imported fixtures must remain visible to pytest.
__all__ = ["batch"]


def archive(root, name="scripts/ops/ok.py", link=False):
    path = root / "release.tar.gz"
    with tarfile.open(path, "w:gz") as out:
        entry = tarfile.TarInfo(name)
        if link:
            entry.type = tarfile.SYMTYPE
            entry.linkname = "bad"
        else:
            entry.size = 5
        out.addfile(entry, io.BytesIO(b"hello"))
    return path


@pytest.mark.parametrize(
    "name,link",
    [
        ("scripts/ops/../bad", False),
        ("src/bad", True),
        ("src/not/./canonical", False),
        ("/tmp/bad", False),
        ("unrelated/file", False),
        ("scripts/ops/x", True),
    ],
)
def test_unsafe_release(tmp_path, name, link):
    path = archive(tmp_path, name, link)
    with pytest.raises(rt.Blocked):
        install(path, rt.sha(path), tmp_path / "release")


@pytest.fixture
def packet(tmp_path):
    root = tmp_path.resolve()
    os.chmod(root, 0o700)
    path = archive(root)
    target = root / "release"
    files = install(path, rt.sha(path), target)
    assert files == install(path, rt.sha(path), target)
    (root / "inputs").mkdir()
    key = rt.write(root / "inputs" / "fixture.json", {})
    body = {
        "schema": "v4-rig-1",
        "run": "a" * 32,
        "commit": "0" * 40,
        "profile": "round4",
        "reclamation": "retain",
        "hours": 12,
        "cycles": [{"tranche": "round4b-20261214", "limit": 146}],
        "prior": [{}],
        "files": files,
        "archive_sha256": rt.sha(path),
        "indexes": {"fixture.json": key},
    }
    return root, body


@pytest.mark.parametrize(
    "name",
    [
        "release.tar.gz",
        "release/scripts/ops/ok.py",
        "inputs/fixture.json",
        "release/scripts/ops/unexpected.py",
        "campaign.json",
    ],
)
def test_changed_input_or_executable_refused(packet, name):
    root, body = packet
    key = rt.write(root / "campaign.json", body)
    assert campaign(root, key) == body
    (root / name).write_bytes(b"changed")
    with pytest.raises(rt.Blocked):
        campaign(root, key)


@pytest.mark.parametrize(
    "hours,limit,tag",
    [
        (25, 146, "b"),
        (0, 146, "b"),
        (12, True, "b"),
        (12, 146, "c"),
        (12, 1501, "b"),
        (12, 146, "a"),
    ],
)
def test_no_unbounded_repeated_or_skipped_tranche(packet, hours, limit, tag):
    root, body = packet
    body.update(
        hours=hours, cycles=[{"tranche": f"round4{tag}-20261214", "limit": limit}]
    )
    key = rt.write(root / "campaign.json", body)
    with pytest.raises(rt.Blocked):
        campaign(root, key)


@pytest.mark.parametrize("value", [True, False, 1, "yes", None])
@pytest.mark.parametrize("flag", ["fixed_storage", "exclude_h_pause"])
def test_new_pricing_requires_an_explicit_true_flag(packet, value, flag):
    root, body = packet
    body[flag] = value
    key = rt.write(root / "campaign.json", body)
    if value is True:
        assert campaign(root, key) == body
    else:
        with pytest.raises(rt.Blocked, match="envelope"):
            campaign(root, key)


def test_partial_closure_reserves_withheld_and_admitted_ids(tmp_path, batch):
    result, gate, *_ = batch

    def record(letter):
        from copy import deepcopy

        slug = f"round4{letter}-20261214"
        root = tmp_path / ("M1-RECURSIVE-" + slug.upper())
        closed = deepcopy(result)
        closed["handoff"].update(
            manifest=str(root / "manifest.json"), capture=str(root / "captures")
        )
        return {
            "collector": closed,
            "storage": dict(gate, tranche=slug),
            "tranche": slug,
        }

    first = record("a")
    assert history([first], tmp_path)[1] == {"one", "two"}
    with pytest.raises(rt.Blocked):
        history([first, record("b")], tmp_path)
    with pytest.raises(rt.Blocked):
        history([first, record("c")], tmp_path)


def test_new_jersey_route_preserves_clips_order_and_reservations(monkeypatch):
    before = skateboards.ROUND4_NEW_PARKS[-2]
    monkeypatch.setattr(skateboards, "PARKS", (before, NJ))

    def make(rows):
        quotas = [{"park": p, "skateboard": s, "clips": c} for p, s, c in rows]
        return {
            "quotas": quotas,
            "recordings": [dict(q, id=i) for i, q in enumerate(quotas)],
        }

    original = make([(before, 1, 73), (before, 4, 146), (NJ, 0, 145), (NJ, 3, 74)])
    changed = route(original, [])
    assert [r["skateboard"] for r in changed["quotas"]] == [1, 2, 2, 4]
    assert [r["skateboard"] for r in original["quotas"]] == [1, 4, 0, 3]
    assert [(r["id"], r["clips"]) for r in changed["recordings"]] == [
        (0, 73),
        (1, 146),
        (2, 145),
        (3, 74),
    ]
    for choices in (
        [(NJ, 0, 146)],
        [(before, 0, 73), (NJ, 0, 73), (NJ, 1, 73), (NJ, 2, 73)],
        [(before, 5, 146), (NJ, 0, 146)],
    ):
        with pytest.raises(ValueError):
            route(make(choices), [])
