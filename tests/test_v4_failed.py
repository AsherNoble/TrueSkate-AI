"""An exhausted block remains failed across preservation, retries and new packets."""

import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_failed as failed
from v4_runtime import Blocked, digest, encode, read, write


def test_backup_includes_both_names_of_release_and_rejects_unexpected_links(tmp_path):
    root, run = tmp_path / "collector", tmp_path / "run"
    (root / "controller").mkdir(parents=True)
    run.mkdir()
    write(run / "state.json", {"status": "blocked"})
    owner = root / "controller/owner"
    owner.write_bytes(b"original")
    (owner.parent / "released-marker").hardlink_to(owner)
    path = tmp_path / "save.tar.gz"

    def save():
        with tarfile.open(path, "w:gz") as tar:
            tar.add(root, "collector")
            tar.add(run, "run")
        return failed.backup(path, "collector", "run")

    pin = digest(b"original")
    assert save()["collector"] == digest(
        encode({"controller/owner": pin, "controller/released-marker": pin})
    )
    (run / "alias").symlink_to(owner)
    with pytest.raises(Blocked, match="unexpected backup entry"):
        save()


@pytest.fixture
def rejection(tmp_path, monkeypatch):
    import supervise_recursive_bulk

    monkeypatch.setattr(
        supervise_recursive_bulk,
        "exact_cleanup",
        lambda f: {"kind": "exact-owned-export-clean"},
    )
    write(tmp_path / "native-clock.json", {"pts": [2, 3]})
    write(tmp_path / "native_pts.json", [0, 1])
    write(tmp_path / "native.mp4", b"original")
    events = [{"event": "start-intent"}, {"event": "start-confirmed"}] + [
        {
            "event": "dispatch-scene",
            "verified": False,
            "error": "visible deck differs from the supplied deck reference",
        }
        for _ in range(10)
    ]
    events.extend(
        [
            {"event": "verified-export"},
            {
                "event": "stopped",
                "error": "settled stock scene did not match before the motion dispatch deadline",
            },
        ]
    )
    for i, row in enumerate(events):
        row["host_s"] = i
    monkeypatch.setattr(failed, "events", lambda path: events)
    return events


def test_final_recording_is_never_an_admission(rejection, tmp_path):
    assert failed.rejected(tmp_path)["frames"] == 2
    rejection[3]["verified"] = True
    with pytest.raises(Blocked):
        failed.rejected(tmp_path)
    rejection[3]["verified"] = False
    rejection.insert(-2, {"event": "player-started"})
    with pytest.raises(Blocked):
        failed.rejected(tmp_path)


def test_no_close_on_pending_or_unconfirmed_alert(tmp_path):
    status = {
        "run": "a",
        "seq": 3,
        "closed": False,
        "cycle": "round4i",
        "next": None,
        "incident": {"sent": False, "id": "s"},
        "delivered": 1,
    }
    phone = SimpleNamespace(
        pending=lambda: None, state=lambda: {"status": "sent", "sequence": "s"}
    )
    seen = []

    def finish(*args):
        seen.append(args)
        status.update(seq=4, closed=True)

    watch = SimpleNamespace(
        call=lambda: status.copy(), run="a", report=finish, phone=phone
    )

    def close(apply=True):
        return failed.settle_monitor(watch, tmp_path, "round4i", tmp_path, apply)

    with pytest.raises(Blocked):
        close()
    status["incident"]["sent"] = True
    phone.pending = lambda: 100
    with pytest.raises(Blocked):
        close()
    phone.pending = lambda: None
    assert close(False) == 1 and not seen
    assert close() == close() == 1 and seen == [("finish", "done", "round4i")]
    assert read(tmp_path / "incident.json")["closed"] is False


def test_preservation_replays_after_lost_close_reply(tmp_path, monkeypatch):
    import v4_cycle
    import v4_release
    from v4_preflight import tree

    folder = tmp_path / "V4-RUN-r"
    phase = folder / "round4i"
    phase.mkdir(parents=True)
    root = tmp_path / "collector"
    cap = root / "captures"
    cap.mkdir(parents=True)
    for name in (
        "campaign.lock",
        "offline-label-worker.lock",
        "attachment-transition.lock",
        "PAUSE",
    ):
        write(cap / name, b"")
    rig = SimpleNamespace(evidence=tmp_path, idle=lambda holds: None)
    c = SimpleNamespace(
        root=root,
        holds=(folder / "STOP",),
        proof=tmp_path / "proof",
        control=tmp_path / "control",
        directory=phase,
    )
    monkeypatch.setattr(v4_cycle, "Cycle", lambda *a: c)
    monkeypatch.setattr(v4_cycle, "quiet", lambda *a: None)
    monkeypatch.setattr(
        v4_release,
        "campaign",
        lambda *a: {"run": "r", "cycles": [{"tranche": "round4i-20261214"}]},
    )
    write(folder / "state.json", {"status": "blocked"})
    backed = {p.name: digest(encode(tree(p))) for p in (root, folder)}
    monkeypatch.setattr(
        failed,
        "inspect_stop",
        lambda *a: ({"run": "r", "key": "k", "clips": 0}, {"attempts": 3}),
    )
    calls = []

    def monitor(*args):
        calls.append(args[-1])
        if args[-1]:
            if len(calls) == 2:
                raise ConnectionError
            write(folder / "failed-cycle/watch-closed.json", {"closed": True})
        return 1

    monkeypatch.setattr(failed, "settle_monitor", monitor)

    def settle(apply=True):
        return failed.preserve(rig, tmp_path, "k", object(), backed, apply)

    backed["collector"] = "wrong"
    with pytest.raises(Blocked):
        settle()
    backed["collector"] = digest(encode(tree(root)))
    assert settle(False)[0]["clips"] == 0 and root.exists()
    with pytest.raises(ConnectionError):
        settle()
    assert not root.exists() and (folder / "STOP").is_file()
    assert settle() == settle()
    assert calls == [False, True, True]
    assert read(folder / "state.json") == {"status": "blocked"}
    assert not (folder / "finished.json").exists()
    assert (folder / "failed-cycle/collector/captures/PAUSE").exists()


def test_rejected_scene_produces_specific_safe_incident(
    tmp_path, rejection, monkeypatch
):
    from v4_cycle import stop_reason
    from v4_phone import notice, REASONS
    from v4_runner import report_failure
    import v4_timing

    rid = "recursive-v2-3m155-100001"
    cap = tmp_path / "captures"
    (cap / rid).mkdir(parents=True)
    write(cap / rid / "events.jsonl", b"")
    book = {
        "manifest_sha256": write(
            tmp_path / "manifest.json", {"recordings": [{"id": rid}]}
        )
    }
    monkeypatch.setattr(v4_timing, "events", lambda path: rejection)
    why = stop_reason(cap, {"stage": "verify-stop"}, book)
    assert report_failure("capture", why) == "scene"

    def alert(detail):
        from v4_runtime import replace

        replace(
            tmp_path / "state.json",
            {
                "run": "r",
                "status": "blocked",
                "incident": "scene",
                "incident_detail": detail,
            },
        )
        return notice(tmp_path, "r", "scene")

    assert "deck" in alert(why)
    assert alert("private error") == REASONS["scene"]
    rejection[-1]["error"] = "helper did not become the foreground app"
    assert "foreground" in alert(stop_reason(cap, {"stage": "verify-stop"}, book))
    assert notice(tmp_path, "different", "scene") == REASONS["scene"]
