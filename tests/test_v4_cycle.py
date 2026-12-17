"""Exercise archive binding and the clock without a phone, GUI or Drive account."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_cycle as vc
import v4_runtime as rt
from test_v4_handback import batch
from test_v4_runtime import rig
from v4_eta import forecast, observation, score
from v4_storage import transient_upload

# Imported fixtures must remain visible to pytest.
__all__ = ["batch", "rig"]

START = "2026-12-14T00:00:00+00:00"
END = "2026-12-14T01:00:00+00:00"


def test_full_elapsed_counts_recovery_and_only_sealed_clips(batch):
    result, gate, *_ = batch
    record = {
        "tranche": "b",
        "started": START,
        "collector": dict(result, token="2026-12-14T00:58:00+00:00"),
        "storage": dict(gate, released_at=END),
    }
    row = observation(record)
    assert row["seconds"] == 3600 and row["clips"] == 73 and row["trainable"] == 72
    assert row["recordings"] == 1 and row["reserved"] == 2
    estimate = forecast([row], [146], total=1000, now=START, deadline=END)
    assert estimate["at_risk"] and estimate["campaign"]["seconds"] == 7200
    assert estimate["target"]["seconds"] == round(927 * 3600 / 73, 1)
    partial = forecast([row], [146], total=1000, now=END, opened=START)
    assert partial["campaign"]["seconds"] == 3600
    overdue = forecast([row], [73], total=1000, now=END, opened=START)
    assert overdue["over_initial_estimate"] and overdue["over_observed_range"]
    assert overdue["campaign"] is overdue["target"] is None
    paused = forecast([row], [73], total=1000, now=END, opened=START, blocked="held")
    assert paused["target"] is paused["campaign"] is None
    actual = score(estimate, row)
    assert actual["error_fraction"] == 1 and not actual["full_quota"]
    record["storage"]["rig_released"] = False
    with pytest.raises(ValueError):
        observation(record)


def test_rate_preserves_a_long_recovery_and_is_repeatable():
    rows = [
        {"seconds": t, "clips": 73, "trainable": 73} for t in (3600, 3600, 3600, 18000)
    ]
    data = forecast(rows, [146], total=438, now=END)
    assert data == forecast(rows, [146], total=438, now=END)
    assert data["clips_per_hour"] == 36.5
    low, mid, high = data["campaign"]["rate_scenarios_hours"]
    assert low < high and low <= mid <= high
    assert forecast(rows, [], total=292, now=END)["target"] is None


DNS = (
    "rclone lsjson failed (exit 1): 2026/12/16 10:03:02 CRITICAL: Failed to create file system for "
    '"remote:archive/recordings/round4o-20261216/recursive-3m155-70384": couldn\'t find root directory ID: '
    'Get "https://www.googleapis.com/drive/v3/files/root?alt=json": dial tcp: lookup www.googleapis.com: no such host\n'
)


@pytest.mark.parametrize(
    "message,ok",
    [
        ("rclone copyto failed (exit 5): transport reset", True),
        ("rclone lsjson exceeded its wall-clock limit", True),
        ("rclone copyto failed (exit 3): missing", False),
        ("metadata changed and rclone copyto failed (exit 5): transport reset", False),
        ("identity differs", False),
        ("duplicate remote", False),
        ("permission denied", False),
        (DNS, True),
        (DNS.replace("no such host", "i/o timeout").replace("lookup www.googleapis.com", "lookup www.googleapis.com on [::1]:53"), True),
        (DNS.replace("lookup www.googleapis.com: no such host", "dial tcp [2001:db8::1]:443: connect: no route to host").replace("dial tcp: dial tcp", "dial tcp"), True),
        (DNS.replace("exit 1", "exit 3"), False),
        (DNS.replace("CRITICAL: Failed to create file system", "ERROR : object: Failed to copy"), False),
        (DNS.replace("no such host", "permission denied"), False),
        (DNS + "2026/12/16 10:03:03 ERROR : quota exceeded\n", False),
    ],
)
def test_strict_transport_retry_only(message, ok):
    assert transient_upload(message) is ok


def rclone_failed(stderr):
    """drive_archive's own message: the last STDERR_TAIL characters of rclone's stderr."""
    from v4_storage import STDERR_TAIL

    return f"rclone lsjson failed (exit 1): {stderr[-STDERR_TAIL:]}"


STDERR = DNS.removeprefix("rclone lsjson failed (exit 1): ")
LONG = STDERR.replace("recursive-3m155-70384", "recursive-3m155-70384/" + "x" * 240).replace(
    "root?alt=json", "root?alt=json&fields=id&prettyPrint=false&supportsAllDrives=true")
RETRY = ("2026/12/16 10:03:01 ERROR : : error reading source root directory: Get "
         '"https://www.googleapis.com/drive/v3/files": dial tcp: lookup www.googleapis.com: no such host\n')


@pytest.mark.parametrize(
    "stderr,ok",
    [
        (RETRY + STDERR, True),  # earlier retry lines, all failing to dial
        (LONG, True),  # one fatal line longer than the kept tail
        (RETRY * 3 + LONG, True),  # the cut first line is an earlier retry line
        (RETRY + STDERR.replace("no such host", "i/o timeout"), True),
        (RETRY.replace("no such host", "permission denied") + STDERR, False),
        (STDERR + RETRY, False),  # the last line is not the fatal one
        ("2026/12/16 10:03:01 ERROR : quota exceeded\n" + STDERR, False),
        (("y" * 600) + ": dial tcp: lookup www.googleapis.com: no such host\n", False),
        (LONG.replace("couldn't find root directory ID", "something else"), False),
    ],
)
def test_unreached_drive_survives_the_cut_stderr_tail(stderr, ok):
    """drive_archive keeps the last 500 characters of rclone's stderr, which can
    cut the fatal line's start or hold earlier retry lines."""
    assert len(LONG) > 500 and transient_upload(rclone_failed(STDERR)) is True
    assert transient_upload(rclone_failed(stderr)) is ok


def test_stderr_tail_matches_drive_archive():
    from pathlib import Path

    from v4_storage import STDERR_TAIL

    source = Path(__file__).parents[1] / "src/trueskate_ai/data/drive_archive.py"
    assert f"errors='replace')[-{STDERR_TAIL}:]" in source.read_text()


@pytest.fixture
def cycle(rig):
    pkg = rig.releases / "campaign"
    pkg.mkdir(mode=0o700, parents=True)
    spec = {
        "run": "0" * 32,
        "commit": "e" * 40,
        "cycles": [{"tranche": "round4i-20261214", "limit": 146}],
        "reclamation": "reclaim",
        "archive_sha256": "f" * 64,
        "files": {"src/test": "d" * 64},
    }
    rt.write(pkg / "campaign.json", spec)
    directory = rig.evidence / "run/round4i"
    directory.mkdir(parents=True)
    c = vc.Cycle(rig, pkg, spec, 0, directory)
    c.own(c.root)
    c.desk.mkdir()
    c.capture.mkdir()
    return c


def test_gui_command_and_storage_are_separate_and_pinned(cycle):
    command = cycle.gui_command()
    assert command[:3] == ["/usr/bin/open", "-W", "-n"] and command[-1].endswith(
        "/release/scripts/ops/v4_device/collect.py"
    )
    assert (
        "TRUESKATE_PARK_PROFILE=round4" in command
        and "TRUESKATE_NATIVE_DECODE_THREADS=2" in command
        and "TRUESKATE_V4_EARLY_PHASE_CHECK=1" in command
    )
    assert not any("DRIVE_" in key for key in command)
    check, env = cycle.storage_command("proof", "copy")
    assert (
        check[-1] == "copy"
        and "PYTHONPATH" not in env
        and "TRUESKATE_DRIVE_MEASURE_SAMPLE" in env
        and "TRUESKATE_V4_EARLY_PHASE_CHECK" not in env
    )
    check, env = cycle.storage_command("proof", "verify")
    assert check[-1] == "reclaim" and "--durable-auth-confirmed" in check
    assert "-IBu" in check


def test_cannot_reuse_another_campaign_or_another_date(cycle):
    cycle.free_paths(fresh=False)
    with pytest.raises(rt.Blocked):
        cycle.free_paths(fresh=True)
    (cycle.root.parent / "M1-RECURSIVE-ROUND4I-20261213").mkdir()
    with pytest.raises((rt.Blocked, FileNotFoundError)):
        cycle.free_paths(fresh=False)
    rt.replace(cycle.root / "v4-owner.json", {})
    with pytest.raises(rt.Blocked):
        cycle.own(cycle.root)


def test_no_repeated_dispatch_and_no_foreign_release(cycle):
    import time

    lease, pin = cycle.acquire({"owner": cycle.owner}, time.time() + 3600)
    cycle.supervise(lease, pin)
    with pytest.raises(rt.Blocked):
        cycle.stage([])
    with pytest.raises(rt.Blocked):
        cycle.release_collector("other")
    assert cycle.rig.marker.exists()
    token = lease.row["v4_token"]
    done = cycle.release_collector(token)
    assert cycle.release_collector(token) == done


@pytest.mark.parametrize(
    "stage,error,code",
    [
        ("bind", "RuntimeError('insufficient room for a complete take')", "disk"),
        ("preflight", "RuntimeError('insufficient room for a complete take')", "capture"),
        ("bind", "RuntimeError('insufficient room for a complete take: private')", "capture"),
    ],
)
def test_only_exact_bind_space_refusal_reports_disk(cycle, monkeypatch, stage, error, code):
    import time
    from v4_runner import report_failure

    monkeypatch.setattr(vc, "quiet", lambda root: None)
    lease, _ = cycle.acquire(
        {"owner": cycle.owner, "release_commit": cycle.spec["commit"]},
        time.time() + 3600,
    )
    token = lease.row["v4_token"]
    status = {"status": "blocked", "stage": stage}
    rt.write(cycle.desk / "gui-started.json", {"token": token})
    rt.write(cycle.desk / "status.json", status)
    rt.write(
        cycle.desk / "result.json",
        dict(
            token=token,
            safe_to_release=True,
            status=status,
            error=error,
            handoff=None,
            collector_release_commit=cycle.spec["commit"],
        ),
    )
    (cycle.capture / "PAUSE").touch()
    with pytest.raises(RuntimeError) as stopped:
        cycle.collector_result()
    assert report_failure("capture", str(stopped.value)) == code
    assert "private" not in str(stopped.value)
    assert not cycle.rig.marker.exists()
    assert not (cycle.directory / "collector-result.json").exists()
    with pytest.raises(rt.Blocked, match="never re-dispatch"):
        cycle.stage([])


def test_restore_or_missing_stopped_worker_cannot_release(cycle, monkeypatch):
    import time

    monkeypatch.setattr(vc, "quiet", lambda root: None)
    lease, _pin = cycle.acquire(
        {"owner": cycle.owner, "release_commit": cycle.spec["commit"]},
        time.time() + 3600,
    )
    token = lease.row["v4_token"]
    rt.write(cycle.desk / "gui-started.json", {"token": token})
    status = {"stage": "collect", "restoration": {}}
    result = {
        "token": token,
        "safe_to_release": True,
        "status": status,
        "handoff": None,
        "collector_release_commit": cycle.spec["commit"],
    }
    rt.write(cycle.desk / "result.json", result)
    rt.write(cycle.desk / "status.json", status)
    (cycle.capture / "PAUSE").touch()
    with pytest.raises(FileNotFoundError):
        cycle.collector_result()
    assert cycle.rig.marker.exists()
    batch = cycle.root / "batch-01"
    batch.mkdir()
    rt.write(batch / "restore.json", {"restored": True})
    rt.write(
        batch / "restore-clock.json", {"status": "passed", "received": 8, "armed": True}
    )
    with pytest.raises(ValueError):
        cycle.collector_result()
    assert cycle.rig.marker.exists()


def test_temporary_runner_is_proved_before_staging_and_bound_into_the_booking(cycle, monkeypatch):
    import v4_guard_stop
    import v4_identity_play as play
    import v4_preflight
    import v4_services

    c = cycle
    c.root.rename(c.rig.evidence / "unused")
    prior = c.rig.evidence / "prior/closed/handoff.json"
    image = prior.parent.parent / vc.IMAGE
    image.parent.mkdir(parents=True)
    prior.parent.mkdir(exist_ok=True)
    rt.write(c.directory.parent / "started.json", {"deadline": END})
    rt.write(c.package / "release.tar.gz", b"archive")
    c.spec.update(
        archive_sha256=rt.digest(b"archive"), teachers={}, parks={}, rolling_pair=True,
        selector_qualification_sha256="a" * 64, identity={"ticket": "0" * 12},
    )
    manifest = {"quotas": [{"clips": 73}]}
    monkeypatch.setattr(vc, "IMAGE_SHA", rt.write(image, b"image"))
    monkeypatch.setattr(v4_services, "ready", lambda *args: True)
    monkeypatch.setattr(c, "preflight", lambda prior: (manifest, {}, {"rid": "pin"}, ["rid"]))
    monkeypatch.setattr(vc, "install", lambda *args: c.spec["files"])
    monkeypatch.setattr(vc, "sealed", lambda row: prior)
    monkeypatch.setattr(vc, "materialize", lambda *args: "manifest")
    monkeypatch.setattr(v4_guard_stop, "active", lambda cycle: None)
    monkeypatch.setattr(v4_preflight, "withheld_ids", lambda spec: ())
    row = dict(tranche="round4h", collector={}, storage={})

    def absent(rig, spec):
        assert rig is c.rig and spec is c.spec
        raise rt.Blocked("temporary XR2 runner not installed")

    monkeypatch.setattr(play, "installed", absent)
    with pytest.raises(rt.Blocked, match="not installed"):
        c.stage([row])
    assert not c.root.exists()
    monkeypatch.setattr(play, "installed", lambda rig, spec: {})
    book = c.stage([row])
    assert book["identity_check"] is True and book["rolling_pair"] is True


def test_controller_needs_the_temporary_runner_before_opening_a_run(cycle, monkeypatch):
    from datetime import UTC, datetime

    import v4_identity_play as play
    from v4_runner import Runner

    r = object.__new__(Runner)
    r.folder, r.rig, r.key = cycle.rig.evidence / "V4-RUN-x", cycle.rig, "k"
    r.spec = {"run": "x", "identity": {}}
    monkeypatch.setattr(r, "launch_time", lambda: datetime.now(UTC))

    def check(rig, spec):
        raise rt.Blocked("absent")

    monkeypatch.setattr(play, "installed", check)
    with pytest.raises(rt.Blocked, match="absent"):
        r.run()
    assert not r.folder.exists()


def test_launch_reserves_room_for_the_first_three_attempts(cycle, monkeypatch):
    from v4_capture_space import SCRATCH, TAKE

    first = rt.STORAGE_RESERVE + SCRATCH + TAKE
    assert [vc.start_reserve(n) for n in (1, 2, 3, 6)] == [
        first, first + TAKE + 640 * 2**20, *[first + 2 * (TAKE + 640 * 2**20)] * 2
    ]
    # The December 15 pilot began with 66.1 GiB and could try only one of three.
    monkeypatch.setattr(rt.shutil, "disk_usage", lambda path: type("U", (), {"free": int(66.1 * 2**30)}))
    cycle.rig.free(vc.start_reserve(1))
    with pytest.raises(rt.Blocked, match="scratch"):
        cycle.rig.free(vc.start_reserve(3))


def test_last_cycle_leaves_time_to_close_before_the_deadline(cycle):
    """Run d4115eeb's last cycle met its deadline mid-copy: closing took 36 min
    after the physical cutoff, which left only 10. The cutoff now leaves 45."""
    import time

    assert vc.CLOSE_RESERVE_S >= 36 * 60
    with pytest.raises(rt.Blocked, match="time too short"):
        cycle.acquire({"owner": cycle.owner}, time.time() + vc.CLOSE_RESERVE_S + vc.MIN_PHYSICAL_S - 60)
    deadline = time.time() + 3600
    lease, pin = cycle.acquire({"owner": cycle.owner}, deadline)
    book = rt.read(cycle.desk / "booking.json")
    assert deadline - book["physical_deadline"] >= vc.CLOSE_RESERVE_S
