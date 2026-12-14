"""Exercise the exact delivery bootstrap against a temporary local home."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt
from v4_launch import BOOT, acknowledge, packet, wait_for_launch

ESTIMATE = {
    "closure": {"seconds": [100, 200, 300], "exceeding_deadline": 1},
    "campaign": {"seconds": 250},
}
# Emulates only the controller's check and the receipts of a single start.
# CASE changes fields in a receipt, or omits that receipt when it is None.
RUNNER = r"""
import json, os, sys, time
from pathlib import Path
assert sys.flags.isolated
args = dict(zip(sys.argv[1:-1:2], sys.argv[2:-1:2], strict=True))
if sys.argv[-1] == "check":
    print(json.dumps({"ready": True, "eta": ESTIMATE}))
    sys.exit()
assert sys.argv[-1] == ACTION
root = Path(args["--package"])
run = json.loads((root / "campaign.json").read_bytes())["run"]
folder = Path.home() / "trueskate-evidence" / ("V4-RUN-" + run)
folder.mkdir(exist_ok=True)

def publish(path, row):
    path.with_suffix(".tmp").write_text(json.dumps(row))
    os.replace(path.with_suffix(".tmp"), path)

def receipt(name, **row):
    if CASE.get(name, {}) is not None:
        publish(folder / (name + ".json"), row | CASE.get(name, {}))

pid = os.getpid()
assert not (root / "start.json").exists()
publish(root / "start.json", pid)
time.sleep(0.1)  # Let the bootstrap see the folder before this start's receipts.
if CASE.get("orphan"):
    # Publish this PID's snapshot only once the process itself has exited.
    if os.fork():
        os._exit(0)
    while os.getppid() == pid:
        time.sleep(0.01)
owner = dict(run=run, key=args["--key"])
done = STATUS == "finished"
now = int(time.time())
ack = folder / "heartbeat-ack.json"
seq = json.loads(ack.read_bytes())["seq"] + 1 if ack.exists() else 1
phone = "v4-" + run[:16] + "-" + str(seq)
# The controller reserves the phone, then registers, then saves its snapshot.
receipt("started", **owner)
receipt("phone-state", run=run, status="closed" if done else "armed",
        sequence=phone, due=now + 900)
receipt("heartbeat", run=run, seq=seq, standby=phone,
        event="finish" if done else "start" if ACTION == "run" else "resume")
receipt("heartbeat-ack", run=run, seq=seq, closed=done, incident=None,
        next=None if done else (now + 600) * 1000)
if done:
    receipt("finished", **owner, completed=2, verified=5, trainable=5)
# As in the real snapshot, the estimate also counts 100 clips from earlier runs.
receipt("state", run=run, pid=pid, status=STATUS, completed=2, incident=None,
        phase="done" if done else "recover",
        observed=[{"clips": 2}, {"clips": 3}], eta={"verified": 105})
end = time.monotonic() + CASE.get("alive", 30)
while (STATUS == "running" and not CASE.get("orphan")
       and not (root / "stop").exists() and time.monotonic() < end):
    time.sleep(0.02)
"""


def fixture(root):
    main = "scripts/ops/v4_runner.py"
    (root / "release/scripts/ops").mkdir(parents=True)
    (root / "inputs").mkdir()
    digest = rt.write(
        root / "release" / main,
        b"import sys\nassert sys.flags.isolated\nprint(sys.argv[-1])\n",
    )
    row = rt.write(root / "inputs/test.json", {})
    identity = rt.write(root / "release.tar.gz", b"test")
    spec = {
        "files": {main: digest},
        "indexes": {"test.json": row},
        "archive_sha256": identity,
    }
    key = rt.write(root / "campaign.json", spec)
    return spec, key


def test_bootstrap_transfers_pinned_files_and_refuses_overwrite(tmp_path):
    root = tmp_path.resolve()
    spec, key = fixture(root)
    rt.write(root / "watch.json", b"no-secret-transfer")
    data = packet(root, spec, key)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        assert all("watch" not in p for p in archive.getnames())
    base = root / "trueskate-ai-releases"
    base.mkdir()

    def invoke(action, payload):
        return subprocess.run(
            [
                sys.executable,
                "-IB",
                "-c",
                BOOT,
                "campaign",
                action,
                key,
                hashlib.sha256(data).hexdigest(),
                "watch",
            ],
            env=dict(os.environ, HOME=str(root)),
            timeout=15,
            input=payload,
            capture_output=True,
            check=False,
        )

    assert invoke("install", data[:-1]).returncode != 0
    assert not (base / "campaign").exists()
    result = invoke("install", data)
    assert result.returncode == 0 and result.stdout.strip() == b"check", result.stderr
    assert invoke("install", data).returncode != 0
    assert invoke("status", b"").stdout.strip() == b"status"
    (base / "campaign/release/scripts/ops/unknown.py").touch()
    assert invoke("run", b"").returncode != 0
    assert not list((base / "campaign").glob("runner-*.log"))


def test_zero_ssh_exit_is_not_a_receipt():
    for action in (
        "check",
        "install",
        "status",
        "resume",
        "run",
        "verify-services",
        "install-services",
    ):
        for output in (b"", b"{}", b'{"run":"other","detached":12}'):
            with pytest.raises(rt.Blocked):
                acknowledge(action, "current", output)
    # Older installed packets only provided readiness. New receipts name the run.
    assert acknowledge("check", "current", b'{"ready":false}') == {"ready": False}
    for action in ("install", "check"):
        with pytest.raises(rt.Blocked, match="rig check"):
            acknowledge(action, "current", b'{"ready":true,"run":"wrong"}')
    receipt = {"detached": 12, "run": "current", "log": "runner-1.log"}
    for status in ("running", "finished"):
        output = b'{"ready":true}\n' + rt.encode(dict(receipt, status=status))
        assert acknowledge("resume", "current", output)["detached"] == 12
    for log in (None, "", "../another.log"):
        with pytest.raises(rt.Blocked):
            acknowledge("resume", "current", rt.encode(dict(receipt, status="running", log=log)))
    # A process ID alone does not show that the controller started.
    for extra in ({}, {"status": None}, {"status": "blocked"}):
        for action in ("run", "resume"):
            row = dict(receipt, preflight_eta=ESTIMATE, **extra)
            with pytest.raises(rt.Blocked):
                acknowledge(action, "current", rt.encode(row))


def test_integrity_checked_again_at_transfer(tmp_path):
    root = tmp_path.resolve()
    spec, key = fixture(root)
    rt.replace(root / "inputs/test.json", {"changed": True})
    with pytest.raises(rt.Blocked):
        packet(root, spec, key)


def until(test, reason):
    end = time.monotonic() + 5
    while not test():
        assert time.monotonic() < end, reason
        time.sleep(0.02)


def gone(pid):
    """The start leads its own process group, which includes any orphan."""
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # macOS reports an unreaped group this way.
        pass
    return False


@pytest.fixture
def package(tmp_path):
    home = tmp_path.resolve()
    (home / "trueskate-evidence").mkdir()
    root = home / "trueskate-ai-releases/campaign"
    yield root
    (root / "stop").touch()
    if list(root.glob("runner-*.log")):
        until((root / "start.json").exists, "detached start never ran")
        pid = rt.read(root / "start.json")
        until(lambda: gone(pid), "detached start is still running")


def launch(root, action, status, *, stale=None, setup=False, **case):
    """Run the real bootstrap once. STALE is the snapshot an earlier start left."""
    spec, _ = fixture(root)
    root.chmod(0o700)
    runner = "scripts/ops/v4_runner.py"
    names = {"ESTIMATE": ESTIMATE, "ACTION": action, "STATUS": status, "CASE": case}
    code = "".join(f"{k} = {v!r}\n" for k, v in names.items()) + RUNNER
    spec["files"][runner] = rt.replace(root / "release" / runner, code.encode())
    spec.update(run="a" * 32, cycles=[{}, {}])
    if setup:
        spec["previous_setup"] = {"key": "b" * 64}
    key = rt.replace(root / "campaign.json", spec)
    if stale:
        folder = root.parents[1] / "trueskate-evidence" / ("V4-RUN-" + spec["run"])
        folder.mkdir()
        owner = {"run": spec["run"], "key": "b" * 64 if setup else key}
        rt.write(folder / "started.json", owner)
        # PID 1 is alive, but it is never the process this bootstrap started.
        old = {"run": spec["run"], "pid": 1, "status": stale, "completed": 0}
        rt.write(folder / "state.json", old)
        old = {"run": spec["run"], "seq": 3, "closed": False, "next": None}
        rt.write(folder / "heartbeat-ack.json", dict(old, incident={"sent": True}))
        phone = "v4-" + spec["run"][:16] + "-1"
        old = {"run": spec["run"], "seq": 3, "event": "blocked", "standby": phone}
        rt.write(folder / "heartbeat.json", old)
        old = {"run": spec["run"], "status": "sent", "sequence": phone, "due": 1}
        rt.write(folder / "phone-state.json", old)
    result = subprocess.run(
        [sys.executable, "-IB", "-c", BOOT, "campaign", action, key, "", "watch"],
        env=dict(os.environ, HOME=str(root.parents[1])),
        timeout=15,
        input=b"",
        capture_output=True,
        check=False,
    )
    return spec["run"], result


@pytest.mark.parametrize("status", ["running", "finished"])
@pytest.mark.parametrize(
    "action,before",
    [
        ("run", {}),
        ("resume", {"stale": "blocked"}),
        ("resume", {"stale": "blocked", "setup": True}),
    ],
    ids=["run", "resume", "resume-setup"],
)
def test_detached_launch_returns_the_preflight_estimate_without_starting_twice(
    package, action, before, status
):
    run, result = launch(package, action, status, **before)
    assert result.returncode == 0, result.stderr
    answer = acknowledge(action, run, result.stdout)
    assert answer["status"] == status
    assert answer["detached"] == rt.read(package / "start.json")
    assert [p.name for p in package.glob("runner-*.log")] == [answer["log"]]
    if status == "running":
        os.kill(answer["detached"], 0)
    if action == "run":
        assert answer["preflight_eta"] == ESTIMATE
        del answer["preflight_eta"]
        with pytest.raises(rt.Blocked, match="check status without redispatching"):
            acknowledge("run", run, rt.encode(answer))


SILENT = dict.fromkeys(
    ("started", "phone-state", "heartbeat", "heartbeat-ack", "finished", "state")
)
RUN, KEY = {"run": "c" * 32}, {"key": "c" * 64}


def alive(**case):
    """Stay up long enough to be accepted by mistake, then exit without a 90 s wait."""
    return "running", {"alive": 0.8, **case}


# Each faulty receipt is the only fault, apart from the exit that ends the wait.
UNPROVEN = {
    "silent": ("finished", SILENT),
    "silent-stale": ("finished", {"stale": "running", **SILENT}),
    "blocked": ("blocked", {}),
    "dead-running": ("running", {"orphan": True}),
    "state-pid": ("finished", {"state": {"pid": 1}}),
    "state-run": ("finished", {"state": RUN}),
    "no-start": ("finished", {"started": None}),
    "start-run": ("finished", {"started": RUN}),
    "start-key": ("finished", {"started": KEY}),
    "no-final": ("finished", {"finished": None}),
    "final-run": ("finished", {"finished": RUN}),
    "final-key": ("finished", {"finished": KEY}),
    "final-completed": ("finished", {"finished": {"completed": 1}}),
    "final-verified": ("finished", {"finished": {"verified": 105}}),
    "final-monitor-open": ("finished", {"heartbeat-ack": {"closed": False}}),
    "final-phone-armed": ("finished", {"phone-state": {"status": "armed"}}),
    "final-not-sent": ("finished", {"heartbeat": {"event": "beat"}}),
    "no-beat": alive(heartbeat=None),
    "beat-blocked": alive(heartbeat={"event": "blocked"}),
    "other-phone": alive(**{"phone-state": {"sequence": "v4-other-1"}}),
    "no-ack": alive(**{"heartbeat-ack": None}),
    "old-ack": alive(stale="blocked", **{"heartbeat-ack": {"seq": 3}}),
    "alarm-passed": alive(**{"heartbeat-ack": {"next": 1}}),
    "phone-sent": alive(**{"phone-state": {"status": "sent"}}),
    "phone-passed": alive(**{"phone-state": {"due": 1}}),
}


@pytest.mark.parametrize("status,case", UNPROVEN.values(), ids=UNPROVEN)
def test_detached_launch_refuses_unproven_starts(package, status, case):
    action = "resume" if "stale" in case else "run"
    run, result = launch(package, action, status, **case)
    assert result.returncode != 0, result.stdout
    with pytest.raises(rt.Blocked):
        acknowledge(action, run, result.stdout)
    assert len(list(package.glob("runner-*.log"))) == 1


def test_startup_timeout_leaves_unconfirmed_child_alone(monkeypatch):
    from types import SimpleNamespace
    import v4_launch

    ticks = iter((1., 90., 91.))
    sleeps = []
    clock = SimpleNamespace(monotonic=lambda: next(ticks), sleep=sleeps.append)
    monkeypatch.setattr(v4_launch, "time", clock)
    child = SimpleNamespace(pid=42, poll=lambda: None)
    stale = {"pid": 42, "status": "running", "run": "old"}

    def evidence(name):
        assert name == "state"
        return dict(stale)

    with pytest.raises(SystemExit, match="Launch unconfirmed"):
        wait_for_launch(child, evidence, {"run": "current"}, "key", stale, 0)
    assert sleeps == [.2]


@pytest.mark.parametrize("action", ["run", "resume"])
@pytest.mark.parametrize("fault", ["timeout", "exit", "empty", "invalid"])
def test_launch_reply_loss_never_reissues_the_command(monkeypatch, tmp_path, action, fault):
    import v4_launch

    spec = {"run": "a" * 32, "commit": "c" * 40}
    monkeypatch.setattr(v4_launch, "campaign", lambda *args: spec)
    monkeypatch.setattr(sys, "argv", [
        "v4_launch", "--packet", str(tmp_path), "--key", "d" * 64,
        "--watch-directory", "v4-watch-test", action,
    ])
    calls = []

    def ssh(command, *, timeout, **kwargs):
        calls.append(timeout)
        if fault == "timeout":
            raise subprocess.TimeoutExpired(command, timeout)
        answer = b"" if fault == "empty" else b"connection lost"
        return subprocess.CompletedProcess(command, 255 if fault == "exit" else 0, answer)

    monkeypatch.setattr(v4_launch.subprocess, "run", ssh)
    with pytest.raises(SystemExit, match="Launch unconfirmed.*Do not redispatch") as error:
        v4_launch.main()
    assert "d" * 64 not in str(error.value) and calls == [300]


@pytest.mark.parametrize("action", ["swap", "give-back", "swap-status"])
@pytest.mark.parametrize("bound", [True, False])
def test_temporary_runner_steps_use_only_the_pinned_tool_and_a_bound_packet(tmp_path, action, bound):
    home = tmp_path.resolve()
    root = home / "trueskate-ai-releases/campaign"
    spec, _ = fixture(root)
    root.chmod(0o700)
    tool = "scripts/ops/v4_identity_play.py"
    body = b"import json,sys\nprint(json.dumps(sys.argv[1:]))\n"
    spec["files"][tool] = rt.write(root / "release" / tool, body)
    spec.update(run="a" * 32, **({"identity": {}} if bound else {}))
    key = rt.replace(root / "campaign.json", spec)
    result = subprocess.run(
        [sys.executable, "-IB", "-c", BOOT, "campaign", action, key, "", "watch"],
        env=dict(os.environ, HOME=str(home)), timeout=15, input=b"", capture_output=True,
        check=False,
    )
    if bound:
        assert json.loads(result.stdout) == ["--package", str(root), "--key", key, action]
    else:
        assert result.returncode and not result.stdout


def test_temporary_runner_receipt_needs_its_worker_and_run():
    row = dict(run="current", installed=True, restored=False, worker=12)
    assert acknowledge("swap", "current", rt.encode(row))["worker"] == 12
    for change in (dict(run="other"), dict(installed=None), dict(worker=None), dict(restored=1)):
        with pytest.raises(rt.Blocked):
            acknowledge("swap", "current", rt.encode(dict(row, **change)))
