"""Keep the tested XR2 runner installed for one bounded pilot, then restore it.

One detached rig process installs the temporary runner, releases the rig for
the ordinary campaign and waits for that campaign's controller to exit. It then
books the rig again and proves the original runner live. The laptop is not
needed after the swap. An uncertain restoration keeps its booking.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[2]
if __name__ == "__main__" and sys.flags.isolated:
    os.environ["TRUESKATE_PARK_PROFILE"] = "round4"
    sys.path[:0] = [str(RELEASE / "scripts/ops"), str(RELEASE / "src")]
    sys.path.extend(
        str(Path.home() / p)
        for p in (
            "trueskate-evidence/M1-RECURSIVE-PILOT-20261129/inbound-load-and-pilot-01/deps",
            "trueskate-evidence/M1-SELECTORS-20261129/deps",
            "trueskate-ai-releases/pico-episodes-5f7d9feb/vendor",
        )
    )

import v4_identity_trial as trial
from v4_eta import when
from v4_exclusions import RESTORE_MARGIN, temporary_runner
from v4_identity_stage import DIAG_REVISION, RECEIPT
from v4_runtime import (
    Blocked, Lease, Rig, append, locked, read, released, require, utc, write,
)

LIVE = "play-installed.json"
CLAIM = "return-claimed.json"
RETURN = "return"
GRACE = 15 * 60  # A pilot that never launches still gives the original back.
PAUSE = 5


def _folder(rig, ref):
    return rig.evidence / ("V4-IDENTITY-" + ref["ticket"])


def _alive(pid):
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def installed(rig, spec):
    """Before any take: this pilot's runner is installed and its restorer is waiting."""
    ref = temporary_runner(spec)
    folder = _folder(rig, ref)
    read(folder / RECEIPT, ref["pin"])
    request = read(folder / trial.RESTORE)
    live = read(folder / LIVE)
    require(
        live["request"] == request and live["run"] == spec["run"]
        and live["revision"] == DIAG_REVISION
        and all(request[k] == ref[k] for k in ref) and request["commit"] == spec["commit"]
        and type(live["pid"]) is int and live["pid"] > 1 and _alive(live["pid"])
        and not any(os.path.lexists(folder / p) for p in
                    (CLAIM, RETURN, trial.DONE, "receipt.json")),
        "temporary XR2 runner not installed or already being restored",
    )
    released(rig, folder, trial.OWNER, request["lease"])
    return live


def swap(rig, spec):
    """Verify the original, install the staged runner and release the rig."""
    ref = temporary_runner(spec)
    ticket, pin, deadline = (ref[k] for k in ("ticket", "pin", "deadline"))
    with locked(rig.runtime / "tmp/v4-campaign.lock"):
        folder, lease, guard = trial._setup(rig, ticket, deadline, spec["commit"], pin)
        rig.idle()
        rig.free()
        require(
            when(utc()) + timedelta(hours=spec["hours"], minutes=GRACE / 60) + RESTORE_MARGIN
            < when(deadline) and trial.ready(rig, deadline),
            "insufficient service window",
        )
        original = trial.validate(rig, folder, deadline)
        cfg = trial.config(rig)
        trial._tunnel()
        require(
            not os.path.lexists(rig.evidence / ("V4-RUN-" + spec["run"]))
            and not any(os.path.lexists(folder / p) for p in
                        (trial.RESTORE, trial.DONE, LIVE, CLAIM, RETURN,
                         "events.jsonl", "receipt.json")),
            "pilot or temporary runner already used",
        )
        row = lease.acquire(trial.OWNER, "Install the tested XR2 runner for one bounded pilot",
                            trial.MINUTES)
        try:
            trial._visit_checked(rig, folder, cfg, original, "before", guard)
            require(trial.validate(rig, folder, deadline) == original, "signed source changed")
            guard()
            require(lease.end - time.monotonic() > 30 * 60, "insufficient recovery time")
            request = dict(ticket=ticket, deadline=deadline, commit=spec["commit"], pin=pin,
                           lease=row["v4_token"])
            write(folder / trial.RESTORE, request)
        except BaseException:
            lease.release("Stopped before changing XR2")
            raise
        try:
            trial._visit_checked(rig, folder, cfg, original, "play", guard, install_from=folder)
            # The pilot needs this file and the release below. This same process
            # is already committed to the restoration.
            write(folder / LIVE, dict(request=request, run=spec["run"],
                                      revision=DIAG_REVISION, pid=os.getpid(), at=utc()))
            lease.release("Tested XR2 runner installed for one bounded pilot")
        except BaseException:
            if os.path.lexists(lease.released):
                write(folder / CLAIM, request)  # give_back() restores without a pilot.
            else:
                trial._restore(rig, folder, cfg, request, guard)
                trial._receipt(rig, folder, lease, request)
            raise


def work(rig, spec):
    """The detached worker. A failed swap never leaves without its restoration."""
    try:
        swap(rig, spec)
    except BaseException:
        if os.path.lexists(_folder(rig, spec["identity"]) / CLAIM):
            give_back(rig, spec)
        raise
    return give_back(rig, spec)


def resume(rig, spec):
    """Replace a dead worker. Inside the swap its own live booking is required."""
    ref = temporary_runner(spec)
    if os.path.lexists(_folder(rig, ref) / LIVE) and not os.path.lexists(rig.marker):
        return give_back(rig, spec)
    if os.path.lexists(_folder(rig, ref) / RETURN / "rig-lease.json"):
        return give_back(rig, spec)
    require(not os.path.lexists(rig.evidence / ("V4-RUN-" + spec["run"])),
            "pilot still holds the rig")
    return trial.recover(rig, ref["ticket"], ref["deadline"], spec["commit"], ref["pin"])


def _claim(rig, folder, request):
    """Booked only when no controller, worker, hold or other booking is present."""
    lease = Lease(rig, folder / RETURN)
    if os.path.lexists(lease.record):
        trial.adopt(lease, request["deadline"])
        return lease, True
    write(folder / CLAIM, request)  # From here no later cycle can be staged.
    rig.idle()
    lease.directory.mkdir(mode=0o700, exist_ok=True)
    lease.acquire(trial.OWNER, "Restore and verify the original XR2 runner", trial.MINUTES)
    return lease, False


def give_back(rig, spec):
    """Wait for the pilot's controller to exit, then restore under a fresh booking."""
    ref = temporary_runner(spec)
    folder = _folder(rig, ref)
    deadline = ref["deadline"]
    request = read(folder / trial.RESTORE)
    require(all(request[k] == ref[k] for k in ref) and request["commit"] == spec["commit"]
            and read(folder / LIVE)["run"] == spec["run"], "different temporary runner")
    started = rig.evidence / ("V4-RUN-" + spec["run"]) / "started.json"
    opened = time.monotonic()
    reason = None
    while True:
        require(when(utc()) < when(deadline), "original XR2 runner still not restored")
        if (os.path.lexists(started) or os.path.lexists(folder / CLAIM)
                or time.monotonic() - opened >= GRACE):
            # The controller holds this lock for its whole life. A stop can
            # leave a worker's marker or an operator hold, so keep waiting.
            lease = None
            try:
                with locked(rig.runtime / "tmp/v4-campaign.lock"):
                    lease, again = _claim(rig, folder, request)
                    guard = trial._guard(lease, folder, ref["pin"], deadline)
                    guard()
                    if not os.path.lexists(folder / trial.DONE):
                        trial._restore(rig, folder, trial.config(rig), request, guard,
                                       recovery=again)
                    return trial._receipt(rig, folder, lease, request)
            except (Blocked, OSError, ValueError) as exc:
                if lease is not None or os.path.lexists(folder / RETURN / "rig-lease.json"):
                    raise
                if str(exc) != reason:
                    reason = str(exc)
                    append(folder / "events.jsonl",
                           dict(step="waiting", at=utc(), error=type(exc).__name__,
                                **({"reason": reason} if isinstance(exc, Blocked) else {})))
        time.sleep(PAUSE)


def progress(rig, spec):
    """Read-only summary. File names and times, never device details."""
    folder = _folder(rig, temporary_runner(spec))
    names = (trial.RESTORE, LIVE, CLAIM, trial.DONE, "receipt.json")
    present = [n for n in names if os.path.lexists(folder / n)]
    events = folder / "events.jsonl"
    live = read(folder / LIVE) if LIVE in present else {}
    return dict(
        run=spec["run"], files=present, busy=os.path.lexists(rig.marker),
        installed=LIVE in present and CLAIM not in present and _alive(live["pid"]),
        restored="receipt.json" in present,
        events=[json.loads(x) for x in events.read_text().splitlines()[-8:]]
        if events.exists() else [],
    )


def launch(rig, args, spec, action):
    """Detach the one worker, then report only what it durably confirmed."""
    root = args.package
    log = root / ("identity-" + action + "-" + str(time.time_ns()) + ".log")
    with log.open("xb") as out:
        child = subprocess.Popen(
            [sys.executable, "-IBu", str(Path(__file__).resolve()), "--package", str(root),
             "--key", args.key, action + "-worker"],
            cwd=root, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
            close_fds=True, start_new_session=True,
        )
    until = time.monotonic() + 600
    while True:
        done = child.poll() is not None
        state = progress(rig, spec)
        if done or (action == "swap" and state["installed"]) or time.monotonic() >= until:
            return dict(state, worker=child.pid, exited=child.poll(), log=log.name)
        time.sleep(1)


def main():
    from v4_release import campaign

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("action", choices=(
        "swap", "give-back", "swap-status", "swap-worker", "give-back-worker"))
    args = parser.parse_args()
    rig = Rig()
    os.umask(0o077)
    require(
        sys.flags.isolated and __debug__ and sys.dont_write_bytecode
        and args.package.parent == rig.releases and RELEASE == args.package / "release",
        "use the isolated installed controller",
    )
    spec = campaign(args.package, args.key)
    require("identity" in spec, "packet has no temporary runner")
    if args.action == "swap-status":
        answer = progress(rig, spec)
    elif args.action.endswith("-worker"):
        answer = (work if args.action == "swap-worker" else resume)(rig, spec)
    else:
        answer = launch(rig, args, spec, args.action)
    print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
