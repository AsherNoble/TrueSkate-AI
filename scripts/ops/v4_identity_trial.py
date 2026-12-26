"""One offline-staged, recorder-free XR2 comparison with mandatory restoration.

The deployment never changes the production service pointer. Before touching
the runner we require a working original, a signed copy and an exclusive lease.
An uncertain restoration leaves the marker and a durable recovery request.
"""
from __future__ import annotations

import os
import re
import secrets
import subprocess
import time
from contextlib import ExitStack
from datetime import timedelta

from v4_eta import when
from v4_foreground_check import bounded, check_idle, idle_request, runner_if_refused
from v4_identity_device import install, require_refusal, verify_target, wait_refusal
from v4_identity_sample import compare
from v4_identity_stage import DIAG_REVISION, RECEIPT, desktop_signer, stage, validate, validate_original
from v4_runtime import Lease, append, locked, read, regular, require, sha, utc, write
from v4_service_check import GAME
from v4_services import APPS, PREVIOUS_REVISION as REVISION, config
from v4_services import ready as service_ready


def ready(rig, deadline):
    """The temporary swap restores the runner the promotion replaced."""
    return service_ready(rig, deadline, REVISION)
from v4_xctest import confirm
from wda_foreground import PATH, PLAYBACK_POLL_S, V4PollTiming
from xr2_timed_paths.run_comparison import connection

OWNER = "V4 XR2 identity comparison"
MINUTES = 60
RESTORE = "restore-required.json"
DONE = "original-verified.json"
SWAPS = ("experiment", "play")  # Only these steps install the temporary runner.


def _tunnel():
    result = subprocess.run(
        ["/bin/launchctl", "print", "system/com.trueskate.remotexpc-tunnel"],
        capture_output=True, check=True, timeout=10,
    )
    require(b"state = running" in result.stdout, "required tunnel down")


def _folder(rig, ticket, deadline):
    require(re.fullmatch("[a-f0-9]{12}", ticket), "invalid ticket")
    require(when(utc()) < when(deadline), "maintenance expired")
    require(rig.evidence.resolve(strict=True) == rig.evidence, "invalid evidence root")
    return rig.evidence / ("V4-IDENTITY-" + ticket)


def prepare(rig, ticket, binary, deadline):
    """Keep the rig lock and board checks in this process. No phone contact."""
    with locked(rig.runtime / "tmp/v4-campaign.lock"):
        rig.idle()
        rig.free()
        folder = _folder(rig, ticket, deadline)
        folder.mkdir(mode=0o700)
        source = stage(rig, folder, binary, deadline, signer=desktop_signer(rig, folder))
        require(validate(rig, folder, deadline) == source, "staging readback failed")
        rig.idle()
        return sha(regular(folder / RECEIPT))


def _expect_game(url):
    with bounded(PLAYBACK_POLL_S):
        result = V4PollTiming().request(url + PATH, timeout=PLAYBACK_POLL_S)
    require(result["sessionId"] is None and result["value"]["bundleId"] == GAME,
            "game not foreground on original")


def _visit(rig, folder, cfg, original, step, guard, *, install_from=None):
    """Prove the registered target afresh and join only a runner we started."""
    swap = step in SWAPS
    require(
        (step == "before" and install_from is None)
        or (swap and install_from == folder)
        or (step == "restore" and install_from == original)
        or (re.fullmatch("recover-[a-f0-9]{12}", step) and install_from in (None, original)),
        "unexpected trial step or installer",
    )
    revision = DIAG_REVISION if swap else REVISION
    out = folder / step
    guard()
    _tunnel()
    out.mkdir(mode=0o700)
    require(cfg == config(rig), "XR2 registration changed")
    require_refusal(cfg, guard)
    url = "http://" + cfg.phone_ip + ":8100"

    def get(path):
        guard()
        return idle_request(cfg.phone_ip, path)

    started = False
    try:
        with ExitStack() as stack:
            with bounded(60):
                ep = stack.enter_context(connection(cfg, out, require_wda=False))
            guard()
            profile = confirm(original, cfg, ep, out, False)
            proof = read(folder / RECEIPT)
            require(profile == proof["original"]["test_profile"], "wrong test profile")
            if install_from is not None:
                guard()
                check = validate if swap else validate_original
                require(check(rig, folder, proof["deadline"]) == original,
                        "signed installation source changed")
                install(cfg, install_from / APPS[0], ep, out, guard)
            require_refusal(cfg, guard)
            started = stack.enter_context(runner_if_refused(cfg, out, ep, get, guard))
            require(started, "unowned runner")
            live = verify_target(cfg, guard, revision)
            if step in ("before", "play"):
                guard()
                _expect_game(url)
            if step == "experiment":
                sample = compare(url, guard)
                write(folder / "sample.json", sample)
            check_idle(get)
    finally:
        if started:
            wait_refusal(cfg, guard)
    guard()
    return live


def _proof(folder, pin, deadline):
    proof = read(folder / RECEIPT, pin)
    require(proof["folder"] == folder.name and proof["deadline"] == deadline,
            "stage not bound to this trial")
    return proof


def _visit_checked(rig, folder, cfg, original, step, guard, *, install_from=None):
    guard()
    append(folder / "events.jsonl", dict(step=step, at=utc(), status="begin"))
    try:
        live = _visit(rig, folder, cfg, original, step, guard, install_from=install_from)
        expected = DIAG_REVISION if step in SWAPS else REVISION
        require(isinstance(live, dict) and live.get("idle") is True
                and live.get("revision") == expected, "unverified live runner")
        guard()
        write(folder / (step + ".json"), live)
    except BaseException as exc:
        append(folder / "events.jsonl", dict(step=step, at=utc(), error=type(exc).__name__))
        raise
    append(folder / "events.jsonl", dict(step=step, at=utc(), status="verified"))


def _restore(rig, folder, cfg, request, guard, *, recovery=False):
    guard()
    require(read(folder / RESTORE) == request, "changed rollback intent")
    original = validate_original(rig, folder, request["deadline"])
    # With an interrupted original installation, prove the installed version.
    # Never automatically issue another installer call of uncertain outcome.
    step = "restore"
    install_from = original
    swapped = any(os.path.lexists(folder / s / "installer.log") for s in SWAPS)
    if recovery or not swapped:
        step = "recover-" + secrets.token_hex(6)
        if (not swapped
                or any(os.path.lexists(p / "installer.log") for p in
                       [folder / "restore", *folder.glob("recover-*")])):
            install_from = None
    _visit_checked(rig, folder, cfg, original, step, guard, install_from=install_from)
    require(validate_original(rig, folder, request["deadline"]) == original,
            "original changed during recovery")
    guard()
    write(folder / DONE, dict(request=request, step=step, revision=REVISION, at=utc()))


def _guard(lease, folder, pin, deadline):
    def guard():
        lease.guard()
        _proof(folder, pin, deadline)
        require(when(utc()) < when(deadline), "maintenance deadline reached")
    return guard


def _receipt(rig, folder, lease, request):
    restored = read(folder / DONE)
    require(restored["request"] == request and restored["revision"] == REVISION,
            "wrong restoration receipt")
    released = lease.release("Original XR2 runner restored and verified idle")
    require(ready(rig, request["deadline"]), "original service proof changed")
    sample = folder / "sample.json"
    result = dict(**request, released=released, restored=restored["at"], revision=REVISION,
                  sample=sha(regular(sample)) if sample.exists() else None)
    write(folder / "receipt.json", result)
    return result


def _setup(rig, ticket, deadline, commit, pin):
    require(re.fullmatch("[a-f0-9]{40}", commit) and re.fullmatch("[a-f0-9]{64}", pin),
            "invalid release")
    require(not any(k in os.environ for k in
                    ("ENABLE_AUTOMATIC_SCREEN_RECORDINGS", "ENABLE_AUTOMATIC_SCREENSHOTS")),
            "automatic diagnostics enabled")
    os.environ.update(NO_PROXY="*", no_proxy="*")
    folder = _folder(rig, ticket, deadline)
    _proof(folder, pin, deadline)
    lease = Lease(rig, folder)
    return folder, lease, _guard(lease, folder, pin, deadline)


def trial(rig, ticket, deadline, commit, pin):
    """Run once in a detached worker. Never retry a failed comparison."""
    with locked(rig.runtime / "tmp/v4-campaign.lock"):
        folder, lease, guard = _setup(rig, ticket, deadline, commit, pin)
        rig.idle()
        rig.free()
        require(when(utc()) + timedelta(minutes=MINUTES + 1) < when(deadline)
                and ready(rig, deadline), "insufficient service window")
        original = validate(rig, folder, deadline)
        cfg = config(rig)
        _tunnel()
        require(not any(os.path.lexists(folder / p) for p in
                        (RESTORE, DONE, "sample.json", "events.jsonl", "receipt.json")),
                "existing trial")
        row = lease.acquire(OWNER, "Compare idle checks and restore original XR2 runner", MINUTES)
        try:
            _visit_checked(rig, folder, cfg, original, "before", guard)
            require(validate(rig, folder, deadline) == original, "signed source changed")
            guard()
            require(lease.end - time.monotonic() > 30 * 60, "insufficient recovery time")
            request = dict(ticket=ticket, deadline=deadline, commit=commit, pin=pin,
                           lease=row["v4_token"])
            write(folder / RESTORE, request)
        except BaseException:
            lease.release("Stopped before changing XR2")
            raise
        try:
            _visit_checked(rig, folder, cfg, original, "experiment", guard, install_from=folder)
        finally:
            _restore(rig, folder, cfg, request, guard)
            result = _receipt(rig, folder, lease, request)
        return result


def adopt(lease, deadline):
    """Take over an interrupted worker's own unexpired booking."""
    row = lease.row = read(lease.record)
    require(row["who"] == OWNER and row["minutes"] == MINUTES
            and when(row["until"]) <= when(deadline)
            and when(row["until"]) - when(row["earliest"]) == timedelta(minutes=MINUTES),
            "different recovery booking")
    lease.signature = regular(lease.owner_file).stat()
    lease.end = time.monotonic() + (when(row["until"]) - when(utc())).total_seconds()
    return row


def recover(rig, ticket, deadline, commit, pin):
    """Restore only after an interrupted worker, on its existing live reservation."""
    with locked(rig.runtime / "tmp/v4-campaign.lock"):
        folder, lease, guard = _setup(rig, ticket, deadline, commit, pin)
        row = adopt(lease, deadline)
        request = dict(ticket=ticket, deadline=deadline, commit=commit, pin=pin,
                       lease=row["v4_token"])
        require(read(folder / RESTORE) == request, "different recovery booking")
        guard()
        if not os.path.lexists(folder / DONE):
            _restore(rig, folder, config(rig), request, guard, recovery=True)
        else:
            validate_original(rig, folder, deadline)
            guard()
        return _receipt(rig, folder, lease, request)
