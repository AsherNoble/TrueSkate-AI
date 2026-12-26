"""Recorder-free measurement of the existing XR2 foreground read path.

Use a dedicated, versioned maintenance release. No session, activation, screen
image, recorder command, input event or admission. The first failed read ends
the check. The result is evidence only and cannot release a stopped run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime, timedelta
from http.client import HTTPConnection
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request

if __name__ == "__main__" and sys.flags.isolated:
    here = Path(__file__).resolve()
    sys.path[:0] = [str(here.parent), str(here.parents[2] / "src")]

from v4_eta import when
from v4_runtime import Lease, Rig, locked, read, require, utc, write
from v4_service_check import GAME
from v4_services import config, ready
from wda_foreground import PATH, PLAYBACK_POLL_S, V4PollTiming

POLL_COUNT = 250
MAX_SPAN = 180


class _Expired(BaseException):
    """Instrumentation may suppress exceptions but cannot consume the wall timer."""


@contextmanager
def bounded(seconds):
    """Bound dribbling HTTP reads even when no individual socket call times out."""
    def expired(*_):
        raise _Expired

    require(signal.getitimer(signal.ITIMER_REAL) == (0, 0), "timer already in use")
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    except _Expired:
        raise TimeoutError("foreground measurement exceeded budget") from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def allowed_launch(status):
    """Only an explicit refusal allows the normal XR2 connection to start WDA."""
    try:
        value = status()
    except (URLError, ConnectionRefusedError) as exc:
        if isinstance(getattr(exc, "reason", exc), ConnectionRefusedError):
            return True
        raise
    require(value["value"]["ready"] is True and not value.get("sessionId"), "WDA in use")
    return False


def idle_request(ip, path):
    """Send only a direct local GET. Never follow redirects or open a session."""
    require(path in ("/status", "/wda/locked", "/wda/video"), "unexpected request")
    conn = HTTPConnection(ip, 8100, timeout=PLAYBACK_POLL_S)
    try:
        with bounded(4):
            conn.request("GET", path, headers={"Connection": "close"})
            with conn.getresponse() as reply:
                require(reply.status == 200, "unexpected response")
                return json.loads(reply.read())
    finally:
        conn.close()


def check_idle(get):
    status = get("/status")
    require(
        status["value"]["ready"] is True and not status.get("sessionId")
        and get("/wda/locked")["value"] is False
        and get("/wda/video")["value"] is None,
        "WDA not idle",
    )


def health(timing, origin):
    """Time a static reply on the same idle server. Never used for foreground safety."""
    request = Request(origin + "/health", headers={"Content-Type": "application/json"})
    with timing._opener.open(request, timeout=PLAYBACK_POLL_S) as reply:
        body = reply.read()
        timing._mark(2)
    require(
        body == b"<!DOCTYPE html><html><title>Health Check</title><body><p>I-AM-ALIVE</p></body></html>",
        "unexpected health response",
    )


def sample(url, runner, guard, *, timing=None, clock=time.monotonic, sleep=time.sleep,
           compare_health=False):
    """Sample foreground, or interleave static controls during idle maintenance only."""
    timing = timing if timing is not None else V4PollTiming()
    started = clock()
    reference = None
    stop = "sample-limit"
    methods = []
    for index in range(POLL_COUNT):
        guard()
        sleep(.5)
        guard()
        begin = clock()
        if begin - started + PLAYBACK_POLL_S >= MAX_SPAN:
            stop = "time-limit"
            break
        control = compare_health and index % 4 in (1, 2)
        methods.append("health" if control else "foreground")
        timing.begin(begin)
        try:
            with bounded(PLAYBACK_POLL_S):
                if control:
                    health(timing, url)
                else:
                    result = timing.request(url + PATH, timeout=PLAYBACK_POLL_S)
                    app = result["value"]["bundleId"]
                end = clock()
        except Exception as exc:
            stop = ("timeout" if isinstance(getattr(exc, "reason", exc), TimeoutError)
                    else "read-failed")
            break
        timing.received(end)
        if end - begin >= PLAYBACK_POLL_S:
            stop = "timeout"
            break
        if not control:
            if app not in (GAME, runner) or (reference is not None and app != reference):
                stop = "foreground-changed-or-unexpected"
                break
            reference = app
        timing.complete(end - begin)
    return dict(
        timing.stats(), elapsed_s=round(clock() - started, 6), stop=stop,
        game=reference == GAME, complete=timing.completed == POLL_COUNT, methods=methods,
    )


@contextmanager
def runner_if_refused(cfg, out, endpoint, get, guard):
    """Start one owned runner only on a refused status after device identity."""
    from xr2_timed_paths.run_comparison import finish

    launch = allowed_launch(lambda: get("/status"))
    if not launch:
        yield False
        return
    address, port = endpoint
    guard()
    with (out / "wda.log").open("xb") as log:
        child = subprocess.Popen(
            [cfg.tunnel_python, "-m", "pymobiledevice3", "developer", "dvt",
             "xcuitest", cfg.runner, "--rsd", address, str(port)],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            limit = time.monotonic() + 45
            while True:
                guard()
                require(child.poll() is None and time.monotonic() < limit, "WDA startup failed")
                if not allowed_launch(lambda: get("/status")):
                    break
                time.sleep(.5)
            yield True
        finally:
            finish(child)


def run(rig, ticket, cutoff, commit, *, compare_health=False):
    from xr2_timed_paths.run_comparison import connection

    require(
        re.fullmatch("[a-f0-9]{12}", ticket) and re.fullmatch("[a-f0-9]{40}", commit),
        "invalid maintenance identifier",
    )
    out = rig.evidence / ("V4-FOREGROUND-" + ticket)
    with locked(rig.runtime / "tmp/v4-campaign.lock"):
        rig.idle()
        rig.free()
        end = datetime.now(UTC) + timedelta(minutes=10)
        require(end < when(cutoff) and ready(rig, end.isoformat()), "outside service window")
        cfg = config(rig)
        tunnel = subprocess.run(
            ["/bin/launchctl", "print", "system/com.trueskate.remotexpc-tunnel"],
            capture_output=True, timeout=10, check=True,
        )
        require(b"state = running" in tunnel.stdout, "recording tunnel down")
        out.mkdir(mode=0o700)
        lease = Lease(rig, out)
        url = "http://" + cfg.phone_ip + ":8100"
        runner = cfg.runner

        def guard():
            lease.guard()
            require(datetime.now(UTC) < end, "maintenance window expired")

        def get(path):
            guard()
            return idle_request(cfg.phone_ip, path)

        lease.acquire("V4 foreground check", "Idle XR2 read timings only", 10)
        try:
            started = utc()
            with ExitStack() as resources:
                with bounded(60):
                    ep = resources.enter_context(connection(cfg, out, require_wda=False))
                guard()
                launch = resources.enter_context(runner_if_refused(cfg, out, ep, get, guard))
                check_idle(get)
                result = sample(url, runner, guard, compare_health=compare_health)
                write(out / "sample.json", result)
                check_idle(get)
            guard()
        finally:
            released = lease.release("Foreground read check ended without recording")
        receipt = dict(
            commit=commit, started=started, released=released, ticket=ticket,
            status_refused=launch, sample=read(out / "sample.json"),
        )
        write(out / "receipt.json", receipt)
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ticket", "cutoff", "commit"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--compare-health", action="store_true")
    os.umask(0o077)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    print(json.dumps(run(Rig(), **vars(parser.parse_args())), allow_nan=False))
