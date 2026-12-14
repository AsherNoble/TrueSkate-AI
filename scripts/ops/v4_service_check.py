"""Explicit XR2 maintenance. Never install a build over a running WDA service."""

from __future__ import annotations

import secrets
import socket
import subprocess
import time
from urllib import error, request

from v4_eta import when
from v4_runtime import (
    Blocked,
    Lease,
    locked,
    regular,
    replace,
    require,
    sha,
    utc,
    write,
)
from v4_services import (
    APPS,
    CURRENT,
    OWNER,
    REVISION,
    config,
    location,
    products,
    ready,
)

GAME = "com.trueaxis.skate"


def refused(get):
    """A timeout or an HTTP error does not prove a service is down."""
    try:
        get("/status")
    except error.URLError as e:
        if isinstance(e.reason, ConnectionRefusedError):
            return
    except ConnectionRefusedError:
        return
    except OSError:
        pass
    raise Blocked("WebDriverAgent may be running, do not replace it")


def install(folder, cfg, out, endpoint, get, guard):
    address, port = endpoint
    for name in reversed(APPS):
        guard()
        refused(get)
        with (out / (name + ".log")).open("xb") as log:
            subprocess.run(
                [
                    cfg.tunnel_python,
                    "-m",
                    "pymobiledevice3",
                    "apps",
                    "install",
                    "--rsd",
                    address,
                    str(port),
                    str(folder / name),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=100,
            )
        guard()


def clock(ip, run, token, guard):
    from xr2_touch_timeline.clock_probe import sample

    good = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect((ip, 39817))
        for seq in range(20):
            guard()
            reply = sample(sock, run, token, seq)
            if not reply.get("timeout"):
                good += 1
                if good == 5:
                    return good
            time.sleep(0.12)
    raise Blocked("XR2 helper clock did not authenticate")


def timing_idle(info):
    # The Objective-C endpoint boxes a C logical expression as NSNumber(0).
    return (
        type(info.get("schema_version")) is int
        and info["schema_version"] == 1
        and info.get("build_revision") == REVISION
        and type(info.get("enabled")) in (int, bool)
        and info["enabled"] == 0
    )


def probe(cfg, guard, get, post, close, measure=clock):
    from xr2_touch_timeline.capture_utils import wait_for_foreground

    guard()
    status = get("/status")
    require(
        status["value"]["ready"] is True
        and not status.get("sessionId")
        and get("/wda/locked")["value"] is False
        and get("/wda/video")["value"] is None,
        "WebDriverAgent is in use or recorder not idle",
    )

    def active():
        return get("/wda/activeAppInfo")["value"]["bundleId"]

    require(
        active() in (GAME, cfg.runner, "com.apple.springboard"),
        "unexpected foreground app",
    )
    owned = post("/session", {"capabilities": {"alwaysMatch": {}}})["value"][
        "sessionId"
    ]
    base = "/session/" + owned

    def check_owner():
        require(
            owned and get("/status").get("sessionId") == owned,
            "WebDriverAgent session changed",
        )

    def action(path, payload):
        guard()
        check_owner()
        post(base + "/wda/apps/" + path, payload)

    try:
        check_owner()
        info = get(base + "/wda/actionTiming")["value"]
        require(
            timing_idle(info),
            "wrong WebDriverAgent timing build or active timing",
        )
        run = "v4-check-" + secrets.token_hex(8)
        token = secrets.token_hex(32)
        action("terminate", {"bundleId": cfg.helper})
        try:
            action(
                "launch",
                {
                    "bundleId": cfg.helper,
                    "arguments": ["--timeline-run", run, "--timeline-token", token],
                    "shouldWaitForQuiescence": False,
                },
            )
            wait_for_foreground(active, cfg.helper)
            good = measure(cfg.phone_ip, run, token, guard)
            require(
                good >= 5 and active() == cfg.helper, "helper clock or foreground lost"
            )
        finally:
            action("activate", {"bundleId": GAME})
            wait_for_foreground(active, GAME)
        require(get("/wda/video")["value"] is None, "recorder state changed")
        return {
            "replies": good,
            "revision": REVISION,
            "game": True,
            "idle": True,
            "checked": utc(),
            "timing_enabled": info["enabled"],
        }
    finally:
        check_owner()
        close(base)


def service(rig, name, deadline, holds, *, replace_apps=False, renew_test=False):
    """The caller supplies the campaign's stop files. No new recording, tap or USB command."""
    from record_pico_kickflips import http
    from xr2_timed_paths.run_comparison import connection

    folder = location(rig, name)
    cfg = config(rig)
    expires = products(folder, cfg, deadline)
    out = folder / ("check-" + secrets.token_hex(6))
    url = "http://" + cfg.phone_ip + ":8100"

    def get(path):
        return http(url + path, timeout=5)

    def post(path, data):
        return http(url + path, data, timeout=12)

    def close(path):
        with request.urlopen(
            request.Request(url + path, method="DELETE"), timeout=10
        ) as r:
            require(r.status == 200, "WebDriverAgent session did not close")

    with locked(rig.runtime / "tmp/v4-campaign.lock"):
        rig.idle(holds)
        rig.free()
        out.mkdir(mode=0o700)
        lease = Lease(rig, out, holds)

        def guard():
            lease.guard()
            require(
                when(utc()) < when(deadline),
                "campaign limit reached during maintenance",
            )

        tunnel = subprocess.run(
            ["/bin/launchctl", "print", "system/com.trueskate.remotexpc-tunnel"],
            capture_output=True,
            timeout=10,
            check=True,
        )
        require(b"state = running" in tunnel.stdout, "recording tunnel down")
        booking = lease.acquire(
            OWNER, "Check XR2 WDA and helper clock, no recording", 12
        )
        ok = False
        try:
            guard()
            from v4_xctest import confirm

            with connection(cfg, out, require_wda=False) as ep:
                guard()
                require(
                    products(folder, cfg, deadline) == expires, "signed apps changed"
                )
                if replace_apps:
                    install(folder, cfg, out, ep, get, guard)
                if renew_test or replace_apps:
                    guard()
                    refused(get)
                test = confirm(folder, cfg, ep, out, renew_test or replace_apps)
            guard()
            with connection(cfg, out):
                result = probe(cfg, guard, get, post, close)
            guard()
            ok = True
        finally:
            done = lease.release(
                "XR2 services checked" if ok else "XR2 service check stopped"
            )
        key = write(
            out / "working.json",
            dict(
                result,
                expires=expires,
                signed=sha(regular(folder / "signed.json")),
                check=out.name,
                xctest=test,
                token=booking["v4_token"],
                released=done,
            ),
        )
        replace(
            rig.runtime / CURRENT, {"folder": name, "check": out.name, "receipt": key}
        )
        require(ready(rig, deadline), "XR2 service proof failed readback")
        return dict(ready=True, expires=expires, **result)
