"""Direct WDA checks for one owner of the isolated XR2 comparison.

The caller proves the RSD target and signed artifacts and owns the lease,
child and restoration journal. This module never launches a runner or app.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from http.client import HTTPConnection
from uuid import UUID

from v4_foreground_check import bounded, idle_request
from v4_runtime import Blocked, regular, require
from v4_services import APPS


def _refused(cfg, guard):
    guard()
    try:
        reply = idle_request(cfg.phone_ip, "/status")
    except ConnectionRefusedError:
        guard()
        return True
    guard()
    # Never poll through an unexpected server, session, timeout or HTTP error.
    _ready(reply, None)
    return False


def require_refusal(cfg, guard):
    require(_refused(cfg, guard), "WDA is still running")


def wait_refusal(cfg, guard):
    """Only a clean idle reply permits another poll after joining our child."""
    deadline = time.monotonic() + 25
    while True:
        # idle_request already has its own four-second wall timer.
        require(time.monotonic() + 4 <= deadline, "WDA teardown not confirmed")
        if _refused(cfg, guard):
            require(time.monotonic() <= deadline, "late WDA refusal")
            return
        time.sleep(.5)


def install(cfg, app, ep, directory, guard):
    """One private log per installation. Never install the helper or retry."""
    require(
        app.name == APPS[0] and app.resolve(strict=True) == app and app.is_dir()
        and directory.resolve(strict=True) == directory and directory.is_dir(),
        "invalid runner or installation directory",
    )
    regular(app / app.stem)
    address, port = ep

    def private(path, flags):
        return os.open(path, flags | os.O_NOFOLLOW, 0o600)

    require_refusal(cfg, guard)
    with open(directory / "installer.log", "xb", opener=private) as log:
        guard()
        try:
            subprocess.run(
                [cfg.tunnel_python, "-m", "pymobiledevice3", "apps", "install",
                 "--rsd", address, str(port), str(app)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                timeout=100, check=True,
            )
        except subprocess.SubprocessError:
            raise Blocked("XR2 runner installation not confirmed") from None
    guard()


def _value(reply, owner):
    require(
        isinstance(reply, dict) and "value" in reply
        and "sessionId" in reply and reply["sessionId"] == owner,
        "unexpected WDA session",
    )
    return reply["value"]


def _ready(reply, owner):
    value = _value(reply, owner)
    require(isinstance(value, dict) and value.get("ready") is True, "WDA not ready")


def _idle(cfg, guard, owner=None):
    # FBSession.kill stops any active recording, and creating a session kills
    # its predecessor. Check ownership and video immediately before both writes.
    def get(path):
        guard()
        return idle_request(cfg.phone_ip, path)

    _ready(get("/status"), owner)
    require(_value(get("/wda/locked"), owner) is False, "XR2 locked")
    require(_value(get("/wda/video"), owner) is None, "XR2 recorder not idle")
    guard()


def _distinct(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "duplicate WDA response field")
    return fields


def _request(cfg, guard, method, path):
    guard()
    headers = {"Connection": "close", "Content-Type": "application/json"}
    body = b'{"capabilities":{"alwaysMatch":{}}}' if method == "POST" else None
    conn = HTTPConnection(cfg.phone_ip, 8100, timeout=12)
    try:
        with bounded(12):
            conn.request(method, path, body=body, headers=headers)
            with conn.getresponse() as response:
                require(response.status == 200, "unexpected WDA session response")
                return json.loads(response.read(), object_pairs_hook=_distinct)
    finally:
        conn.close()


def verify_target(cfg, guard, revision):
    """Check the exact idle timing build via an empty, short-lived session."""
    require(re.fullmatch("[0-9a-f]{40}", revision), "invalid WDA revision")
    _idle(cfg, guard)
    created = _request(cfg, guard, "POST", "/session")
    owned = created.get("sessionId") if isinstance(created, dict) else None
    require(
        isinstance(owned, str) and re.fullmatch("[0-9a-fA-F-]{36}", owned)
        and str(UUID(owned)) == owned.lower()
        and isinstance(created.get("value"), dict)
        and created["value"].get("sessionId") == owned,
        "unconfirmed WDA session creation",
    )
    base = "/session/" + owned
    guard()
    _ready(idle_request(cfg.phone_ip, "/status"), owned)
    try:
        info = _value(_request(cfg, guard, "GET", base + "/wda/actionTiming"), owned)
        require(
            isinstance(info, dict)
            and type(info.get("schema_version")) is int and info["schema_version"] == 1
            and info.get("build_revision") == revision
            and type(info.get("enabled")) in (int, bool) and info["enabled"] == 0,
            "wrong WDA build or active timing",
        )
    finally:
        _idle(cfg, guard, owned)
        closed = _request(cfg, guard, "DELETE", base)
        require(_value(closed, None) is None, "unconfirmed WDA session closure")
        _idle(cfg, guard)
    return {"revision": revision, "idle": True}
