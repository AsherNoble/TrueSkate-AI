"""XR2 renewal and readiness, entirely synthetic. No external connections."""

import hashlib
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from urllib import error

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt
import v4_service_check as check
import v4_services as vs
from test_v4_runtime import rig
from v4_renew import select_profile

# Imported fixtures must remain visible to pytest.
__all__ = ["rig"]


def date(hours):
    return datetime.now(UTC) + timedelta(hours=hours)


def profile(hours=48):
    return {
        "TeamIdentifier": ["team"],
        "ApplicationIdentifierPrefix": ["team"],
        "ProvisionedDevices": ["intended"],
        "DeveloperCertificates": [b"cert"],
        "ExpirationDate": date(hours).replace(tzinfo=None),
        "CreationDate": date(-1).replace(tzinfo=None),
        "Entitlements": {
            "application-identifier": "team.app",
            "com.apple.developer.team-identifier": "team",
            "get-task-allow": True,
        },
    }


def test_revision_must_be_in_the_live_framework_not_the_debug_symbols(tmp_path):
    plugin = tmp_path / "PlugIns/WebDriverAgentRunner.xctest"
    binary = plugin / "Frameworks/WebDriverAgentLib.framework/WebDriverAgentLib"
    binary.parent.mkdir(parents=True)
    rt.write(plugin / "WebDriverAgentRunner", vs.REVISION.encode())
    rt.write(binary, b"unknown")
    with pytest.raises(rt.Blocked):
        vs.wda_library(tmp_path)
    digest = rt.replace(binary, b"live:" + vs.REVISION.encode())
    assert vs.wda_library(tmp_path) == digest


def test_separate_test_bundle_profile_requires_matching_code_and_certificate():
    from v4_xctest import check_nested

    cfg = SimpleNamespace(runner="app", udid="intended")
    doc = profile()
    doc["Entitlements"].update(
        {
            "application-identifier": "team.app.xctrunner",
            "keychain-access-groups": ["team.*"],
        }
    )
    ent = dict(
        doc["Entitlements"], **{"keychain-access-groups": ["team.app.xctrunner"]}
    )
    expiry = check_nested(doc, ent, b"cert", "team", cfg, date(12).isoformat())
    assert expiry
    for who, cert in (
        (ent, b"other"),
        (dict(ent, **{"application-identifier": "team.app"}), b"cert"),
        (dict(ent, **{"keychain-access-groups": ["other"]}), b"cert"),
    ):
        with pytest.raises(rt.Blocked):
            check_nested(doc, who, cert, "team", cfg, date(12).isoformat())


def test_profile_install_is_exact_idempotent_and_requires_on_device_readback():
    import asyncio

    from v4_xctest import ensure

    class Device:
        def __init__(self):
            self.rows = [SimpleNamespace(buf=b"expired")]
            self.calls = 0

        async def copy_all(self):
            return list(self.rows)

        async def install(self, data):
            self.calls += 1
            self.rows.append(SimpleNamespace(buf=data.read()))
            return {"Status": 0}

    client = Device()
    with pytest.raises(ValueError):
        asyncio.run(ensure(client, b"fresh", False))
    assert client.calls == 0
    assert asyncio.run(ensure(client, b"fresh", True)) == "installed"
    for allow in (True, False):
        assert asyncio.run(ensure(client, b"fresh", allow)) == "present"
    assert client.calls == 1 and [x.buf for x in client.rows] == [b"expired", b"fresh"]

    async def lost(data):
        return {"Status": 0}

    client.install = lost
    with pytest.raises(RuntimeError):
        asyncio.run(ensure(client, b"other", True))


def test_profile_selection_needs_cert_and_device_through_deadline():
    ident = hashlib.sha1(b"cert").hexdigest().upper()
    docs = [
        ("stale", profile(-1)),
        ("valid", profile()),
        ("short", profile(11)),
        ("other", dict(profile(72), ProvisionedDevices=["other"])),
    ]

    def select(source, keys):
        return select_profile(
            source, keys, "team", "app", "INTENDED", date(12).isoformat()
        )

    assert select(docs, [ident])[1:] == ("valid", ident)
    for source, keys in ((docs, []), (docs[2:], [ident]), (docs, ["foreign"])):
        with pytest.raises(rt.Blocked):
            select(source, keys)


@pytest.mark.parametrize(
    "change",
    ["team", "bundle", "wildcard", "device", "expires", "future", "distribution"],
)
def test_coverage_is_exact(change):
    doc = profile()
    if change in ("wildcard", "bundle"):
        doc["Entitlements"]["application-identifier"] = "team." + (
            "*" if change == "wildcard" else "other"
        )
    if change == "team":
        doc["TeamIdentifier"] = ["other"]
    if change == "future":
        doc["CreationDate"] = date(1).replace(tzinfo=None)
    if change == "distribution":
        doc["Entitlements"]["get-task-allow"] = False
    if change == "expires":
        doc = profile(4)
    if change == "device":
        doc["ProvisionedDevices"] = ["other"]
    with pytest.raises(rt.Blocked):
        vs.coverage(doc, "team", "app", "intended", date(12).isoformat())


def test_ready_requires_two_launch_proofs_and_real_release(rig, monkeypatch):
    deadline = date(12).isoformat()
    assert not vs.ready(rig, deadline)
    folder = rig.evidence / "V4-XR2-test"
    folder.mkdir(mode=0o700)
    work = folder / "check-000000000000"
    work.mkdir()
    lease = rt.Lease(rig, work)
    row = lease.acquire(vs.OWNER, "test", 5)
    start = rt.utc()
    done = lease.release("tested")
    expires = {app: date(24).isoformat() for app in vs.APPS}
    monkeypatch.setattr(vs, "config", lambda r: None)
    monkeypatch.setattr(vs, "products", lambda *args: expires)
    rt.write(folder / "test-profile.json", {"sha256": "current"})
    rt.write(work / "test-profile.json", {"sha256": "current", "status": "present"})
    body = {
        "xctest": "current",
        "signed": rt.write(folder / "signed.json", {}),
        "token": row["v4_token"],
        "released": done,
        "check": work.name,
        "checked": start,
        "revision": vs.REVISION,
        "game": True,
        "idle": True,
        "replies": 5,
        "expires": expires,
    }

    def put(data):
        key = rt.replace(folder / "working.json", data)
        rt.replace(rig.runtime / vs.CURRENT, {"folder": folder.name, "receipt": key})

    put(body)
    assert vs.ready(rig, deadline)
    assert not vs.ready(rig, date(48).isoformat())
    for update in (
        {"xctest": "expired"},
        {"replies": 4},
        {"game": False},
        {"idle": False},
        {"token": "other"},
        {"signed": "changed"},
    ):
        put(dict(body, **update))
        with pytest.raises(rt.Blocked):
            vs.ready(rig, deadline)
    # A fully proven other build is not ready, and is ready only for its own build.
    put(dict(body, revision=vs.PREVIOUS_REVISION))
    assert not vs.ready(rig, deadline)
    with pytest.raises(rt.Blocked, match="another build"):
        vs.last_verified(rig)
    put(dict(body, revision=vs.PREVIOUS_REVISION, replies=4))
    with pytest.raises(rt.Blocked, match="missing XR2 service verification"):
        vs.ready(rig, deadline)
    put(body)
    # Repeated service checks have their own immutable receipts.
    proof = rt.write(work / "working.json", body)
    head = {"folder": folder.name, "check": work.name, "receipt": proof}
    rt.replace(rig.runtime / vs.CURRENT, head)
    assert vs.ready(rig, deadline)
    assert rt.read(folder / "working.json") == body
    for wrong in ("../other", "check-1234"):
        rt.replace(rig.runtime / vs.CURRENT, dict(head, check=wrong))
        with pytest.raises(rt.Blocked):
            vs.ready(rig, deadline)
    rt.replace(rig.runtime / vs.CURRENT, head)
    rig.stop.touch()
    with pytest.raises(rt.Blocked):
        vs.ready(rig, deadline)


@pytest.mark.parametrize(
    "reply",
    [
        {"value": {"ready": True}},
        {"value": {"ready": False}},
        TimeoutError(),
        error.URLError(TimeoutError()),
        error.URLError("lost"),
    ],
)
def test_running_or_uncertain_wda_never_replaced(reply):
    def get(path):
        assert path == "/status"
        if isinstance(reply, Exception):
            raise reply
        return reply

    with pytest.raises(rt.Blocked):
        check.refused(get)


@pytest.mark.parametrize(
    "value,accepted",
    [
        (0, True),
        (False, True),
        (1, False),
        (True, False),
        (None, False),
        ("", False),
        ("0", False),
        (0.0, False),
        ([], False),
    ],
)
def test_signed_wda_boxes_disabled_timing_as_integer_zero(value, accepted):
    info = {"schema_version": 1, "build_revision": vs.REVISION, "enabled": value}
    assert check.timing_idle(info) is accepted
    assert not check.timing_idle(dict(info, schema_version=True))
    assert not check.timing_idle(dict(info, build_revision="unversioned"))


def test_refused_socket_is_positive_evidence():
    def get(path):
        raise error.URLError(ConnectionRefusedError())

    check.refused(get)


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "session",
        "timing",
        "clock",
        "locked",
        "recording",
        "foreground",
        "revision",
    ],
)
def test_live_checks_without_recording_or_gestures(case):
    cfg = SimpleNamespace(helper="helper", runner="runner", phone_ip="synthetic")
    events = []
    app = check.GAME if case != "foreground" else "unexpected"
    owned = "other" if case == "session" else None

    def get(path):
        if path == "/status":
            return {"value": {"ready": True}, "sessionId": owned}
        if path == "/wda/video":
            return {"value": 123 if case == "recording" else None}
        if path == "/wda/locked":
            return {"value": case == "locked"}
        if path == "/wda/activeAppInfo":
            return {"value": {"bundleId": app}}
        assert path == "/session/owned/wda/actionTiming"
        return {
            "value": {
                "schema_version": 1,
                "enabled": case == "timing",
                "build_revision": vs.REVISION if case != "revision" else "other",
            }
        }

    def post(path, params):
        nonlocal app, owned
        events.append(path)
        if path == "/session":
            owned = "owned"
            return {"value": {"sessionId": owned}}
        assert path in [
            "/session/owned/wda/apps/" + x for x in ("terminate", "launch", "activate")
        ]
        if not path.endswith("terminate"):
            app = params["bundleId"]

    def measure(ip, run, token, guard):
        assert app == "helper" and len(token) == 64 and run.startswith("v4-check-")
        return 3 if case == "clock" else 5

    def probe():
        return check.probe(cfg, lambda: None, get, post, events.append, measure)

    if case == "ok":
        assert probe()["replies"] == 5
    else:
        with pytest.raises(rt.Blocked):
            probe()
    if case in ("session", "locked", "recording", "foreground"):
        assert not events
    else:
        assert events[-1] == "/session/owned" and app == check.GAME
        if case in ("timing", "revision"):
            assert events == ["/session", "/session/owned"]


@pytest.mark.parametrize(
    "change", ["ready", "hold", "busy", "source", "duplicate", "path", "revision"]
)
def test_gui_stages_only_the_last_unchanged_pair(rig, monkeypatch, change):
    import v4_renew as renew

    src = rig.evidence / "V4-XR2-current"
    src.mkdir(mode=0o700)
    hashes = {}
    for name in vs.APPS:
        app = src / name
        app.mkdir()
        hashes[name] = rt.write(app / app.stem, b"original")
    stamp = {
        "revision": vs.REVISION if change != "revision" else "other",
        "timing_library": "library",
        "executables": hashes,
    }
    pin = rt.write(src / "signed.json", stamp)
    monkeypatch.setattr(renew, "last_verified", lambda _: (src, {"signed": pin}))
    monkeypatch.setattr(renew, "wda_library", lambda _: "library")
    monkeypatch.setattr(rig, "free", lambda: 70 * 2**30)
    calls = []
    monkeypatch.setattr(renew, "stage", lambda *args: calls.append(args))
    deadline = date(7).isoformat()
    name = "V4-XR2-fresh"
    if change == "hold":
        rig.stop.touch()
    if change == "busy":
        rig.marker.touch()
    if change == "source":
        app = src / vs.APPS[0]
        rt.replace(app / app.stem, b"unverified")
    if change == "duplicate":
        name = src.name
    if change == "path":
        name = "V4-XR2-../other"
    if change == "ready":
        renew.stage_current(rig, name, deadline)
        assert calls == [
            (rig, rig.evidence / name, {app: src / app for app in vs.APPS}, deadline)
        ]
        assert (rig.evidence / name).stat().st_mode & 0o077 == 0
    else:
        with pytest.raises((rt.Blocked, FileExistsError)):
            renew.stage_current(rig, name, deadline)
        assert not calls


def test_plain_profiles_read_the_signed_plist_without_security(rig):
    import plistlib

    import v4_renew as renew

    catalog = rig.home / "Library/Developer/Xcode/UserData/Provisioning Profiles"
    catalog.mkdir(parents=True)
    doc = profile()
    rt.write(catalog / "a.mobileprovision", b"\x30\x80cms" + plistlib.dumps(doc) + b"\x00sig")
    rt.write(catalog / "ignored.txt", b"not a profile")
    (found, parsed), = renew.plain_profiles(rig.home)
    assert found.name == "a.mobileprovision" and parsed == plistlib.loads(plistlib.dumps(doc))
