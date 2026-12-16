"""Offline synthetic signatures, profiles, app bytes and leases. No external commands."""

import hashlib
import os
import plistlib
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_identity_stage as st
import v4_renew
import v4_runtime as rt
import v4_services as vs
import v4_xctest
from test_v4_runtime import rig
from test_v4_services import date, profile

__all__ = ["rig"]


def library():
    body = st.DIAG_REVISION.encode() + b"/wda/activeAppInfo\0/wda/activeAppIdentity\0"
    raw = bytearray(32 + 152 + 72)
    struct.pack_into("<II", raw, 0, 0xFEEDFACF, 0x100000C)
    struct.pack_into("<II", raw, 16, 2, 152 + 72)
    struct.pack_into("<II16s", raw, 32, 0x19, 152, b"__TEXT")
    struct.pack_into("<I", raw, 32 + 72 + 48, len(raw))
    struct.pack_into("<II16s", raw, 184, 0x19, 72, b"__LINKEDIT")
    struct.pack_into("<Q", raw, 184 + 40, len(raw) + len(body))
    return bytes(raw) + body


@pytest.fixture
def setup(rig, monkeypatch):
    deadline = date(1).isoformat()
    old = rig.evidence / "V4-XR2-verified"
    folder = rig.evidence / ("V4-IDENTITY-" + "e" * 12)
    for p in (folder, old):
        p.mkdir(mode=0o700)
    cfg = SimpleNamespace(runner="app", helper="helper", udid="intended")
    monkeypatch.setattr(st, "config", lambda r: cfg)
    monkeypatch.setattr(st, "LIB_SHA", rt.digest(library()))
    product = old / st.APPS[0]
    app = folder / st.APPS[0]
    entitlements = {}
    signatures = []
    flags = {}
    signed = dict(revision=st.REVISION, team="team", profiles={}, executables={})
    expires = {}
    for name, bundle in zip(st.APPS, (cfg.runner, cfg.helper), strict=True):
        item = old / name
        item.mkdir()
        rt.write(item / "Info.plist", plistlib.dumps(dict(
            CFBundleIdentifier=bundle, CFBundleExecutable=item.stem,
        )))
        doc = plistlib.loads(plistlib.dumps(profile()))
        ent = doc["Entitlements"]
        ent["application-identifier"] = "team." + bundle
        entitlements[name] = ent
        signed["profiles"][name] = rt.write(item / "embedded.mobileprovision", plistlib.dumps(doc))
        signed["executables"][name] = rt.write(item / item.stem, b"original")
        expires[name] = vs.coverage(doc, "team", bundle, cfg.udid, deadline)
    doc = plistlib.loads(plistlib.dumps(profile()))
    key = "team.app.xctrunner"
    doc["Entitlements"].update({"application-identifier": key, "keychain-access-groups": [key]})
    entitlements[st.TEST.name] = doc["Entitlements"]
    entitlements[st.FRAME.name] = {}
    expires["xctest"] = vs.coverage(doc, "team", "app.xctrunner", cfg.udid, deadline)
    tracked = rt.write(old / st.PROFILE, plistlib.dumps(doc))
    rt.write(old / "test-profile.json", {"sha256": tracked})
    (product / st.FRAME).mkdir(parents=True)
    rt.write(product / st.TEST / st.TEST.stem, b"test")
    signed["timing_library"] = rt.write(product / st.LIB, st.REVISION.encode())
    for package in (product, product / st.TEST, product / st.FRAME):
        (package / "_CodeSignature").mkdir()
        rt.write(package / "_CodeSignature/CodeResources", b"signed")
    work = old / ("check-" + "b" * 12)
    work.mkdir()
    lease = rt.Lease(rig, work)
    row = lease.acquire(vs.OWNER, "fixture", 12)
    checked = rt.utc()
    released = lease.release("fixture")
    rt.write(work / "test-profile.json", dict(status="present", sha256=tracked))
    working = dict(
        signed=rt.write(old / "signed.json", signed), revision=st.REVISION,
        token=row["v4_token"], xctest=tracked, check=work.name, released=released,
        checked=checked, replies=5, game=True, idle=True, expires=expires,
    )
    receipt = rt.write(work / "working.json", working)
    rt.write(rig.runtime / vs.CURRENT, dict(folder=old.name, check=work.name, receipt=receipt))

    def run(args, **kwargs):
        assert args[0] == "/usr/bin/codesign"
        target = Path(args[-1])
        assert target.is_relative_to(rig.evidence)
        diagnostic = target.is_relative_to(folder)
        ent = entitlements[target.name]
        if args[1] == "--force":
            assert diagnostic and args[2:4] == ["--sign", hashlib.sha1(b"cert").hexdigest().upper()]
            signatures.append(target)
            if ent:
                assert plistlib.loads(Path(args[args.index("--entitlements") + 1]).read_bytes()) == ent
            if flags.get("fail"):
                raise RuntimeError("signing refused")
            exe = target / target.stem
            rt.replace(exe, exe.read_bytes() + b"signed")
            rt.replace(target / "_CodeSignature/CodeResources", b"new signatures")
            if flags.get("tamper") and target == app:
                rt.replace(app / st.LIB, (app / st.LIB).read_bytes().replace(b"activeAppInfo", b"activeBadInfo"))
        elif args[1] == "-d":
            if args[2].startswith("--extract-certificates="):
                leaf = b"cert"
                if flags.get("bad_leaf") == target:
                    leaf = b"foreign"
                rt.write(Path(args[2].split("=", 1)[1] + "0"), leaf)
            if flags.get("wrong_ent") == target:
                ent = dict(ent, extra=True)
        else:
            assert args[1:4] == ["--verify", "--deep", "--strict"]
        return SimpleNamespace(returncode=int(flags.get("invalid") == target),
                               stdout=plistlib.dumps(ent) if ent else b"")

    for module in (st, vs, v4_renew, v4_xctest):
        monkeypatch.setattr(module, "subprocess", SimpleNamespace(run=run))
    return SimpleNamespace(**locals())


def test_copy_signed_and_verified_under_active_lease(setup):
    s = setup
    original = st._tree(s.product)
    pointer = rt.sha(s.rig.runtime / vs.CURRENT)
    delivered = s.rig.home / "input"
    rt.write(delivered, library())
    assert st.stage(s.rig, s.folder, delivered, s.deadline) == s.old
    assert s.signatures == [s.app / st.FRAME, s.app / st.TEST, s.app]
    assert {p.name for p in s.folder.iterdir()} == {st.APPS[0], "identity-stage.json"}
    assert st._tree(s.product) == original
    assert rt.sha(s.rig.runtime / vs.CURRENT) == pointer
    proof = rt.read(s.folder / st.RECEIPT)
    assert proof["original"]["revision"] == st.REVISION
    assert proof["diagnostic"]["revision"] == st.DIAG_REVISION != st.REVISION
    assert not (s.folder / "signed.json").exists()
    # The staged runner fails the previous build check and passes the promoted one.
    with pytest.raises(rt.Blocked):
        vs.wda_library(s.app, st.REVISION)
    assert vs.wda_library(s.app) == proof["diagnostic"]["timing_library"]
    with pytest.raises(rt.Blocked):
        st.stage(s.rig, s.folder, delivered, s.deadline)
    lease = rt.Lease(s.rig, s.folder)
    lease.acquire("diagnostic", "readback", 10)
    with pytest.raises(rt.Blocked):
        vs.last_verified(s.rig)
    assert st.validate(s.rig, s.folder, s.deadline) == s.old
    assert st.validate_original(s.rig, s.folder, s.deadline) == s.old
    lease.release("readback")
    assert vs.last_verified(s.rig, st.REVISION)[0] == s.old


@pytest.mark.parametrize("change", ["ready", "tamper", "helper", "promoted", "ticket"])
def test_promotion_signs_staged_runner_with_verified_helper(setup, monkeypatch, change):
    s = setup
    delivered = s.rig.home / "input"
    rt.write(delivered, library())
    st.stage(s.rig, s.folder, delivered, s.deadline)
    calls = []
    monkeypatch.setattr(v4_renew, "stage", lambda *args, **kw: calls.append((args, kw)) or "expires")
    monkeypatch.setattr(s.rig, "free", lambda: 70 * 2**30)
    ticket = s.folder.name.removeprefix("V4-IDENTITY-")
    name = "V4-XR2-promoted"
    if change == "tamper":
        rt.replace(s.app / st.LIB, (s.app / st.LIB).read_bytes().replace(b"activeAppInfo", b"activeBadInfo"))
    if change == "helper":
        helper = s.old / st.APPS[1]
        rt.replace(helper / helper.stem, b"changed")
    if change == "promoted":
        monkeypatch.setattr(v4_renew, "PREVIOUS_REVISION", vs.REVISION)
    if change == "ticket":
        ticket = "f" * 12
    if change == "ready":
        assert v4_renew.stage_promoted(s.rig, name, ticket, s.deadline) == "expires"
        (args, kw), = calls
        assert args == (s.rig, s.rig.evidence / name,
                        {st.APPS[0]: s.app, st.APPS[1]: s.old / st.APPS[1]}, s.deadline)
        assert kw["identities"] == {hashlib.sha1(b"cert").hexdigest().upper()}
        with pytest.raises(rt.Blocked, match="signing target"):
            kw["signer"](s.app, "identity")
    else:
        with pytest.raises((rt.Blocked, FileNotFoundError)):
            v4_renew.stage_promoted(s.rig, name, ticket, s.deadline)
        assert not calls and not (s.rig.evidence / name).exists()


@pytest.mark.parametrize("fault", [
    "unsigned", "expired", "public", "symlink", "source_leaf", "framework_leaf",
    "invalid_app", "staged_ent", "sign_failure", "tamper",
])
def test_stage_refusals_leave_no_receipt_or_original_changes(setup, fault):
    s = setup
    raw = library()
    if fault == "symlink":
        (s.product / "link").symlink_to(s.product / st.LIB)
    if fault == "public":
        s.folder.chmod(0o755)
    if fault == "unsigned":
        raw += b"changed"
    if fault == "expired":
        s.deadline = date(-1).isoformat()
    if fault == "source_leaf":
        s.flags["bad_leaf"] = s.product
    if fault == "framework_leaf":
        s.flags["bad_leaf"] = s.app / st.FRAME
    if fault == "invalid_app":
        s.flags["invalid"] = s.app
    if fault == "staged_ent":
        s.flags["wrong_ent"] = s.app / st.TEST
    s.flags.update(fail=fault == "sign_failure", tamper=fault == "tamper")
    with pytest.raises(RuntimeError):
        st.stage(s.rig, s.folder, raw, s.deadline)
    assert not (s.folder / st.RECEIPT).exists()
    assert (s.product / st.LIB).read_bytes() == st.REVISION.encode()
    assert (s.product / s.product.stem).read_bytes() == b"original"
    if fault in {"unsigned", "expired", "public", "symlink", "source_leaf"}:
        assert not s.signatures


@pytest.mark.parametrize("change", [
    "source", "current", "test-profile", "library", "app", "entitlement",
    "hardlink", "profile", "scope", "missing",
])
def test_readback_pins_both_apps_and_rollback_ignores_diagnostic_damage(setup, change):
    s = setup
    st.stage(s.rig, s.folder, library(), s.deadline)
    if change == "source":
        rt.replace(s.product / st.TEST / st.TEST.stem, b"changed")
    elif change == "current":
        path = s.rig.runtime / vs.CURRENT
        rt.replace(path, dict(rt.read(path), extra=True))
    elif change == "test-profile":
        rt.replace(s.old / st.PROFILE, b"changed")
    elif change == "library":
        rt.replace(s.app / st.LIB, library() + b"new signature")
    elif change == "app":
        rt.replace(s.app / s.app.stem, b"changed")
    elif change == "entitlement":
        s.flags["wrong_ent"] = s.app / st.TEST
    elif change == "hardlink":
        os.link(s.app / "Info.plist", s.folder / "other")
    elif change == "profile":
        rt.replace(s.app / "embedded.mobileprovision", b"changed")
    elif change == "scope":
        s.deadline = date(2).isoformat()
    elif change == "missing":
        s.app.rename(s.folder / "damaged")
    with pytest.raises(rt.Blocked):
        st.validate(s.rig, s.folder, s.deadline)
    if change in {"source", "current", "test-profile"}:
        with pytest.raises(rt.Blocked):
            st.validate_original(s.rig, s.folder, s.deadline)
    else:
        assert st.validate_original(s.rig, s.folder, s.deadline) == s.old


@pytest.mark.parametrize("receipt", ["signed", "failed"])
def test_desktop_only_signs_private_copy(setup, monkeypatch, receipt):
    s = setup
    prior = st.subprocess.run

    def desktop(args, **kwargs):
        if args[0] != "/usr/bin/open":
            return prior(args, **kwargs)
        assert args[-1].startswith(str(s.app))
        assert not any("RIG-BOARD" in arg for arg in args)
        compile(args[args.index("-c") + 1], "<desktop>", "exec")
        if receipt == "signed":
            prior(["/usr/bin/codesign", *args[args.index("--force"):]], **kwargs)
        rt.write(Path(args[args.index("--stdout") + 1]), receipt.encode())

    monkeypatch.setattr(st.subprocess, "run", desktop)
    signer = st.desktop_signer(s.rig, s.folder)
    with pytest.raises(rt.Blocked):
        signer(s.product, "invalid")
    if receipt == "signed":
        assert st.stage(s.rig, s.folder, library(), s.deadline, signer=signer) == s.old
        assert s.signatures == [s.app / st.FRAME, s.app / st.TEST, s.app]
    else:
        with pytest.raises(rt.Blocked, match="desktop signing failed"):
            st.stage(s.rig, s.folder, library(), s.deadline, signer=signer)
        assert not (s.folder / st.RECEIPT).exists()
