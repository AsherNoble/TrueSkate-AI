"""Prepare a private XR2 diagnostic copy. No installation or service publication.

The desktop caller owns the campaign lock and checks idle before and after
staging. Readback can run under the separate maintenance booking.
"""

from __future__ import annotations

import hashlib
import os
import plistlib
import re
import shutil
import stat
import struct
import subprocess
import tempfile
from pathlib import Path

from v4_eta import when
from v4_renew import sign
from v4_runtime import digest, encode, read, regular, require, sha, utc, write
from v4_services import (
    APPS, CURRENT, config, last_verified, location, products, verify_app,
)
# The temporary swap compares against the runner the promotion replaced.
from v4_services import PREVIOUS_REVISION as REVISION
from v4_xctest import PROFILE, check_nested

DIAG_REVISION = "e638c8da897d73666d14159638136f7da7932768"
LIB_SHA = "8625dd1e8e45568f3c5ce2b9c4f0d5bea8e96fed5e774d410c51d79a81e860f0"
TEST = Path("PlugIns/WebDriverAgentRunner.xctest")
FRAME = TEST / "Frameworks/WebDriverAgentLib.framework"
LIB = FRAME / "WebDriverAgentLib"
RECEIPT = "identity-stage.json"


def _private(rig, folder):
    require(
        folder.parent == rig.evidence
        and re.fullmatch(r"V4-IDENTITY-[0-9a-f]{12}", folder.name)
        and folder.resolve(strict=True) == folder and folder.is_dir()
        and folder.stat().st_uid == os.getuid() and not folder.stat().st_mode & 0o077,
        "private diagnostic evidence directory required",
    )


def _tree(app, *, copy=False):
    require(app.is_dir() and app.resolve(strict=True) == app, "invalid runner directory")
    files = {}
    for item in app.rglob("*"):
        mode = item.lstat().st_mode
        require(stat.S_ISREG(mode) or stat.S_ISDIR(mode), "link or special app member")
        if stat.S_ISREG(mode):
            require(not copy or item.stat().st_nlink == 1, "shared diagnostic app member")
            files[item.relative_to(app).as_posix()] = [stat.S_IMODE(mode), sha(regular(item))]
    return files


def _signature(package, scratch):
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        prefix = Path(tmp) / "leaf"
        result = subprocess.run(
            [
                "/usr/bin/codesign", "-d", "--extract-certificates=" + str(prefix),
                "--entitlements", ":-", str(package),
            ],
            capture_output=True, check=True, timeout=20,
        )
        leaf = regular(Path(str(prefix) + "0")).read_bytes()
    require(leaf, "missing signer certificate")
    return leaf, plistlib.loads(result.stdout) if result.stdout.strip() else {}


def _profile(path):
    raw = regular(path).read_bytes()
    return plistlib.loads(raw[raw.index(b"<?xml") : raw.index(b"</plist>") + 8])


def _identity(app, old, cfg, deadline, scratch):
    """Both signatures and the registered device must match the original profiles."""
    outer = verify_app(app, cfg.runner)
    team = outer["com.apple.developer.team-identifier"]
    leaf, ent = _signature(app, scratch)
    nested, test = _signature(app / TEST, scratch)
    fw, frame = _signature(app / FRAME, scratch)
    require(
        ent == outer and leaf == nested == fw
        and leaf in _profile(app / "embedded.mobileprovision")["DeveloperCertificates"],
        "unexpected XR2 signer or app entitlements",
    )
    check_nested(_profile(old / PROFILE), test, leaf, team, cfg, deadline)
    return leaf, (frame, test, outer)


def _source(rig, folder, deadline):
    # last_verified() checked the released service booking before staging.
    # Pin that exact pointer and receipt without asking a now-leased rig to be idle.
    current = rig.runtime / CURRENT
    key = sha(regular(current))
    head = read(current, key)
    old = location(rig, head["folder"])
    base = old
    if "check" in head:
        require(re.fullmatch(r"check-[0-9a-f]{12}", head["check"]), "invalid check")
        base = old / head["check"]
    working = read(base / "working.json", head["receipt"])
    signed = read(old / "signed.json", working["signed"])
    cfg = config(rig)
    require(
        working["revision"] == signed["revision"] == REVISION
        and working["xctest"] == sha(regular(old / PROFILE))
        and products(old, cfg, deadline, REVISION) == working["expires"],
        "original service proof changed",
    )
    app = old / APPS[0]
    tree = _tree(app)
    signer = _identity(app, old, cfg, deadline, folder)
    require(sha(current) == key, "original service pointer changed")
    pins = dict(
        folder=old.name, current=key, working=head["receipt"], signed=working["signed"],
        revision=REVISION, test_profile=working["xctest"], signer=digest(signer[0]),
        runner=digest(encode(tree)),
    )
    return old, cfg, pins, tree, signer


def _payload(raw):
    """Signing rewrites the Mach-O header and link edit. Pin executable and data bytes."""
    require(len(raw) >= 32 and struct.unpack_from("<II", raw) == (0xFEEDFACF, 0x100000C),
            "expected arm64 framework")
    count, size = struct.unpack_from("<II", raw, 16)
    pos = 32
    start = end = 0
    for _ in range(count):
        cmd, length = struct.unpack_from("<II", raw, pos)
        require(8 <= length <= len(raw) - pos, "invalid load command")
        if cmd == 0x19:  # LC_SEGMENT_64
            name = raw[pos + 8 : pos + 24].rstrip(b"\0")
            if name == b"__TEXT":
                require(length >= 152, "missing text section")
                start = struct.unpack_from("<I", raw, pos + 72 + 48)[0]
            if name == b"__LINKEDIT":
                end = struct.unpack_from("<Q", raw, pos + 40)[0]
        pos += length
    require(pos == 32 + size and pos <= start < end <= len(raw), "invalid code bounds")
    body = raw[start:end]
    require(
        DIAG_REVISION.encode() in body and REVISION.encode() not in body
        and b"/wda/activeAppIdentity" in body and b"/wda/activeAppInfo" in body,
        "wrong foreground diagnostic build",
    )
    return digest(body)


def _diagnostic(folder, deadline, source, payload):
    old, cfg, _, original, signer = source
    app = folder / APPS[0]
    tree = _tree(app, copy=True)
    mutable = {app.stem, str(TEST / TEST.stem), str(LIB)}
    mutable.update(str(p / "_CodeSignature/CodeResources") for p in (Path(), TEST, FRAME))
    require(
        tree.keys() == original.keys()
        and all(tree[k] == original[k] for k in tree if k not in mutable)
        and _payload(regular(app / LIB).read_bytes()) == payload
        and _identity(app, old, cfg, deadline, folder) == signer,
        "diagnostic code, signer, profile or resources changed",
    )
    return dict(
        revision=DIAG_REVISION, input_sha256=LIB_SHA, payload=payload,
        timing_library=tree[str(LIB)][1], runner=digest(encode(tree)),
    )


def desktop_signer(rig, folder, allowed=None):
    """Keep board access in the controller. Only codesign needs the login keychain."""
    app = folder / APPS[0]
    allowed = allowed or (lambda package: package in (app / FRAME, app / TEST, app))

    def desktop(package, identity, *flags):
        require(allowed(package)
                and package.resolve(strict=True) == package, "unexpected signing target")
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            scratch = Path(temp)
            script = (
                "import subprocess,sys\n"
                "subprocess.run(['/usr/bin/codesign',*sys.argv[1:]],check=True,timeout=40)\n"
                "print('signed')"
            )
            output = scratch / "result"
            subprocess.run(
                ["/usr/bin/open", "-W", "-n", str(rig.runtime / "staging/gui_run/gui_run.app"),
                 "--stdout", str(output), "--stderr", str(scratch / "error"), "--args",
                 str(rig.runtime / ".venv/bin/python"), "-IBu", "-c", script,
                 "--force", "--sign", identity, "--timestamp=none", *flags, str(package)],
                capture_output=True, check=True, timeout=60,
            )
            require(regular(output).read_text().strip() == "signed", "desktop signing failed")

    return desktop


def stage(rig, folder, binary, deadline, *, signer=sign):
    """Copy the verified baseline, sign inside-out, never change CURRENT."""
    _private(rig, folder)
    require(not any(folder.iterdir()) and when(utc()) < when(deadline), "staging refused")
    raw = binary if isinstance(binary, bytes) else regular(Path(binary)).read_bytes()
    require(digest(raw) == LIB_SHA, "unrecognized diagnostic library")
    payload = _payload(raw)
    old, working = last_verified(rig, REVISION)
    source = _source(rig, folder, deadline)
    require(source[0] == old and source[2]["signed"] == working["signed"],
            "different service release")
    app = folder / APPS[0]
    shutil.copytree(old / APPS[0], app, symlinks=True)
    require(_tree(app, copy=True) == source[3], "copy differs from verified source")
    lib = app / LIB
    mode, expected = source[3][str(LIB)]
    write(lib, raw, previous=expected)
    lib.chmod(mode)
    leaf, entitlements = source[4]
    identity = hashlib.sha1(leaf).hexdigest().upper()  # codesign identity selector
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for package, ent in zip((app / FRAME, app / TEST, app), entitlements, strict=True):
            flags = []
            if ent:
                path = Path(tmp) / (package.name + ".plist")
                write(path, plistlib.dumps(ent))
                flags = ["--entitlements", str(path), "--generate-entitlement-der"]
            require(when(utc()) < when(deadline), "staging expired")
            signer(package, identity, *flags)
    diag = _diagnostic(folder, deadline, source, payload)
    require(_source(rig, folder, deadline)[2] == source[2], "original changed during signing")
    write(folder / RECEIPT, dict(
        folder=folder.name, deadline=deadline, original=source[2], diagnostic=diag,
    ))
    return old


def _readback(rig, folder, deadline):
    _private(rig, folder)
    proof = read(folder / RECEIPT)
    source = _source(rig, folder, deadline)
    require(proof["folder"] == folder.name and proof["original"] == source[2],
            "different original or staging folder")
    return proof, source


def validate_original(rig, folder, deadline):
    """Rollback remains possible even if the diagnostic app is corrupt or gone."""
    return _readback(rig, folder, deadline)[1][0]


def validate(rig, folder, deadline):
    """Verify the staged comparison and the exact signed rollback source."""
    proof, source = _readback(rig, folder, deadline)
    diag = proof["diagnostic"]
    require(
        when(utc()) < when(deadline) <= when(proof["deadline"])
        and _diagnostic(folder, deadline, source, diag["payload"]) == diag,
        "invalid or expired diagnostic stage",
    )
    return source[0]
