"""Prove XR2 provisioning coverage and signed service identity before dispatch.

The desktop signs a fresh copy of the known products. Only the rig's exclusive
maintenance command can publish a working pair after a live, recorder-free check.
"""

from __future__ import annotations

import os
import plistlib
import re
import subprocess
from datetime import UTC
from pathlib import Path
from types import SimpleNamespace

from v4_device.context import PILOT
from v4_eta import when
from v4_runtime import Blocked, read, regular, released, require, sha, utc

# Promoted after the December 16 pilot: the earlier runner plus a light
# foreground-identity route. Built from WebDriverAgent fork commit e638c8da.
REVISION = "e638c8da897d73666d14159638136f7da7932768"
# The runner it replaced. Only the promotion and the temporary-swap tools read it.
PREVIOUS_REVISION = "ae50404aac12d9f8c41f6c3fa8776e97975eaef5"
APPS = ("WebDriverAgentRunner-Runner.app", "TouchTimeline.app")
OWNER = "codex V4 XR2 service check"
CURRENT = "tmp/v4-xr2-services.json"


def config(rig):
    from dotenv import dotenv_values

    cmd = read(
        rig.evidence
        / PILOT
        / "inbound-load-and-pilot-01/third-capture-transaction/command.json"
    )

    def opt(key):
        require(cmd.count(key) == 1, "missing or duplicate XR2 configuration")
        return cmd[cmd.index(key) + 1]

    device = Path("/usr/local/libexec/trueskate/xr2.udid")
    udid = regular(device).read_text().strip()
    require(
        udid
        and udid.casefold()
        == dotenv_values(rig.runtime / ".env", interpolate=False)[
            "IPHONE_XR2_UDID"
        ].casefold(),
        "XR2 registration changed",
    )
    return SimpleNamespace(
        rsd=None,
        phone_ip=opt("--phone-ip"),
        runner=opt("--runner"),
        helper=opt("--marker-helper"),
        tunnel_python=opt("--tunnel-python"),
        device_id_file=str(device),
        udid=udid,
    )


def wda_library(app, revision=REVISION):
    binary = regular(
        app
        / "PlugIns/WebDriverAgentRunner.xctest/Frameworks/WebDriverAgentLib.framework/WebDriverAgentLib"
    )
    require(
        revision.encode() in binary.read_bytes(),
        "WDA timing framework lacks expected build revision",
    )
    return sha(binary)


def verify_app(app, bundle):
    result = subprocess.run(
        ["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app)],
        timeout=30,
        capture_output=True,
        check=False,
    )
    require(result.returncode == 0, "invalid app signature")
    info = plistlib.loads(regular(app / "Info.plist").read_bytes())
    require(
        info["CFBundleIdentifier"] == bundle and info["CFBundleExecutable"] == app.stem,
        "wrong XR2 product",
    )
    raw = subprocess.run(
        ["/usr/bin/codesign", "-d", "--entitlements", ":-", str(app)],
        timeout=20,
        capture_output=True,
        check=True,
    )
    ent = plistlib.loads(raw.stdout)
    team = ent["com.apple.developer.team-identifier"]
    require(
        team
        and ent["application-identifier"] == team + "." + bundle
        and ent["get-task-allow"] is True,
        "wrong development signer",
    )
    return ent


def coverage(doc, team, bundle, udid, deadline):
    ent = doc["Entitlements"]
    expires = doc["ExpirationDate"].replace(tzinfo=UTC)
    require(
        doc["TeamIdentifier"] == doc["ApplicationIdentifierPrefix"] == [team]
        and ent["com.apple.developer.team-identifier"] == team
        and ent["application-identifier"] == team + "." + bundle
        and ent["get-task-allow"] is True
        and doc["DeveloperCertificates"]
        and udid.casefold() in {d.casefold() for d in doc["ProvisionedDevices"]}
        and doc["CreationDate"].replace(tzinfo=UTC) <= when(utc())
        and expires > max(when(utc()), when(deadline)),
        "WebDriverAgent or helper profile missing, expired, or does not cover XR2 through the deadline",
    )
    return expires.isoformat()


def products(folder, cfg, deadline, revision=REVISION):
    """Read the same profiles the desktop verified, without SSH keychain access."""
    proof = read(folder / "signed.json")
    require(
        proof["revision"] == revision and set(proof["profiles"]) == set(APPS),
        "unexpected XR2 release",
    )
    require(
        wda_library(folder / APPS[0], revision) == proof["timing_library"],
        "changed WDA timing framework",
    )
    result = {}
    for name, bundle in zip(APPS, (cfg.runner, cfg.helper), strict=True):
        app = folder / name
        ent = verify_app(app, bundle)
        profile = regular(app / "embedded.mobileprovision")
        require(
            sha(profile) == proof["profiles"][name]
            and sha(regular(app / app.stem)) == proof["executables"][name]
            and ent["com.apple.developer.team-identifier"] == proof["team"],
            "signed XR2 product changed",
        )
        raw = profile.read_bytes()
        begin = raw.index(b"<?xml")
        doc = plistlib.loads(raw[begin : raw.index(b"</plist>", begin) + 8])
        result[name] = coverage(doc, proof["team"], bundle, cfg.udid, deadline)
    from v4_xctest import product

    result["xctest"] = product(folder, cfg, deadline)
    return result


def location(rig, name):
    require(
        re.fullmatch(r"V4-XR2-[a-zA-Z0-9-]{1,64}", name), "invalid XR2 evidence name"
    )
    path = rig.evidence / name
    require(
        path.resolve(strict=True) == path
        and path.is_dir()
        and path.stat().st_uid == os.getuid()
        and not path.stat().st_mode & 0o077,
        "require a private XR2 evidence directory",
    )
    return path


OTHER_BUILD = "XR2 services verified for another build"


def last_verified(rig, revision=REVISION):
    """Follow the current receipt, including the original per-pair format."""
    head = read(rig.runtime / CURRENT)
    folder = location(rig, head["folder"])
    base = folder
    if "check" in head:
        require(
            re.fullmatch(r"check-[0-9a-f]{12}", head["check"]), "invalid check location"
        )
        base = folder / head["check"]
    receipt = read(base / "working.json", head["receipt"])
    require(
        "check" not in head or head["check"] == receipt["check"],
        "different check owner",
    )
    work = folder / receipt["check"]
    require(
        work.parent == folder and re.fullmatch(r"check-[0-9a-f]{12}", work.name),
        "unknown XR2 service check",
    )
    done = released(rig, work, OWNER, receipt["token"])
    test = read(work / "test-profile.json")
    require(
        test["status"] in ("present", "installed")
        and test["sha256"]
        == receipt["xctest"]
        == read(folder / "test-profile.json")["sha256"],
        "unverified XCTest profile",
    )
    require(
        receipt["released"] == done
        and when(read(work / "rig-lease.json")["earliest"])
        <= when(receipt["checked"])
        <= when(done)
        and receipt["signed"] == sha(regular(folder / "signed.json"))
        and receipt["idle"] is True
        and receipt["replies"] >= 5
        and receipt["game"] is True,
        "missing XR2 service verification",
    )
    require(receipt["revision"] == revision, OTHER_BUILD)
    return folder, receipt


def ready(rig, deadline, revision=REVISION):
    if not os.path.lexists(rig.runtime / CURRENT):
        return False
    try:
        folder, receipt = last_verified(rig, revision)
    except Blocked as e:
        # A fully verified older build is simply not ready for this release.
        if str(e) != OTHER_BUILD:
            raise
        return False
    if min(map(when, receipt["expires"].values())) <= max(when(utc()), when(deadline)):
        return False
    return products(folder, config(rig), deadline, revision) == receipt["expires"]
