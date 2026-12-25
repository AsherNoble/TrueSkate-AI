"""Verify the nested WDA test's own development profile on the paired XR2."""

from __future__ import annotations

import inspect
import json
import plistlib
import subprocess
import tempfile
from pathlib import Path

from v4_runtime import read, regular, require, sha, write
from v4_services import APPS, coverage

PROFILE = "test.mobileprovision"


def check_nested(doc, ent, leaf, team, cfg, deadline):
    expected = team + "." + cfg.runner + ".xctrunner"
    expiry = coverage(doc, team, cfg.runner + ".xctrunner", cfg.udid, deadline)
    require(
        ent["application-identifier"] == expected
        and ent["com.apple.developer.team-identifier"] == team
        and ent["get-task-allow"] is True
        and ent["keychain-access-groups"] == [expected]
        and any(
            group in (expected, team + ".*")
            for group in doc["Entitlements"]["keychain-access-groups"]
        )
        and leaf in doc["DeveloperCertificates"],
        "XCTest profile or certificate mismatch",
    )
    return expiry


def product(folder, cfg, deadline):
    proof = read(folder / "test-profile.json")
    profile = regular(folder / PROFILE)
    require(sha(profile) == proof["sha256"], "changed test profile")
    raw = profile.read_bytes()
    doc = plistlib.loads(raw[raw.index(b"<?xml") : raw.index(b"</plist>") + 8])
    target = folder / APPS[0] / "PlugIns/WebDriverAgentRunner.xctest"
    with tempfile.TemporaryDirectory(dir=folder) as name:
        prefix = Path(name) / "cert"
        result = subprocess.run(
            [
                "/usr/bin/codesign",
                "-d",
                "--extract-certificates=" + str(prefix),
                "--entitlements",
                ":-",
                str(target),
            ],
            capture_output=True,
            check=True,
            timeout=20,
        )
        leaf = regular(Path(str(prefix) + "0")).read_bytes()
    return check_nested(
        doc,
        plistlib.loads(result.stdout),
        leaf,
        read(folder / "signed.json")["team"],
        cfg,
        deadline,
    )


def stage_test(folder, cfg, deadline, catalog, identities):
    from v4_renew import select_profile

    team = read(folder / "signed.json")["team"]
    _, source, _ = select_profile(
        catalog, identities, team, cfg.runner + ".xctrunner", cfg.udid, deadline
    )
    digest = write(folder / PROFILE, regular(source).read_bytes())
    write(folder / "test-profile.json", {"sha256": digest})
    return product(folder, cfg, deadline)


async def ensure(client, raw, allow):
    """Only install the exact verified development profile when absent. Never remove one."""
    import io

    rows = await client.copy_all()
    if any(x.buf == raw for x in rows):
        return "present"
    if not allow:
        raise ValueError("current XCTest profile missing")
    if (await client.install(io.BytesIO(raw)))["Status"] != 0:
        raise RuntimeError("XCTest provisioning failed")
    if not any(x.buf == raw for x in await client.copy_all()):
        raise RuntimeError("XCTest profile not confirmed")
    return "installed"


async def aboard(host, port, device, profile, digest, action):
    import hashlib
    from pathlib import Path

    from pymobiledevice3.remote.remote_service_discovery import (
        RemoteServiceDiscoveryService,
    )
    from pymobiledevice3.services.misagent import MisagentService

    raw = Path(profile).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("changed profile")
    async with RemoteServiceDiscoveryService((host, int(port))) as dev:
        if dev.udid.casefold() != Path(device).read_text().strip().casefold():
            raise ValueError("wrong XR2")
        async with MisagentService(dev) as client:
            return await ensure(client, raw, action == "install")


def confirm(folder, cfg, endpoint, out, allow):
    """Use the release's paired-device environment and keep diagnostics private."""
    src = (
        inspect.getsource(ensure)
        + "\n"
        + inspect.getsource(aboard)
        + """
import asyncio,sys,json
print(json.dumps(dict(status=asyncio.run(aboard(*sys.argv[1:])))))
"""
    )
    identity = read(folder / "test-profile.json")["sha256"]
    with (out / "profile.log").open("xb") as log:
        cmd = [
            cfg.tunnel_python,
            "-IB",
            "-c",
            src,
            *map(str, endpoint),
            cfg.device_id_file,
            str(folder / PROFILE),
            identity,
            "install" if allow else "verify",
        ]
        answer = subprocess.run(
            cmd, stderr=log, stdout=subprocess.PIPE, timeout=60, check=False
        )
    require(answer.returncode == 0, "XR2 test profile unavailable, inspect profile.log")
    status = json.loads(answer.stdout)
    require(
        status
        in (
            [{"status": "present"}, {"status": "installed"}]
            if allow
            else [{"status": "present"}]
        ),
        "no XR2 test profile readback",
    )
    write(out / "test-profile.json", dict(sha256=identity, **status))
    return identity
