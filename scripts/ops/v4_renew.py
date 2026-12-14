"""Desktop-only renewal of the two registered XR2 builds. Never run during capture.

Run stage() from a signed-in GUI session. Provision the existing app
identifiers in Xcode first. No credentials, identifiers or paths go to stdout.
"""

from __future__ import annotations

from datetime import timezone
import hashlib
from pathlib import Path
import plistlib
import re
import shutil
import subprocess

from v4_eta import when
from v4_runtime import regular, require, sha, utc, write
from v4_services import APPS, REVISION, config, coverage, products, verify_app


def select_profile(candidates, identities, team, bundle, device, deadline):
    """Exact app, team, registered XR2 and signing identity. No wildcard profiles."""
    choices = []
    for profile, doc in candidates:
        ent = doc.get("Entitlements", {})
        if ent.get("application-identifier") != team + "." + bundle:
            continue
        if doc["ExpirationDate"].replace(tzinfo=timezone.utc) <= max(
            when(utc()), when(deadline)
        ):
            continue
        if device.casefold() not in {
            d.casefold() for d in doc.get("ProvisionedDevices", [])
        }:
            continue
        expires = coverage(doc, team, bundle, device, deadline)
        for certificate in doc["DeveloperCertificates"]:
            identity = hashlib.sha1(certificate).hexdigest().upper()
            if identity in identities:
                choices.append((expires, profile, identity))
    require(choices, "missing current XR2 profile with matching identity")
    return max(choices)


def profiles(home):
    catalog = home / "Library/Developer/Xcode/UserData/Provisioning Profiles"
    for profile in sorted(catalog.glob("*.mobileprovision")):
        reply = subprocess.run(
            ["/usr/bin/security", "cms", "-D", "-i", str(regular(profile))],
            capture_output=True,
            timeout=20,
        )
        if reply.returncode == 0:
            yield profile, plistlib.loads(reply.stdout)


def sign(path, identity, *flags):
    subprocess.run(
        [
            "/usr/bin/codesign",
            "--force",
            "--sign",
            identity,
            "--timestamp=none",
            *flags,
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=40,
    )


def stage(rig, folder, originals, deadline):
    """Reuse the already measured, revision-stamped binaries, changing only signatures."""
    require(
        not list(folder.iterdir()) and when(utc()) < when(deadline),
        "nonempty staging or elapsed deadline",
    )
    cfg = config(rig)
    identities = set(
        re.findall(
            r"\b[A-F0-9]{40}\b",
            subprocess.run(
                ["/usr/bin/security", "find-identity", "-v", "-p", "codesigning"],
                capture_output=True,
                check=True,
                text=True,
                timeout=15,
            ).stdout,
        )
    )
    catalog = list(profiles(rig.home))
    entries = []
    for name, bundle in zip(APPS, (cfg.runner, cfg.helper), strict=True):
        source = Path(originals[name])
        require(
            source.name == name
            and source.resolve(strict=True) == source
            and source.is_relative_to(rig.evidence),
            "unexpected original app location",
        )
        ent = verify_app(source, bundle)
        team = ent["com.apple.developer.team-identifier"]
        if name == APPS[0]:
            require(
                any(
                    REVISION.encode() in regular(path).read_bytes()
                    for path in source.glob("PlugIns/*.xctest/WebDriverAgentRunner")
                ),
                "original WDA lacks expected build revision",
            )
        _, profile, identity = select_profile(
            catalog, identities, team, bundle, cfg.udid, deadline
        )
        entries.append((source, bundle, ent, team, profile, identity))
    require(len({entry[3] for entry in entries}) == 1, "different original teams")
    stamp = dict(
        revision=REVISION,
        team=team,
        profiles={},
        executables={},
        sources={},
        signed_at=utc(),
    )
    for source, bundle, ent, _team, profile, identity in entries:
        app = folder / source.name
        shutil.copytree(source, app, symlinks=True)
        shutil.copyfile(regular(profile), regular(app / "embedded.mobileprovision"))
        entitlements = folder / (app.stem + ".plist")
        write(entitlements, plistlib.dumps(ent))
        for pattern in (
            "PlugIns/*.xctest/Frameworks/*",
            "PlugIns/*.xctest",
            "Frameworks/*",
        ):
            for nested in sorted(app.glob(pattern)):
                require(nested.resolve(strict=True) == nested, "aliased nested code")
                sign(nested, identity, "--preserve-metadata=entitlements")
        sign(
            app,
            identity,
            "--entitlements",
            str(entitlements),
            "--generate-entitlement-der",
        )
        require(verify_app(app, bundle) == ent, "changed app entitlements")
        stamp["profiles"][app.name] = sha(regular(app / "embedded.mobileprovision"))
        stamp["executables"][app.name] = sha(regular(app / app.stem))
        stamp["sources"][app.name] = sha(regular(source / app.stem))
    write(folder / "signed.json", stamp)
    return products(folder, cfg, deadline)
