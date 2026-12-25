"""Desktop-only renewal of the two registered XR2 builds. Never run during capture.

Run in a signed-in GUI session against a pinned campaign. Provision the
existing app identifiers in Xcode first. No credentials, identifiers or paths go to stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import plistlib
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

if __name__ == "__main__" and sys.flags.isolated:
    release = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(release / "scripts/ops"), str(release / "src")]

from v4_eta import when
from v4_runtime import Rig, locked, read, regular, require, sha, utc, write
from v4_services import (
    APPS,
    PREVIOUS_REVISION,
    REVISION,
    config,
    coverage,
    last_verified,
    location,
    products,
    verify_app,
    wda_library,
)


def select_profile(candidates, identities, team, bundle, device, deadline):
    """Exact app, team, registered XR2 and signing identity. No wildcard profiles."""
    choices = []
    for profile, doc in candidates:
        ent = doc.get("Entitlements", {})
        if ent.get("application-identifier") != team + "." + bundle:
            continue
        if doc["ExpirationDate"].replace(tzinfo=UTC) <= max(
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
            check=False,
        )
        if reply.returncode == 0:
            yield profile, plistlib.loads(reply.stdout)


def plain_profiles(home):
    """Over SSH security cannot decode profiles. Read the signed plist; the phone checks it."""
    from v4_identity_stage import _profile

    catalog = home / "Library/Developer/Xcode/UserData/Provisioning Profiles"
    for profile in sorted(catalog.glob("*.mobileprovision")):
        yield profile, _profile(profile)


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


def stage(rig, folder, originals, deadline, *, signer=sign, identities=None, catalog=None):
    """Reuse the already measured, revision-stamped binaries, changing only signatures."""
    require(
        not list(folder.iterdir()) and when(utc()) < when(deadline),
        "nonempty staging or elapsed deadline",
    )
    cfg = config(rig)
    identities = identities or set(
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
    catalog = list(catalog or profiles(rig.home))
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
            wda_library(source)
        _, profile, identity = select_profile(
            catalog, identities, team, bundle, cfg.udid, deadline
        )
        entries.append((source, bundle, ent, team, profile, identity))
    require(len({entry[3] for entry in entries}) == 1, "different original teams")
    stamp = {
        "revision": REVISION,
        "team": team,
        "profiles": {},
        "executables": {},
        "sources": {},
        "signed_at": utc(),
    }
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
                signer(nested, identity, "--preserve-metadata=entitlements")
        signer(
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
    stamp["timing_library"] = wda_library(folder / APPS[0])
    write(folder / "signed.json", stamp)
    from v4_xctest import stage_test

    stage_test(folder, cfg, deadline, catalog, identities)
    return products(folder, cfg, deadline)


def stage_current(rig, name, deadline):
    """Prepare a fresh pair from the last live-verified binaries. No device writes."""
    require(
        re.fullmatch(r"V4-XR2-[a-zA-Z0-9-]{1,64}", name), "invalid service directory"
    )
    with locked(rig.runtime / "tmp/v4-campaign.lock"):
        rig.idle()
        rig.free()
        old, receipt = last_verified(rig)
        stamp = read(old / "signed.json", receipt["signed"])
        apps = {app: old / app for app in APPS}
        require(
            stamp["revision"] == REVISION
            and wda_library(apps[APPS[0]]) == stamp["timing_library"]
            and all(
                sha(regular(path / path.stem)) == stamp["executables"][key]
                for key, path in apps.items()
            ),
            "last verified apps changed",
        )
        destination = rig.evidence / name
        destination.mkdir(mode=0o700)
        rig.idle()
        return stage(rig, location(rig, name), apps, deadline)


def stage_promoted(rig, name, ticket, deadline):
    """Sign the staged identity runner and the verified helper as the service pair.

    One promotion from the previous runner. No device writes; install-services
    then installs and proves the pair live. Runs over SSH: SSH cannot reach the
    login keychain and the desktop session cannot read the rig board, so only
    codesign runs on the desktop, with the signer of the verified pair.
    """
    from v4_identity_stage import RECEIPT, _signature, desktop_signer, validate

    require(
        re.fullmatch(r"V4-XR2-[a-zA-Z0-9-]{1,64}", name)
        and re.fullmatch(r"[0-9a-f]{12}", ticket),
        "invalid service directory or ticket",
    )
    with locked(rig.runtime / "tmp/v4-campaign.lock"):
        rig.idle()
        rig.free()
        old, receipt = last_verified(rig, PREVIOUS_REVISION)
        stamp = read(old / "signed.json", receipt["signed"])
        staged = rig.evidence / ("V4-IDENTITY-" + ticket)
        proof = read(staged / RECEIPT)
        helper = old / APPS[1]
        require(
            stamp["revision"] == PREVIOUS_REVISION
            and proof["diagnostic"]["revision"] == REVISION
            and validate(rig, staged, proof["deadline"]) == old
            and sha(regular(helper / helper.stem)) == stamp["executables"][APPS[1]],
            "staged runner is not built on the last verified service",
        )
        destination = rig.evidence / name
        destination.mkdir(mode=0o700)
        rig.idle()
        folder = location(rig, name)
        identities = {
            hashlib.sha1(_signature(old / app, folder)[0]).hexdigest().upper()
            for app in APPS
        }
        apps = {APPS[0]: staged / APPS[0], APPS[1]: helper}
        signer = desktop_signer(rig, folder, lambda package: package.is_relative_to(folder))
        return stage(rig, folder, apps, deadline, signer=signer, identities=identities,
                     catalog=list(plain_profiles(rig.home)))


def main():
    from v4_release import campaign

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-folder", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument(
        "--promote", metavar="TICKET",
        help="Once: sign the staged identity runner as the service runner",
    )
    args = parser.parse_args()
    rig = Rig()
    os.umask(0o077)
    folder = Path(__file__).resolve().parents[3]
    require(
        sys.flags.isolated
        and __debug__
        and sys.dont_write_bytecode
        and folder.parent == rig.releases,
        "use the signed-in GUI and a verified installed packet",
    )
    spec = campaign(folder, args.key)
    run = rig.evidence / ("V4-RUN-" + spec["run"])
    if os.path.lexists(run):
        start = read(run / "started.json")
        require(
            start["run"] == spec["run"]
            and read(run / "state.json")["status"] == "blocked"
            and not os.path.lexists(run / "finished.json"),
            "a started campaign must be stopped",
        )
        deadline = start["deadline"]
    else:
        deadline = (datetime.now(UTC) + timedelta(hours=spec["hours"])).isoformat()
    require(when(utc()) < when(deadline), "expired service window")
    if args.promote:
        expires = stage_promoted(rig, args.service_folder, args.promote, deadline)
    else:
        expires = stage_current(rig, args.service_folder, deadline)
    print("Staged all three profiles. Earliest expiry", min(expires.values()))


if __name__ == "__main__":
    main()
