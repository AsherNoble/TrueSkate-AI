"""Stage an immutable timed IDM archive into Modal's existing trainer path.

The CPU worker gets only short-lived OAuth access, not a client/refresh secret.
Each downloaded file is checked before publication, and the final directory is
published only under the exact legacy timed bundle digest. No GPU is launched.
"""
from __future__ import annotations

import concurrent.futures
import configparser
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

from . import drive_archive as archive

BUNDLE_SCHEMA = "pico-timed-model1-bundle-v1"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
DRIVE_FILES = "https://www.googleapis.com/drive/v3/files/"


def _training_metadata(index):
    archive.validate_index(index)
    if index["kind"] != "timed-bundle":
        raise ValueError("stage a checked assembled timed bundle, not a raw recording archive")
    meta = index["metadata"]
    if not archive._digest_ok(meta.get("bundle_digest")) or not isinstance(meta.get("training_files"), list):
        raise ValueError("invalid timed bundle archive metadata")
    paths = meta["training_files"]
    if (len(set(paths)) != len(paths) or "bundle.json" not in paths
            or any(path.endswith(".drive-partial") for path in paths)):
        raise ValueError("invalid trainer member set")
    archive.members(index, paths)
    return meta


def download_plan(index, listing):
    """Use only IDs of files proved by the committed archive listing."""
    meta = _training_metadata(index)
    verified = archive.verify_listing(index, listing)
    result = []
    for row in archive.members(index, meta["training_files"]):
        file_id = verified[row["path"]].get("ID")
        if not isinstance(file_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", file_id):
            raise ValueError("Drive file id absent or invalid")
        result.append(dict(row, drive_id=file_id))
    return result


def mint_access_token(config: Path, remote_alias: str, *, required_seconds: int, opener=None):
    """Refresh locally; send the refresh/client credentials only to Google."""
    config = Path(config)
    if config.is_symlink() or stat.S_IMODE(config.stat().st_mode) & 0o077:
        raise ValueError("rclone OAuth configuration must be a private regular file")
    c = configparser.ConfigParser(interpolation=None)
    c.read(config)
    row = c[remote_alias]
    if row.get("type") != "drive" or row.get("scope") != "drive.file":
        raise ValueError("Modal staging requires the dedicated file-scoped Drive remote")
    token = json.loads(row["token"])
    request = urllib.request.Request(TOKEN_ENDPOINT, data=urllib.parse.urlencode({
        "grant_type": "refresh_token", "refresh_token": token["refresh_token"],
        "client_id": row["client_id"], "client_secret": row["client_secret"],
    }).encode(), headers={"Content-Type": "application/x-www-form-urlencoded"})
    if opener is None:
        # Python.org's macOS distribution can lack a default CA file. Use the
        # standard certifi roots from the existing environment, never disable
        # TLS verification or trust an arbitrary certificate.
        try:
            import certifi
            context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            context = ssl.create_default_context()
        opener = lambda req, timeout: urllib.request.urlopen(req, timeout=timeout, context=context)
    try:
        with opener(request, timeout=30) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Google Drive authorization refresh rejected (HTTP {exc.code}); reconnect the dedicated rclone remote") from None
    except (OSError, urllib.error.URLError):
        raise RuntimeError("Google Drive authorization refresh connection failed; check trusted CA roots and connectivity") from None
    if (data.get("token_type", "").lower() != "bearer" or not data.get("access_token")
            or int(data.get("expires_in", 0)) < required_seconds):
        raise ValueError("fresh access token is not valid for the bounded staging window")
    # Google normally does not rotate refresh tokens for this grant. Refuse
    # silently dropping a newly rotated credential from the local config.
    if data.get("refresh_token") and data["refresh_token"] != token["refresh_token"]:
        raise ValueError("OAuth refresh credential changed; reconnect rclone before staging")
    if data.get("scope") and data["scope"].split() != ["https://www.googleapis.com/auth/drive.file"]:
        raise ValueError("unexpected access token scope")
    return data["access_token"]


def _read_bundle(root: Path, index: dict):
    """Reconstruct the unchanged timed_dataset.load_bundle byte digest.

    The archive uploader already used that loader, and the trainer uses it
    again. This CPU pre-stage verifies all source bytes without installing a
    training/PyTorch image just to transfer a dataset.
    """
    meta = _training_metadata(index)
    expected = {r["path"]: r for r in archive.members(index, meta["training_files"])}
    if any(not archive.match_file(root, r) for r in expected.values()):
        raise ValueError("staged bundle member missing or changed")
    manifest = archive.member(root, "bundle.json").read_bytes()
    data = json.loads(manifest)
    if data.get("schema") != BUNDLE_SCHEMA or not data.get("recordings"):
        raise ValueError("staged input is not the expected timed IDM format")
    actual = {"bundle.json"}; result = hashlib.sha256(manifest)
    if any("skateboard" in row for row in data["recordings"]):
        actual.add("skateboards.json")
        result.update(expected["skateboards.json"]["sha256"].encode())
    for row in data["recordings"]:
        for key in ("frames", "pts", "labels"):
            name = archive.relative(row[key]); actual.add(name)
            result.update(expected[name]["sha256"].encode())
    if actual != set(expected) or result.hexdigest() != meta["bundle_digest"]:
        raise ValueError("staged bytes do not identify the archived timed bundle")
    return result.hexdigest()


def _fetch(root, spec, token, opener, deadline):
    path = archive.member(root, spec["path"], missing=True)
    if path.exists():
        if not archive.match_file(root, spec):
            raise ValueError("existing staged member differs; refuse to replace it")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path = archive.member(root, spec["path"], missing=True)
    part = path.with_name(path.name + ".drive-partial")
    if part.exists() or part.is_symlink():
        if part.is_symlink() or not part.is_file():
            raise ValueError("unsafe partial staging member")
        part.unlink()  # only this reserved partial in this archive's staging tree
    req = urllib.request.Request(DRIVE_FILES + urllib.parse.quote(spec["drive_id"], safe="") + "?alt=media",
                                 headers={"Authorization": "Bearer " + token})
    h = hashlib.sha256(); n = 0
    try:
        with opener(req, timeout=45) as response, part.open("xb") as stream:
            while chunk := response.read(1024 * 1024):
                if time.monotonic() >= deadline:
                    raise TimeoutError("bounded direct ingest deadline exceeded")
                n += len(chunk)
                if n > spec["bytes"]:
                    raise ValueError("oversize Drive response")
                h.update(chunk); stream.write(chunk)
        if n != spec["bytes"] or h.hexdigest() != spec["sha256"]:
            raise ValueError("downloaded archive member differs from committed hash")
        # Staging path is owned by this single worker. No final dataset is
        # changed and a concurrent existing file is never overwritten.
        try:
            os.link(part, path)
        except FileExistsError:
            if not archive.match_file(root, spec):
                raise ValueError("concurrent stage member differs")
        except OSError:
            # Some mounted object filesystems cannot hard-link. The single
            # operator-approved stage owns the staging directory; still
            # reject an existing differing path before a local rename.
            if path.exists():
                if not archive.match_file(root, spec):
                    raise ValueError("stage member appeared with different bytes")
            else:
                part.rename(path)
    except urllib.error.URLError:
        raise RuntimeError("Google Drive download failed; retry with a fresh scoped token") from None
    finally:
        part.unlink(missing_ok=True)
    return n


def stage_bundle(volume_root: Path, index: dict, specs: list[dict], token: str, *,
                 seconds: int, workers=4, opener=urllib.request.urlopen, commit=lambda: None):
    """Prepare or resume a bundle under /data/<digest>; commit only checked data."""
    meta = _training_metadata(index); expected = {r["path"]: r for r in archive.members(index, meta["training_files"])}
    if (len(specs) != len(expected) or {s["path"] for s in specs} != set(expected)
            or any({k: v for k, v in s.items() if k != "drive_id"} != expected[s["path"]]
                   or not re.fullmatch(r"[A-Za-z0-9_-]+", s.get("drive_id", "")) for s in specs)):
        raise ValueError("direct download plan does not match committed archive")
    if not 1 <= workers <= 8 or seconds < 1:
        raise ValueError("bounded worker count and runtime required")
    volume_root = Path(volume_root).resolve(strict=True)
    bundle = meta["bundle_digest"]; final = volume_root / bundle
    t = time.monotonic(); deadline = t + seconds
    if final.exists() or final.is_symlink():
        if final.is_symlink() or not final.is_dir():
            raise ValueError("existing training destination is not a directory")
        _read_bundle(final, index)
        return dict(bundle_hash=bundle, verified=True, reused=True, downloaded_bytes=0, seconds=time.monotonic()-t)
    staging_parent = volume_root / ".drive-staging"
    if staging_parent.is_symlink():
        raise ValueError("unsafe staging directory")
    staging_parent.mkdir(exist_ok=True)
    stage = staging_parent / archive.identity(index)
    if stage.is_symlink():
        raise ValueError("unsafe staging archive path")
    stage.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        downloaded = sum(pool.map(lambda spec: _fetch(stage, spec, token, opener, deadline), specs))
    _read_bundle(stage, index)
    if time.monotonic() >= deadline:
        raise TimeoutError("direct ingest exhausted its bounded runtime before publication")
    if final.exists():
        _read_bundle(final, index)
        raise RuntimeError("same bundle was staged concurrently; use the already verified destination, then clean staging separately")
    stage.rename(final)
    commit()
    return dict(bundle_hash=bundle, verified=True, reused=False, downloaded_bytes=downloaded,
                bytes=sum(r["bytes"] for r in expected.values()), seconds=time.monotonic()-t)
