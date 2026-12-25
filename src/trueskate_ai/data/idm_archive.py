"""Storage policy for admitted synthetic IDM recordings and timed bundles.

The existing admission, assembly and training contracts still apply. The
archive preserves the take plus the exact external inputs its proof references;
restoration re-creates the evidence tree, not a rewritten proof or label set.
"""
from __future__ import annotations

import json
import time
from pathlib import Path, PurePosixPath
import os

from . import drive_archive as archive

ADMISSION = "pico-timed-capture-admission-v1"
CAMPAIGN = "pico-timed-capture-campaign-v1"
MARKERS = {".menu", ".trace_mismatch", ".contaminated"}
RAW = "raw-acquisition.json"


def read(path):
    return json.loads(Path(path).read_text())


def rooted(root: Path, path: Path) -> str:
    root = Path(root).resolve(strict=True)
    # Collapse '..' used in historical relative references without following
    # a symlink and silently changing the recorded path relationship.
    target = Path(os.path.abspath(path))
    if not target.is_relative_to(root):
        raise ValueError("required archive evidence is outside the selected evidence root")
    name = archive.relative(target.relative_to(root).as_posix())
    archive.member(root, name)
    return name


def resolve_reference(base, raw):
    if not isinstance(raw, str) or not raw or any(ord(c) < 32 for c in raw):
        raise ValueError("invalid capture evidence reference")
    return Path(os.path.abspath(Path(base) / raw))


def _campaign(manifest, ledger, recording_id):
    data = read(manifest); state = read(ledger)
    if (data.get("schema") != CAMPAIGN or archive.digest(manifest) != state.get("manifest_sha256")
            or state.get("recordings", {}).get(recording_id) != "admitted"
            or state.get("pending_exports")):
        raise ValueError("require a settled, admitted recording in its exact closed campaign ledger")
    rows = [r for r in data["recordings"] if r["id"] == recording_id]
    if len(rows) != 1:
        raise ValueError("recording must have one exact campaign row")
    return rows[0]


def closed_recording_ids(manifest, campaign_root, *, closed, start_after=None, limit):
    """Deterministic bounded selection, never inferred from a live campaign."""
    if not closed or type(limit) is not int or limit <= 0:
        raise ValueError("explicit closed campaign and positive batch limit required")
    manifest = Path(manifest); ledger = Path(campaign_root) / "campaign.json"
    data = read(manifest); state = read(ledger)
    if (data.get("schema") != CAMPAIGN or archive.digest(manifest) != state.get("manifest_sha256")
            or state.get("pending_exports")):
        raise ValueError("require the exact settled closed campaign ledger")
    ids = [r["id"] for r in data["recordings"] if state.get("recordings", {}).get(r["id"]) == "admitted"]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate admitted recording ids")
    if start_after is not None:
        if start_after not in ids:
            raise ValueError("resume id not in the admitted campaign sequence")
        ids = ids[ids.index(start_after)+1:]
    return ids[:limit]


def _add_hashed(root, names, base, expected):
    if not isinstance(expected, dict) or not expected:
        raise ValueError("missing independent proof file digests")
    for name, digest in expected.items():
        path = Path(base) / archive.relative(name)
        rel = rooted(root, path)
        if archive.digest(archive.member(root, rel)) != digest:
            raise ValueError(f"referenced evidence bytes changed: {name}")
        names.add(rel)


def _receiver_dependencies(root, take, names):
    clock = read(take / "clock-evidence.json")
    if clock.get("status") != "passed":
        raise ValueError("recording clock proof is not admitted")
    pairs = [(clock["receiver"], clock["receiver_raw_sha256"])]
    refs = clock.get("additional_receivers", []); hashes = clock.get("additional_receiver_raw_sha256", [])
    pairs.extend(zip(refs, hashes, strict=True))
    for raw, expected in pairs:
        receiver = resolve_reference(take, raw)
        _add_hashed(root, names, receiver, expected)
    for section in ("raw_clock_sha256", "touch_anchor_raw_sha256"):
        if section in clock:
            _add_hashed(root, names, take, clock[section])


def _prior_receipt(root, sibling, raw, names):
    if not raw.get("previous_raw"):
        return
    prior = raw["previous_raw"]
    folder = archive.relative(prior["folder"])
    if PurePosixPath(folder).name != folder:
        raise ValueError("invalid deferred predecessor folder")
    path = sibling.parent / folder / RAW
    rel = rooted(root, path)
    if archive.digest(path) != prior["sha256"]:
        raise ValueError("deferred predecessor receipt changed")
    names.add(rel)


def _deferred_dependencies(root, take, names):
    # The original verifier checks a sibling's raw receipt when exact cleanup
    # saw a single other UUID. Keep that sibling's receipt and bound inputs,
    # not its large native/packed pixels. Do not weaken the verifier.
    if not (take / RAW).is_file():
        return
    raw = read(take / RAW)
    _prior_receipt(root, take, raw, names)
    _add_hashed(root, names, take, raw["raw_sha256"])
    others = read(take / "cleanup.json")["remaining_uuids"]
    if len(others) > 1:
        raise ValueError("deferred cleanup contains excess residual UUIDs")
    if not others:
        return
    matches = []
    for candidate in take.parent.glob("*/" + RAW):
        if candidate.parent != take and read(candidate).get("recording_uuid", "").upper() == str(others[0]).upper():
            matches.append(candidate)
    if len(matches) != 1:
        raise ValueError("deferred cleanup lacks exact sibling raw receipt")
    sibling = matches[0].parent; linked = read(matches[0]); names.add(rooted(root, matches[0]))
    _add_hashed(root, names, sibling, linked["raw_sha256"])
    _prior_receipt(root, sibling, linked, names)


def _load_timed_bundle(manifest, *, member_hashes=None):
    from trueskate_ai.idm.timed_dataset import load_bundle
    return load_bundle(manifest, member_hashes=member_hashes)


def recording_index(root, campaign_manifest, campaign_root, recording_id, *, closed):
    """Inventory one explicitly closed take, without changing any old receipts."""
    if not closed:
        raise ValueError("operator must explicitly select a closed campaign")
    root = Path(root).resolve(strict=True); campaign_root = Path(campaign_root).resolve(strict=True)
    campaign_manifest = Path(campaign_manifest).resolve(strict=True)
    if PurePosixPath(archive.relative(recording_id)).name != recording_id:
        raise ValueError("recording id must be one path component")
    ledger = campaign_root / "campaign.json"; take = campaign_root / recording_id
    # Resolve paths relative to the evidence tree before opening them.
    manifest_rel = rooted(root, campaign_manifest); ledger_rel = rooted(root, ledger)
    row = _campaign(campaign_manifest, ledger, recording_id)
    plan = resolve_reference(campaign_manifest.parent, row["plan"])
    plan_rel = rooted(root, plan)
    if take.is_symlink() or not take.is_dir() or not take.resolve().is_relative_to(root):
        raise ValueError("recording folder absent, unsafe or outside evidence root")
    take_rel = archive.relative(take.relative_to(root).as_posix())
    names = set(archive.tree_names(root, take))
    if any(PurePosixPath(name).name in MARKERS or PurePosixPath(name).suffix in MARKERS for name in names):
        raise ValueError("refusing a contaminated recording archive")
    names.update((manifest_rel, ledger_rel, plan_rel))
    for key in ("park_reference", "deck_reference", "display_cadence_qualification"):
        if row.get(key):
            path = resolve_reference(campaign_manifest.parent, row[key])
            # The capture contains local retained scene references. Cadence
            # qualifications may be a raw diagnostic directory rather than a
            # single receipt; preserve that small shared source tree as well.
            # Never silently follow a reference outside the evidence root.
            if key == "display_cadence_qualification" and path.is_dir():
                qualification = archive.tree_names(root, path)
                if not qualification:
                    raise ValueError("empty display cadence qualification")
                names.update(qualification)
            else:
                names.add(rooted(root, path))
    admission = read(take / "admission.json"); capture = read(take / "capture.json")
    if (admission.get("schema") != ADMISSION or admission.get("status") != "admitted"
            or admission.get("id") != recording_id or capture.get("status") != "captured"):
        raise ValueError("capture is not independently admitted")
    for key, filename in (("video_sha256", "native.mp4"), ("receipts_sha256", "receipts.json"),
                          ("clock_evidence_sha256", "clock-evidence.json"), ("labels_sha256", "labels.json")):
        if archive.digest(take / filename) != admission[key]:
            raise ValueError(f"admitted source hash differs: {filename}")
    bundle = take / "admitted-bundle" / "bundle.json"
    bundle_digest, records = _load_timed_bundle(bundle)
    if len(records) != 1 or bundle_digest != admission["bundle_digest"]:
        raise ValueError("packed recording differs from admitted bundle digest")
    packed = records[0][0]
    if (packed["id"] != recording_id or packed["split"] != read(plan)["split"]
            or packed["park"] != row["park"] or packed["episodes"] != admission["episodes"]):
        raise ValueError("admitted recording membership or provenance changed")
    _receiver_dependencies(root, take, names)
    _deferred_dependencies(root, take, names)
    frame = bundle.parent / archive.relative(packed["frames"])
    frame_rel = rooted(root, frame)
    evictable = sorted({rooted(root, take / "native.mp4"), frame_rel})
    metadata = dict(recording_id=recording_id, recording_path=take_rel, campaign_manifest=manifest_rel,
                    ledger=ledger_rel, source_plan=plan_rel, split=packed["split"], park=packed["park"],
                    bundle_digest=bundle_digest, admitted_episodes=len(packed["episodes"]), evictable=evictable)
    index, snapshot = archive.build_index(root, names, "recording", metadata)
    return index, snapshot


def bundle_index(root):
    """Archive an already assembled timed training bundle without rewriting it."""
    root = Path(root).resolve(strict=True)
    manifest = archive.member(root, "bundle.json")
    manifest_signature = archive.signature(manifest)
    rows = read(manifest).get("recordings")
    if not rows:
        raise ValueError("expected a nonempty timed teacher bundle")
    names = archive.tree_names(root, root)
    if any(PurePosixPath(name).name in MARKERS or PurePosixPath(name).suffix in MARKERS for name in names):
        raise ValueError("refusing a contaminated bundle archive")
    member_keys = ("frames", "pts", "labels")
    payloads = {archive.relative(row[key]) for row in rows for key in member_keys}
    required = {"bundle.json", *payloads}
    if any("skateboard" in row for row in rows):
        required.add("skateboards.json")
    if not required <= set(names):
        raise ValueError("missing required timed bundle member")
    # Keep only the trainer's exact input contract, plus lightweight manifest
    # provenance/coverage. Do not archive checkpoints or unrelated files.
    before = {name: archive.signature(archive.member(root, name)) for name in required}
    if before["bundle.json"] != manifest_signature:
        raise ValueError("bundle manifest changed before validation")
    hashes = {}
    bundle_digest, records = _load_timed_bundle(manifest, member_hashes=hashes)
    if not archive.unchanged(root, before):
        raise ValueError("bundle member changed during validation")
    verified = {
        row[key]: (hashes[row["id"]][key], before[row[key]])
        for row in rows for key in member_keys
    }
    metadata = dict(bundle_digest=bundle_digest, recordings=len(records), training_files=sorted(required),
                    episodes=sum(len(r[0]["episodes"]) for r in records))
    index, snapshot = archive.build_index(root, required | ({"coverage.json"} & set(names)), "timed-bundle", metadata,
                                          verified_members=verified)
    if any(snapshot[name] != signature for name, signature in before.items()):
        raise ValueError("bundle member changed before indexing")
    return index, snapshot


def _recording_meta(index):
    if index["kind"] != "recording":
        raise ValueError("requires a recording archive")
    m = index["metadata"]; all_names = {row["path"] for row in archive.members(index)}
    take = archive.relative(m["recording_path"])
    if PurePosixPath(take).name != m["recording_id"]:
        raise ValueError("archive recording id/path differs")
    fixed = {archive.relative(m[x]) for x in ("campaign_manifest", "ledger", "source_plan")}
    if not fixed <= all_names:
        raise ValueError("recording archive lacks its exact ledger or plan")
    if not isinstance(m.get("evictable"), list) or len(m["evictable"]) != 2 or len(set(m["evictable"])) != 2:
        raise ValueError("invalid eviction payload declaration")
    paths = set(m["evictable"])
    frame = paths - {take + "/native.mp4"}
    if (not paths <= all_names or len(frame) != 1
            or not next(iter(frame)).startswith(take + "/admitted-bundle/")
            or not next(iter(frame)).endswith(".npy")):
        raise ValueError("eviction may only target native video and packed RGB frames")
    return m


def _clip_audit(index, meta):
    """Supply timed_review.prepare with a single native take and its admitted timing."""
    take = meta["recording_path"]
    bundle = f"{take}/admitted-bundle"
    frame, = [name for name in meta["evictable"] if name != f"{take}/native.mp4"]
    # Older single-row bundles are flat. Production archives nest the row by ID.
    row = str(PurePosixPath(frame).parent)
    if row not in (bundle, f"{bundle}/{meta['recording_id']}") or frame != f"{row}/frames.npy":
        raise ValueError("unexpected admitted frame layout for clip audit")
    names = {f"{take}/{name}" for name in ("native.mp4", "labels.json", "native_pts.json",
                                           "admission.json", "clock-evidence.json", "plan.json", "receipts.json")}
    names.update((f"{bundle}/bundle.json", f"{row}/labels.json", f"{row}/pts.npy"))
    catalogue = f"{bundle}/skateboards.json"
    if any(item["path"] == catalogue for item in index["files"]):
        names.add(catalogue)
    selected = {item["path"]: item["sha256"] for item in archive.members(index, names)}
    if selected[f"{take}/labels.json"] != selected[f"{row}/labels.json"]:
        raise ValueError("clip audit requires matching original and admitted labels")
    return list(selected)


def selection(index, profile="full", *, files=None):
    if files is not None:
        if profile != "full":
            raise ValueError("use one restore profile or explicit member paths")
        return [r["path"] for r in archive.members(index, files)]
    if profile == "full":
        return None
    if index["kind"] == "timed-bundle":
        if profile != "training":
            raise ValueError("timed bundle has only full/training restore profiles")
        return [r["path"] for r in archive.members(index, index["metadata"]["training_files"])]
    m = _recording_meta(index); take = m["recording_path"]
    if profile == "audit":
        return [take + "/" + name for name in ("native.mp4", "labels.json", "native_pts.json",
                                                "admission.json", "clock-evidence.json")]
    if profile == "clip-audit":
        return _clip_audit(index, m)
    if profile == "training":
        return [r["path"] for r in archive.members(index) if r["path"].startswith(take + "/admitted-bundle/")]
    raise ValueError("unknown restore profile")


def verify_restored_recording(root, index, *, deep=False, timings=None):
    """Use the ordinary loader; optional deep check calls the ordinary assembler.

    This is a data-contract check, not a model evaluation on a holdout.
    """
    if timings is not None:
        if not deep or type(timings) is not dict or timings:
            raise ValueError("timings need a fresh dict and an independent deep check")
        started = time.monotonic()
    m = _recording_meta(index); root = Path(root).resolve(strict=True)
    take = root / m["recording_path"]
    expected = archive.members(index)
    if any(not archive.match_file(root, row) for row in expected):
        raise ValueError("the full restored recording or dependency is missing/different")
    if timings is not None:
        restored = time.monotonic()
    manifest = root / m["campaign_manifest"]; ledger = root / m["ledger"]
    row = _campaign(manifest, ledger, m["recording_id"])
    digest, records = _load_timed_bundle(take / "admitted-bundle" / "bundle.json")
    if (digest != m["bundle_digest"] or len(records) != 1 or records[0][0]["id"] != m["recording_id"]
            or records[0][0]["park"] != m["park"] or records[0][0]["split"] != m["split"]):
        raise ValueError("restored bundle does not reproduce the admitted identity")
    if deep:
        if timings is not None:
            loaded = time.monotonic()
        # Restore the *path argument*, never edit the archived manifest or
        # evidence. Relative receiver/sibling references remain unchanged.
        from assemble_timed_pico_corpus import registered
        plan = root / m["source_plan"]
        checked = registered(take, dict(row, plan=str(plan)), read(plan))
        if checked["bundle_digest"] != digest:
            raise ValueError("ordinary registered verification differs after restoration")
        if timings is not None:
            timings.update(members_seconds=restored-started, loader_seconds=loaded-restored,
                           registered_seconds=time.monotonic()-loaded)
    return dict(recording=m["recording_id"], bundle_digest=digest, files=len(expected),
                split=m["split"], deep=deep, checked=True)


def eviction_plan(store, remote, root, *, expected_index, closed, apply=False):
    """Only admitted bulk pixel payloads may leave a closed local campaign.

    Always re-check the remote and exact local ledger; apply is opt-in and no
    existing metadata, human data, or remote object is ever deleted.
    """
    if not closed:
        raise ValueError("eviction requires the operator's closed-campaign declaration")
    index = archive.load_remote_index(store, remote); m = _recording_meta(index)
    if archive.identity(index) != expected_index:
        raise ValueError("expected explicit archive index digest differs")
    archive.verify_payload(store, remote, index)
    root = Path(root).resolve(strict=True)
    for key in ("campaign_manifest", "ledger", "source_plan"):
        if not archive.match_file(root, archive.members(index, [m[key]])[0]):
            raise ValueError("local campaign ledger, manifest or plan changed")
    _campaign(root/m["campaign_manifest"], root/m["ledger"], m["recording_id"])
    take = root/m["recording_path"]
    bundle = read(take/"admitted-bundle"/"bundle.json")
    if not archive.match_file(root, archive.members(index, [m["recording_path"]+"/admitted-bundle/bundle.json"])[0]):
        raise ValueError("local admitted bundle index changed")
    one, = bundle["recordings"]
    frames = (take/"admitted-bundle"/archive.relative(one["frames"])).relative_to(root).as_posix()
    if set(m["evictable"]) != {m["recording_path"]+"/native.mp4", frames}:
        raise ValueError("local admitted bundle frame path differs")
    candidates = []
    for row in archive.members(index, m["evictable"]):
        path = archive.member(root, row["path"], missing=True)
        if not path.exists():
            continue
        before = archive.signature(path)
        if not archive.match_file(root, row) or archive.signature(path) != before:
            raise ValueError("refusing to evict modified local payload")
        candidates.append((row, before))
    # All candidates and remote proof checked before first deletion. A caller
    # must hold the rig lease/idle guard for the whole operation.
    guard = getattr(store, "guard", lambda: None); guard()
    if apply:
        for row, before in candidates:
            guard(); path = archive.member(root, row["path"])
            if archive.signature(path) != before:
                raise ValueError("local payload changed before eviction")
            path.unlink()
    return dict(index_sha256=expected_index, recording=m["recording_id"], apply=apply,
                files=[r["path"] for r, _ in candidates], bytes=sum(r["bytes"] for r, _ in candidates))
