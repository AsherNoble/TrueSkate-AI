"""A native audit samples the archived training windows, independently of restore order."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import v4_review as audit


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))
    return sha(path.read_bytes())


def index(root, name, meta, members, archive, *, training=False):
    rows = [dict(path=k, sha256=v) for k, v in members.items()]
    digest = write(root / (name + ".index"), dict(metadata=meta, files=rows))
    write(root / (name + ("-receipt.json" if training else ".json")),
          dict(index_sha256=digest, verified=True, archive=archive))
    return digest


@pytest.fixture
def closed(tmp_path, request):
    name, rid = getattr(request, "param", "round4c-20261212"), "take"
    prefix = "M1-RECURSIVE-" + name.upper()
    take = prefix + "/captures/" + rid
    recording = tmp_path / take
    info = dict(id=rid, park="SLS 2025 Paris", skateboard=0, split="train")
    spans = [[30, 120], [157, 300], [560, 120]]
    old = [[0, 120], [150, 300], [480, 120]]
    progress = dict(smoke=True, stop=None, complete=False, clips=len(old))
    restore = dict(receipt_sha256="a"*64, clock_sha256="b"*64)
    admission = dict(**info, status="admitted", episodes=old)
    take_files = {"admission.json": write(recording / "admission.json", admission)}
    for member in ("native.mp4", "clock-evidence.json", "plan.json", "admitted-bundle/bundle.json",
                   "admitted-bundle/skateboards.json", "admitted-bundle/take/pts.npy",
                   "admitted-bundle/take/labels.json"):
        take_files[member] = write(recording / member, [member])
    admitted = dict(**info, clips=3, trainable_clips=3, admission_sha256=take_files["admission.json"])
    h = dict(progress=progress, restoration=restore, admitted=[admitted], recording_ids=[rid],
             reserved_ids=[rid], ledger_sha256="a"*64, manifest_sha256="b"*64, bundle_digest="c"*64)
    result = dict(handoff=h, safe_to_release=True, status=dict(status="finished", restoration=restore,
                                                              progress=progress))
    meta = dict(recording_path=take, recording_id=rid, bundle_digest="d"*64, ledger=prefix+"/campaign.json",
                campaign_manifest=prefix+"/manifest.json")
    members = {take+"/"+path: digest for path, digest in take_files.items()}
    members.update({meta["ledger"]: h["ledger_sha256"], meta["campaign_manifest"]: h["manifest_sha256"]})
    index(tmp_path, "receipts/take", meta, members, "storage/recordings/" + name + "/take")
    proof = dict(**audit.RULES, admitted_episodes=old, admission_sha256=admitted["admission_sha256"],
                 admitted_bundle_digest=meta["bundle_digest"])
    hashes = {k: take_files["admitted-bundle/take/" + f] for k, f in (("labels","labels.json"),("pts","pts.npy"))}
    compact = dict(**info, frames="take/frames.npy", pts="take/pts.npy", labels="take/labels.json",
                   episodes=[[0, 120], [120, 300], [420, 120]], source_episodes=spans, recut=proof,
                   source_member_sha256=hashes, member_sha256=dict(pts="5"*64, labels=hashes["labels"], frames="6"*64))
    bundle = tmp_path / "metadata.json"
    files = {"bundle.json": write(bundle, dict(schema=audit.BUNDLE_SCHEMA, recordings=[compact]))}
    files.update({compact[k]: v for k, v in compact["member_sha256"].items()})
    receipt = index(tmp_path, "training-bundle", dict(bundle_digest=h["bundle_digest"], episodes=3),
                    files, "storage/bundles/example", training=True)
    gate = dict(tranche=name, rig_released=True, recordings_verified=1, ledger_sha256=h["ledger_sha256"],
                manifest_sha256=h["manifest_sha256"], bundle_digest=h["bundle_digest"], bundle_index_sha256=receipt)
    return result, gate, bundle, tmp_path


@pytest.mark.parametrize("closed", ["round4z-20261215", "round4aa-20261215"], indirect=True)
def test_later_archives_keep_their_exact_key(closed):
    result, gate, bundle, directory = closed
    row, = audit.tranche(result, gate, bundle, directory)
    assert row["id"] == "take"
    changed = dict(gate, tranche="round4a-20261215")
    with pytest.raises(ValueError, match="original and compact"):
        list(audit.tranche(result, changed, bundle, directory))


def test_sample_counts_actual_windows_once_and_preserves_source_order(closed):
    one, = audit.tranche(*closed)
    second = dict(one, id="other", video_sha256="0"*64, source_episodes=[[180, 600]])
    rows = [one, second]
    plan = audit.sample(rows, seed=12, count=3)
    assert plan == audit.sample(rows, seed=12, count=3)
    assert plan["population"] == 4 and plan["recordings"] == 2
    spans = one["source_episodes"] + second["source_episodes"]
    expected = [spans[i] for i in sorted(np.random.default_rng(12).choice(4, 3, replace=False))]
    assert [s for r in plan["restore"] for s in r["selected"]] == expected
    assert all("frames.npy" not in k for r in plan["restore"] for k in r["hashes"])
    with pytest.raises(ValueError, match="repeated"):
        audit.sample([one, dict(one, id="alias")], 1, 1)
    with pytest.raises(ValueError, match="invalid review size"):
        audit.sample([one], 1, 4)


@pytest.mark.parametrize("change", ["index", "metadata", "stop", "split", "admission", "ledger", "count"])
def test_mismatch_rejected_before_restore(closed, change):
    result, gate, bundle, root = closed
    h = result["handoff"]
    if change == "index":
        (root / "receipts/take.index").write_text("{}")
    if change == "metadata":
        bundle.write_text("{}")
    if change == "stop":
        result["status"]["progress"]["stop"] = "hardware fault"
    if change == "split":
        h["admitted"][0]["split"] = "validation"
    if change == "admission":
        h["admitted"][0]["admission_sha256"] = "d"*64
    if change == "ledger":
        gate["ledger_sha256"] = h["ledger_sha256"] = "f"*64
    if change == "count":
        h["admitted"][0]["trainable_clips"] = 2
    with pytest.raises(ValueError):
        list(audit.tranche(*closed))


def test_restore_rechecks_entire_cut_before_reviewing_the_sample(closed, monkeypatch):
    plan = audit.sample(audit.tranche(*closed), seed=1, count=1)
    selected, = plan["restore"]
    full = deepcopy(selected["source_episodes"])
    row = dict(id="take", episodes=full, admission_sha256=selected["admission_sha256"],
               video_sha256=selected["video_sha256"])
    monkeypatch.setattr(audit, "recut_list", lambda folders, log: dict(**audit.RULES, recordings=[row]))
    listing, folders = audit.prepare_review(plan, closed[-1])
    assert listing["recordings"][0]["episodes"] == selected["selected"]
    assert listing["min_gap_us"] == 25_000
    assert folders == [str((closed[-1] / selected["capture"]).resolve())]
    full[-1][0] += 1
    with pytest.raises(ValueError, match="episodes differ"):
        audit.prepare_review(plan, closed[-1])


@pytest.mark.parametrize("member", ["native.mp4", "plan.json", "admitted-bundle/take/pts.npy"])
def test_restore_rejects_changed_source(closed, member):
    plan = audit.sample(audit.tranche(*closed), seed=1, count=1)
    (closed[-1] / plan["restore"][0]["capture"] / member).write_bytes(b"changed")
    with pytest.raises(ValueError, match="restored review member"):
        audit.prepare_review(plan, closed[-1])


def test_metadata_only_recut_matches_native_review_offsets(tmp_path):
    from test_timed_pico_review import capture

    folder = capture(tmp_path / "fixture")
    bundle = folder / "admitted-bundle"
    (bundle / "frames.npy").unlink()
    meta = json.loads((folder / "admission.json").read_bytes())
    meta["labels_sha256"] = audit.file_hash(bundle / "labels.json")
    original = write(folder / "admission.json", meta)
    members = {str(f.relative_to(folder)): audit.file_hash(f) for f in folder.rglob("*") if f.is_file()}
    row = dict(id="fixture", capture="fixture", hashes=members, source_episodes=[[24, 300]],
               video_sha256=meta["video_sha256"], admission_sha256=original)
    listing, folders = audit.prepare_review(audit.sample([row], 42, 1), tmp_path)
    assert folders == [str(folder.resolve())]
    cut, = listing["recordings"]
    assert cut["episodes"] == [[24, 300]]
    assert cut["old_episodes"] == [[0, 300]]
