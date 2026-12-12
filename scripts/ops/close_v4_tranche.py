"""Under the collector lease, close one paused, settled V4 round and prepare its archive handoff."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile

from build_v4_tranche import recipe_of
from collect_timed_pico_capture import file_hash, load
from fixed_scene_selector import LEASE
from supervise_recursive_bulk import campaign_progress, restore_verified
from v4_capture_space import FLOOR, FRAME_BYTES, SIDECARS
from trueskate_ai.collection.skateboards import quotas
from trueskate_ai.idm.timed_dataset import combine_bundles, compact_bundle, load_bundle
from trueskate_ai.idm.timed_recut import pack_recut, recut_list


def close(manifest, capture, out, teachers, restore, clock, owner):
    if LEASE.read_text().strip() != owner or not (capture/"PAUSE").exists():
        raise RuntimeError("closed tranche must stay paused under the collector lease")
    with (capture/"campaign.lock").open("a") as campaign, (capture/"offline-label-worker.lock").open("a") as worker:
        for lock in (campaign, worker):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _close(manifest, capture, out, teachers, restore, clock, owner)


def _close(manifest, capture, out, teachers, restore, clock, owner):
    ledger = capture/"campaign.json"
    manifest_sha, ledger_sha = file_hash(manifest), file_hash(ledger)
    def guard():
        if LEASE.read_text().strip()!=owner or not (capture/"PAUSE").exists():
            raise RuntimeError("closed tranche must stay paused under the collector lease")
        if file_hash(manifest)!=manifest_sha or file_hash(ledger)!=ledger_sha:
            raise ValueError("campaign changed during closure")
    guard()
    restored = restore_verified(restore, clock)
    state = load(ledger)
    if state.get("pending_exports") or state["manifest_sha256"] != manifest_sha:
        raise ValueError("ledger is unsettled or belongs to a different manifest")
    campaign = load(manifest)
    progress = campaign_progress(manifest,capture,quotas(campaign["quotas"]))
    ids = sorted(k for k,v in state["recordings"].items() if v=="admitted")
    if not ids:
        raise ValueError("no admitted recordings for archive")
    table = {r["id"]:r for r in campaign["recordings"]}
    out.mkdir(parents=True,exist_ok=True)
    if (out/"handoff.json").exists():
        raise FileExistsError("already closed; use saved handoff")
    pieces, admitted = [], []
    for rid in ids:
        guard()
        row = table[rid]
        folder = capture/rid
        receipt=load(folder/"admission.json")
        path=(manifest.parent/row["plan"]).resolve()
        if load(folder/"plan.json")!=load(path):
            raise ValueError("recorded and manifested plans differ")
        plan=load(path)
        item=dict(id=rid, recipe=recipe_of(plan,teachers), park=row["park"], skateboard=row["skateboard"],
                  split=plan["split"], clips=len(receipt["episodes"]), admission_sha256=file_hash(folder/"admission.json"))
        admitted.append(item)
        listing, = recut_list([folder])["recordings"]
        item["trainable_clips"]=len(listing["episodes"])
        if not item["trainable_clips"]:
            continue
        piece=out/"pieces"/rid
        if not piece.exists():
            # Bound both copies even on a filesystem that allocates the full native timeline.
            frame_count = len(load(folder/"native_pts.json"))
            pack_bytes = 2 * (frame_count * FRAME_BYTES + (folder/"labels.json").stat().st_size)
            if shutil.disk_usage(out).free < FLOOR + pack_bytes + SIDECARS:
                raise ValueError("recut and compact would cross the 50 GiB free-space floor")
            piece.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=out) as temp:
                sparse=Path(temp)/"recut"
                pack_recut([dict(folder=folder,campaign=capture.parent.name)],sparse)
                compact_bundle(sparse/"bundle.json",piece)
        bundle=piece/"bundle.json"
        previous,=load(bundle)["recordings"]
        if previous["id"]!=rid or previous["recut"]["admission_sha256"]!=item["admission_sha256"]:
            raise ValueError("cached compact recording no longer matches admission")
        pieces.append(bundle)
    if sum(i["clips"] for i in admitted)!=progress["clips"] or not pieces:
        raise ValueError("admitted counts differ or no trainable clips survive")
    target=out/"bundle"
    if not target.exists():
        if shutil.disk_usage(out).free < FLOOR + SIDECARS:
            raise ValueError("bundle index would cross the 50 GiB free-space floor")
        combine_bundles(pieces,target, require_hardlinks=True)
    digest,records=load_bundle(target/"bundle.json")
    expected = {r["id"]:r for r in admitted if r["trainable_clips"]}
    if len(records)!=len(expected) or any(len(row["episodes"])!=expected[row["id"]]["trainable_clips"]
            or row["recut"]["admission_sha256"]!=expected[row["id"]]["admission_sha256"] for row,*_ in records):
        raise ValueError("compact tranche disagrees with reviewed source admissions")
    guard()
    result=dict(manifest=str(manifest),manifest_sha256=manifest_sha,capture=str(capture),
                ledger_sha256=ledger_sha,reserved_ids=sorted(table),admitted=admitted,recording_ids=ids,
                restoration=restored,progress=progress,bundle_root=str(target),bundle_digest=digest)
    tmp=out/"handoff.tmp"
    tmp.write_text(json.dumps(result,indent=2)+"\n")
    os.replace(tmp,out/"handoff.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","capture","out","teachers","restore","clock"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--owner",required=True)
    p.add_argument("--settle-from",type=Path,help="Original capture-ahead command-base.json for already-finalized native exports")
    p.add_argument("--settlement-audit",type=Path,help="New directory for the admission log and ledger snapshots")
    a=p.parse_args()
    if bool(a.settle_from) != bool(a.settlement_audit):
        p.error("--settle-from and --settlement-audit must be supplied together")
    if a.settle_from:
        from settle_v4_tranche import settle
        restore_verified(a.restore,a.clock)
        settle(a.manifest,a.capture,a.settle_from,a.owner,a.settlement_audit)
    result=close(a.manifest.resolve(),a.capture.resolve(),a.out.resolve(),load(a.teachers),a.restore,a.clock,a.owner)
    print(result["bundle_digest"],len(result["recording_ids"]))
