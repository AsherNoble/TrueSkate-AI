"""Under the collector lease, close one paused, settled V4 round and prepare its archive handoff."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from build_v4_tranche import recipe_of
from collect_timed_pico_capture import file_hash, load
from fixed_scene_selector import LEASE
from supervise_recursive_bulk import campaign_progress, restore_verified
from trueskate_ai.collection.skateboards import quotas
from trueskate_ai.idm.timed_dataset import combine_bundles, compact_bundle, load_bundle
from trueskate_ai.idm.timed_recut import pack_recut, recut_list


def close(manifest, capture, out, teachers, restore, clock, owner):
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
            if shutil.disk_usage(out).free < 6*1024**3:
                raise ValueError("insufficient space for temporary recut/compact pair")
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
        combine_bundles(pieces,target)
    digest,records=load_bundle(target/"bundle.json")
    expected = {r["id"]:r for r in admitted if r["trainable_clips"]}
    if len(records)!=len(expected) or any(len(row["episodes"])!=expected[row["id"]]["trainable_clips"]
            or row["recut"]["admission_sha256"]!=expected[row["id"]]["admission_sha256"] for row,*_ in records):
        raise ValueError("compact tranche disagrees with reviewed source admissions")
    guard()
    result=dict(manifest=str(manifest),manifest_sha256=manifest_sha,capture=str(capture),
                ledger_sha256=ledger_sha,reserved_ids=sorted(table),admitted=admitted,recording_ids=ids,
                restoration=restored,bundle_root=str(target),bundle_digest=digest)
    tmp=out/"handoff.tmp"
    tmp.write_text(json.dumps(result,indent=2)+"\n")
    os.replace(tmp,out/"handoff.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","capture","out","teachers","restore","clock"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--owner",required=True)
    a=p.parse_args()
    result=close(a.manifest.resolve(),a.capture.resolve(),a.out.resolve(),load(a.teachers),a.restore,a.clock,a.owner)
    print(result["bundle_digest"],len(result["recording_ids"]))
