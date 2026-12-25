"""Disposable fixtures only: no research holdout, Drive, rig or Modal calls."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from trueskate_ai.data import drive_archive as ar, idm_archive as idm, drive_stage as stage
from trueskate_ai.idm.timed_contacts import SCHEMA, SPIN_XY
from trueskate_ai.idm.timed_dataset import BUNDLE_SCHEMA, load_bundle

REMOTE = "fixture:synthetic-idm/recordings/round/take"


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True) + "\n")
    return path


class Store:
    def __init__(self):
        self.files = {}; self.events = []; self.after_copy = lambda: None
        self.reads = []
        self.guard = lambda: None

    def list(self, remote, *, recursive=True, missing_ok=False):
        prefix = remote.rstrip("/") + "/"; out = []
        for path, data in sorted(self.files.items()):
            if path.startswith(prefix):
                name = path[len(prefix):]
                if recursive or "/" not in name:
                    out.append(dict(Path=name, IsDir=False, Size=len(data), Hashes={"sha256":hashlib.sha256(data).hexdigest()},
                                    ID=hashlib.sha256(path.encode()).hexdigest()))
        return out

    def cat(self, path):
        self.reads.append(path)
        return self.files[path]

    def copy_members(self, source, target, names):
        self.events.append("copy")
        for name in names:
            if isinstance(source, Path):
                new = (source/name).read_bytes(); key = target + "/" + name
                if key in self.files and self.files[key] != new:
                    raise ValueError("immutable conflict")
                self.files[key] = new
            else:
                local = target/name; local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(self.files[source + "/" + name])
        self.after_copy()

    def copy_index(self, content, remote):
        self.events.append("index")
        if remote in self.files and self.files[remote] != content:
            raise ValueError("immutable index conflict")
        self.files[remote] = content


def test_publish_index_last_restore_selectively_and_reuse(tmp_path):
    root=tmp_path/"source"; root.mkdir(); (root/"a").write_bytes(b"a"); (root/"b").write_bytes(b"bbb")
    index, snapshot = ar.build_index(root, ["b", "a"], "recording", {})
    store=Store()
    report=ar.publish(store, REMOTE, root, index, snapshot)
    assert report["verified"] and store.events==["copy","index"]
    assert ar.load_remote_index(store, REMOTE)==index
    dest=tmp_path/"restored"
    assert ar.restore(store,REMOTE,dest,selected=["b"])["downloaded_bytes"]==3
    assert not (dest/"a").exists() and (dest/"b").read_bytes()==b"bbb"
    assert ar.restore(store,REMOTE,dest)["downloaded_files"]==1
    assert ar.restore(store,REMOTE,dest)["downloaded_files"]==0
    assert ar.publish(store,REMOTE,root,index,snapshot)==report
    (root/"a").write_bytes(b"changed")
    changed,snap=ar.build_index(root,["a","b"],"recording",{})
    with pytest.raises(ValueError,match="different material"):
        ar.publish(store,REMOTE,root,changed,snap)


@pytest.mark.parametrize("fault", ["bad-remote", "source-mutated", "new-file"])
def test_failed_upload_never_becomes_committed(tmp_path,fault):
    root=tmp_path/"source"; root.mkdir(); (root/"a").write_bytes(b"a")
    index,snap=ar.build_index(root,["a"],"recording",{}); store=Store()
    def after():
        if fault=="bad-remote":store.files[REMOTE+"/files/a"]=b"b"
        elif fault=="source-mutated":(root/"a").write_bytes(b"b")
        else:(root/"new").write_bytes(b"b")
    store.after_copy=after
    with pytest.raises(ValueError):
        ar.publish(store,REMOTE,root,index,snap,recheck=lambda:ar.tree_names(root,root)==["a"])
    assert REMOTE+"/"+ar.INDEX not in store.files
    with pytest.raises(ValueError,match="not committed"):
        ar.load_remote_index(store,REMOTE)


def test_corrupt_or_duplicated_cloud_member_and_local_overwrite_refused(tmp_path):
    root=tmp_path/"root"; root.mkdir(); (root/"a").write_bytes(b"x")
    index,snap=ar.build_index(root,["a"],"recording",{}); store=Store(); ar.publish(store,REMOTE,root,index,snap)
    listing=store.list(REMOTE+"/files")
    with pytest.raises(ValueError,match="duplicate"):
        ar.verify_listing(index,listing+listing)
    listing[0]["Hashes"]={}
    with pytest.raises(ValueError,match="SHA-256"):
        ar.verify_listing(index,listing)
    dest=tmp_path/"dest"; dest.mkdir(); (dest/"a").write_bytes(b"y")
    with pytest.raises(ValueError,match="overwrite"):
        ar.restore(store,REMOTE,dest)
    assert (dest/"a").read_bytes()==b"y"
    store.files[REMOTE+"/files/a"]=b"z"
    with pytest.raises(ValueError,match="SHA-256"):
        ar.restore(store,REMOTE,tmp_path/"bad")


@pytest.mark.parametrize("name", ["../outside", "/absolute", "a/../b", "a//b", "a\\b", "a\nb", ".env", ".git/config", "x/client_secret_abc.json", "a.key"])
def test_unsafe_paths_refused(name):
    with pytest.raises(ValueError):ar.relative(name)


def test_symlink_source_and_destination_refused(tmp_path):
    root=tmp_path/"root"; root.mkdir(); outside=tmp_path/"outside"; outside.write_bytes(b"x")
    (root/"link").symlink_to(outside)
    with pytest.raises(ValueError,match="symlink|unsafe"):
        ar.tree_names(root,root)
    (root/"link").unlink(); (root/"a").write_bytes(b"a")
    index,snap=ar.build_index(root,["a"],"recording",{}); store=Store(); ar.publish(store,REMOTE,root,index,snap)
    dest=tmp_path/"dest"; dest.mkdir(); (dest/"a").symlink_to(outside)
    with pytest.raises(ValueError,match="unsafe"):
        ar.restore(store,REMOTE,dest)
    assert outside.read_bytes()==b"x"


@pytest.fixture
def recording(tmp_path):
    root=tmp_path/"evidence"; take=root/"round"/"captures"/"take"; bundle=take/"admitted-bundle"
    bundle.mkdir(parents=True); receiver=root/"qual"/"receiver"; receiver.mkdir(parents=True)
    (receiver/"proof.json").write_bytes(b"calibrated receiver fixture")
    plan=dump(root/"round"/"plan.json",dict(split="train",sequences=[]))
    manifest=dump(root/"round"/"manifest.json",dict(schema=idm.CAMPAIGN,recordings=[dict(id="take",park="Workshop",deck="fixture",plan="plan.json")]))
    diagnostic=root/"qual"/"display"; diagnostic.mkdir(); (diagnostic/"native.mp4").write_bytes(b"fixture diagnostic")
    md=json.loads(manifest.read_text()); md["recordings"][0]["display_cadence_qualification"]="../qual/display"; dump(manifest,md)
    ledger=dump(take.parent/"campaign.json",dict(manifest_sha256=ar.digest(manifest),recordings={"take":"admitted"},pending_exports=[]))
    dump(take/"capture.json",dict(status="captured",split="train")); dump(take/"plan.json",json.loads(plan.read_text()))
    (take/"native.mp4").write_bytes(b"disposable fixture video"); dump(take/"receipts.json",{"fixture":True})
    clock=dump(take/"clock-evidence.json",dict(status="passed",receiver="../../../qual/receiver",receiver_raw_sha256={"proof.json":ar.digest(receiver/"proof.json")}))
    dump(take/"native_pts.json",(np.arange(120)/60).tolist())
    lab=dict(schema=SCHEMA,timebase="native-video-us",source=dict(kind="pico-usb-completion",admission="passed",park="Workshop",deck="fixture",
            video_sha256=ar.digest(take/"native.mp4"),receipts_sha256=ar.digest(take/"receipts.json"),clock_evidence_sha256=ar.digest(clock)),
            tracks_known=[True]*3,roles_known=[True]*2,contacts=[
                dict(track=0,down_us=100_000,up_us=200_000,samples=[[100_000,.3,.4],[150_000,.4,.5]],lift_xy=[.4,.5]),
                dict(track=2,down_us=240_000,up_us=260_000,samples=[[240_000,*SPIN_XY]],lift_xy=list(SPIN_XY))],valid_intervals_us=[[0,3_000_000]])
    dump(take/"labels.json",lab); (bundle/"labels.json").write_bytes((take/"labels.json").read_bytes())
    np.save(bundle/"pts.npy",np.arange(120)/60)
    f=np.zeros((120,288,128,3),dtype=np.uint8); f[:,0,0,0]=7; np.save(bundle/"frames.npy",f)
    dump(bundle/"bundle.json",dict(schema=BUNDLE_SCHEMA,recordings=[dict(id="take",group="take",split="train",park="Workshop",deck="fixture",
           frames="frames.npy",pts="pts.npy",labels="labels.json",episodes=[[0,120]])]))
    digest,_=load_bundle(bundle/"bundle.json")
    dump(take/"admission.json",dict(schema=idm.ADMISSION,status="admitted",id="take",bundle_digest=digest,episodes=[[0,120]],
         video_sha256=lab["source"]["video_sha256"],receipts_sha256=lab["source"]["receipts_sha256"],clock_evidence_sha256=lab["source"]["clock_evidence_sha256"],labels_sha256=ar.digest(take/"labels.json")))
    return root,manifest,take.parent,take,ledger,bundle,digest


def test_admitted_archive_dependencies_audit_restore_and_eviction(recording,tmp_path):
    root,manifest,captures,take,ledger,bundle,digest=recording
    with pytest.raises(ValueError,match="closed"):
        idm.recording_index(root,manifest,captures,"take",closed=False)
    index,snap=idm.recording_index(root,manifest,captures,"take",closed=True)
    assert {"qual/receiver/proof.json", "qual/display/native.mp4"} <= set(snap)
    assert index["metadata"]["bundle_digest"]==digest
    store=Store(); proof=ar.publish(store,REMOTE,root,index,snap)
    audit=tmp_path/"audit"; subset=idm.selection(index,"audit")
    ar.restore(store,REMOTE,audit,selected=subset)
    assert len(ar.tree_names(audit,audit))==5 and not (audit/"qual").exists()
    full=tmp_path/"full"; ar.restore(store,REMOTE,full)
    verified=idm.verify_restored_recording(full,index)
    assert verified["checked"] and verified["bundle_digest"]==digest
    plan=idm.eviction_plan(store,REMOTE,root,expected_index=proof["index_sha256"],closed=True)
    assert not plan["apply"] and len(plan["files"])==2 and (take/"native.mp4").exists()
    idm.eviction_plan(store,REMOTE,root,expected_index=proof["index_sha256"],closed=True,apply=True)
    assert not (take/"native.mp4").exists() and not (bundle/"frames.npy").exists()
    assert (take/"admission.json").exists() and (bundle/"labels.json").exists()
    restored=ar.restore(store,REMOTE,root)
    assert restored["downloaded_files"]==2 and idm.verify_restored_recording(root,index)["checked"]


def test_closed_tranche_handoff_rejects_open_or_changed_ledger(recording, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/ops"))
    import drive_tranche_queue as queue

    root, manifest, captures, _, ledger, _, _ = recording
    directory = tmp_path / "queue"
    with queue.queue_lock(directory):
        with pytest.raises(ValueError, match="all and only"):
            queue.enqueue(directory, root, manifest, captures, "tranche-01", ["unknown"], "fixture:synthetic-idm")
        original = ledger.read_bytes()
        state = json.loads(original)
        state["pending_exports"] = ["take"]
        dump(ledger, state)
        with pytest.raises(ValueError, match="settled"):
            queue.enqueue(directory, root, manifest, captures, "tranche-01", ["take"], "fixture:synthetic-idm")
        ledger.write_bytes(original)
        handoff = queue.enqueue(directory, root, manifest, captures, "tranche-01", ["take"], "fixture:synthetic-idm")
        assert queue.enqueue(directory, root, manifest, captures, "tranche-01", ["take"], "fixture:synthetic-idm") == handoff
        with pytest.raises(ValueError, match="artifact differs"):
            queue.enqueue(directory, root, manifest, captures, "tranche-02", ["take"], "fixture:synthetic-idm")
        ledger.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="manifest or ledger changed"):
            queue.read_handoff(directory)


def test_closed_tranche_drain_resumes_and_restores_exact_payload(recording, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/ops"))
    import drive_tranche_queue as queue

    root, manifest, captures, take, _, bundle, digest = recording
    directory = tmp_path / "queue"
    store = Store()
    def interrupted():
        raise RuntimeError("transfer interrupted")

    with queue.queue_lock(directory):
        handoff = queue.enqueue(directory, root, manifest, captures, "tranche-01", ["take"], "fixture:synthetic-idm")
        store.after_copy = interrupted
        result = queue.drain(directory, handoff, store, limit=1, width=2)
        assert result["pending"] == ["take"] and result["errors"] and not result["complete"]
        assert not (directory / "receipts/take.json").exists()
        store.after_copy = lambda: None
        result = queue.drain(directory, handoff, store, limit=1, width=2)
        assert result["complete"] and result["verified"] == ["take"] and not result["errors"]
        receipt = json.loads((directory / "receipts/take.json").read_bytes())
        index = json.loads((directory / "receipts/take.index").read_bytes())
        assert store.reads == [receipt["archive"] + "/" + ar.INDEX]
        assert "committed_index" not in receipt
        assert ar.identity(index) == receipt["index_sha256"]
        restore = tmp_path / "restored"
        ar.restore(store, receipt["archive"], restore, expected_index=receipt["index_sha256"])
        assert idm.verify_restored_recording(restore, index)["bundle_digest"] == digest
        assert (take / "native.mp4").exists() and (bundle / "frames.npy").exists()
        store.after_copy = interrupted
        assert queue.drain(directory, handoff, store, limit=1, width=2) == result
        (directory / "receipts/take.index").write_bytes(b"{}")
        with pytest.raises(ValueError, match="invalid archive index"):
            queue.progress(directory, handoff)


def test_tranche_training_bundle_is_verified_before_pixel_eviction(recording, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/ops"))
    import drive_tranche_queue as queue

    root, manifest, captures, take, _, bundle, digest = recording
    directory = tmp_path / "queue"
    store = Store()
    with queue.queue_lock(directory):
        handoff = queue.enqueue(directory, root, manifest, captures, "tranche-01", ["take"],
                                "fixture:synthetic-idm", bundle, digest)
        with pytest.raises(ValueError, match="verified training bundle"):
            queue.evict(directory, handoff, store, limit=1, apply=True)
        original_copy = store.copy_members

        def interrupt_bundle(source, target, names):
            if "/bundles/" in target:
                raise RuntimeError("training bundle interrupted")
            return original_copy(source, target, names)

        store.copy_members = interrupt_bundle
        pending = queue.drain(directory, handoff, store, limit=1, width=1)
        assert pending["verified"] == ["take"] and not pending["pending"]
        assert not pending["bundle_verified"] and not pending["complete"]
        with pytest.raises(ValueError, match="verified training bundle"):
            queue.evict(directory, handoff, store, limit=1, apply=True)
        store.copy_members = original_copy
        complete = queue.drain(directory, handoff, store, limit=1, width=1)
        assert complete["complete"] and complete["bundle_verified"] and complete["bundle_digest"] == digest
        receipt = json.loads((directory / "training-bundle-receipt.json").read_bytes())
        index = json.loads((directory / "training-bundle.index").read_bytes())
        assert receipt["archive"] == f"fixture:synthetic-idm/bundles/{digest}"
        assert store.reads.count(receipt["archive"] + "/" + ar.INDEX) == 1
        assert "committed_index" not in receipt
        assert receipt["index_sha256"] == ar.identity(index)
        restore = tmp_path / "training-restore"
        ar.restore(store, receipt["archive"], restore, expected_index=receipt["index_sha256"])
        assert stage._read_bundle(restore, index) == digest

        corrupt = receipt["archive"] + "/files/frames.npy"
        original = store.files[corrupt]
        store.files[corrupt] = b"wrong"
        with pytest.raises(ValueError, match="SHA-256"):
            queue.evict(directory, handoff, store, limit=1, apply=True)
        assert (take / "native.mp4").exists() and (bundle / "frames.npy").exists()
        store.files[corrupt] = original
        plan = queue.evict(directory, handoff, store, limit=1, apply=False)
        assert len(plan["results"][0]["files"]) == 2 and (bundle / "frames.npy").exists()
        result = queue.evict(directory, handoff, store, limit=1, apply=True)
        assert len(result["results"][0]["files"]) == 2 and not (bundle / "frames.npy").exists()
        assert (bundle / "labels.json").exists() and (take / "admission.json").exists()
        assert queue.progress(directory, handoff)["complete"]


def test_tranche_bundle_source_identity_and_loader_digest_are_bound(recording, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/ops"))
    import drive_tranche_queue as queue

    root, manifest, captures, _, _, bundle, _ = recording
    directory = tmp_path / "queue"
    with queue.queue_lock(directory):
        labels = bundle / "labels.json"
        original = labels.read_bytes()
        labels.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="labels or source identity differs"):
            queue.enqueue(directory, root, manifest, captures, "tranche-01", ["take"],
                          "fixture:synthetic-idm", bundle, "a" * 64)
        labels.write_bytes(original)
        handoff = queue.enqueue(directory, root, manifest, captures, "tranche-01", ["take"],
                                "fixture:synthetic-idm", bundle, "a" * 64)
        result = queue.drain(directory, handoff, Store(), limit=1, width=1)
        assert result["verified"] == ["take"] and not result["complete"]
        assert "loader digest differs" in result["errors"]["training-bundle"]


def test_modal_stage_plan_checks_independent_bundle_index(recording, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/idm"))
    import stage_drive_bundle as cli

    *_, bundle, digest = recording
    store = Store()
    index, snapshot = idm.bundle_index(bundle)
    target = f"fixture:synthetic-idm/bundles/{digest}"
    receipt = ar.publish(store, target, bundle, index, snapshot)
    monkeypatch.setattr(ar, "Rclone", lambda *args, **kwargs: store)
    args = ["--remote-root", "fixture:synthetic-idm", "--bundle-hash", digest,
            "--volume", "fixture", "--max-seconds", "60", "--approved-budget-usd", "0.50", "--plan"]
    with pytest.raises(ValueError, match="independent storage receipt"):
        cli.main(args + ["--expected-index", "a" * 64])
    cli.main(args + ["--expected-index", receipt["index_sha256"]])
    assert json.loads(capsys.readouterr().out)["bundle_hash"] == digest


def test_recording_fails_on_ledger_or_receiver_change(recording):
    root,manifest,captures,take,ledger,bundle,digest=recording
    original=ledger.read_bytes(); dump(ledger,dict(manifest_sha256=ar.digest(manifest),recordings={"take":"admitted"},pending_exports=[{"id":"x"}]))
    with pytest.raises(ValueError,match="settled"):
        idm.recording_index(root,manifest,captures,"take",closed=True)
    ledger.write_bytes(original)
    (root/"qual/receiver/proof.json").write_bytes(b"different")
    with pytest.raises(ValueError,match="evidence bytes changed"):
        idm.recording_index(root,manifest,captures,"take",closed=True)


def test_eviction_refuses_changed_payload_before_removing_any(recording):
    root,manifest,captures,take,ledger,bundle,digest=recording
    index,snap=idm.recording_index(root,manifest,captures,"take",closed=True); store=Store()
    proof=ar.publish(store,REMOTE,root,index,snap)
    (take/"native.mp4").write_bytes(b"edited video")
    with pytest.raises(ValueError,match="modified"):
        idm.eviction_plan(store,REMOTE,root,expected_index=proof["index_sha256"],closed=True,apply=True)
    assert (bundle/"frames.npy").exists() and (take/"native.mp4").read_bytes()==b"edited video"


def test_deferred_sibling_inputs_preserved(recording):
    root,manifest,captures,take,_,_,_=recording
    prior=captures/"prior"; prior.mkdir(); dump(prior/idm.RAW,{"recording_uuid":"a"})
    dump(take/idm.RAW,dict(recording_uuid="b",previous_raw={"folder":"prior","sha256":ar.digest(prior/idm.RAW)},raw_sha256={"plan.json":ar.digest(take/"plan.json")}))
    sib=captures/"next"; sib.mkdir(); dump(sib/"plan.json",{"fixture":True}); dump(sib/idm.RAW,dict(recording_uuid="c",previous_raw={"folder":"take","sha256":ar.digest(take/idm.RAW)},raw_sha256={"plan.json":ar.digest(sib/"plan.json")}))
    dump(take/"cleanup.json",{"remaining_uuids":["c"]})
    index,snap=idm.recording_index(root,manifest,captures,"take",closed=True)
    assert {"round/captures/prior/raw-acquisition.json","round/captures/next/raw-acquisition.json","round/captures/next/plan.json"}<=set(snap)


def test_direct_stage_matches_ordinary_loader_and_refuses_bad_bytes(recording,tmp_path):
    *_,bundle,digest=recording
    index,snap=idm.bundle_index(bundle); store=Store()
    remote="fixture:synthetic-idm/bundles/"+digest; ar.publish(store,remote,bundle,index,snap)
    listing=store.list(remote+"/files"); plan=stage.download_plan(index,listing)
    data={r["ID"]:store.files[remote+"/files/"+r["Path"]] for r in listing}
    calls=[]
    def opener(req,timeout):
        assert req.full_url.startswith(stage.DRIVE_FILES) and req.get_header("Authorization")=="Bearer fixture-token"
        key=req.full_url.split("/")[-1].split("?")[0]; calls.append(key); return io.BytesIO(data[key])
    volume=tmp_path/"volume"; volume.mkdir(); commits=[]
    result=stage.stage_bundle(volume,index,plan,"fixture-token",seconds=30,opener=opener,commit=lambda:commits.append(True))
    assert result["bundle_hash"]==digest and result["verified"] and commits==[True]
    assert load_bundle(volume/digest/"bundle.json")[0]==digest
    previous=len(calls)
    assert stage.stage_bundle(volume,index,plan,"fixture-token",seconds=30,opener=opener)["reused"] and len(calls)==previous
    bad=tmp_path/"bad-volume"; bad.mkdir(); data[plan[-1]["drive_id"]]=b"corrupt"
    with pytest.raises(ValueError,match="differs"):
        stage.stage_bundle(bad,index,plan,"fixture-token",seconds=30,opener=opener)
    assert not (bad/digest).exists()
    first=plan[-1]; data[first["drive_id"]]=(bundle/first["path"]).read_bytes()
    retry=stage.stage_bundle(bad,index,plan,"fixture-token",seconds=30,opener=opener)
    assert retry["verified"] and retry["downloaded_bytes"]<retry["bytes"]


def test_access_refresh_local_only(tmp_path):
    config=tmp_path/"rclone.conf"
    config.write_text('[drive]\ntype=drive\nscope=drive.file\nclient_id=fixture-id\nclient_secret=fixture-secret\ntoken={"refresh_token":"fixture-refresh"}\n')
    config.chmod(0o600)
    def opener(req,timeout):
        assert req.full_url==stage.TOKEN_ENDPOINT and b"fixture-refresh" in req.data
        return io.BytesIO(json.dumps(dict(token_type="Bearer",access_token="fixture-short",expires_in=3600,scope="https://www.googleapis.com/auth/drive.file")).encode())
    assert stage.mint_access_token(config,"drive",required_seconds=1000,opener=opener)=="fixture-short"
    with pytest.raises(ValueError,match="bounded"):
        stage.mint_access_token(config,"drive",required_seconds=4000,opener=opener)


def test_closed_batch_respects_limit_and_resume(recording):
    root,manifest,captures,_,ledger,_,_=recording
    md=json.loads(manifest.read_text()); md['recordings'] += [dict(id='next'),dict(id='pending'),dict(id='last')]; dump(manifest,md)
    dump(ledger,dict(manifest_sha256=ar.digest(manifest),recordings={'take':'admitted','next':'admitted','last':'admitted'},pending_exports=[]))
    assert idm.closed_recording_ids(manifest,captures,closed=True,limit=2)==['take','next']
    assert idm.closed_recording_ids(manifest,captures,closed=True,limit=2,start_after='next')==['last']
    with pytest.raises(ValueError,match='resume id'):
        idm.closed_recording_ids(manifest,captures,closed=True,limit=2,start_after='pending')


def test_direct_stage_digest_matches_current_skateboard_catalogue(recording):
    from trueskate_ai.collection.skateboards import CATALOGUE, PARKS
    *_,bundle,_=recording
    labels=json.loads((bundle/'labels.json').read_text()); labels['source'].pop('deck'); labels['source'].update(park=PARKS[0],skateboard=0); dump(bundle/'labels.json',labels)
    manifest=json.loads((bundle/'bundle.json').read_text()); row=manifest['recordings'][0]; row.pop('deck'); row.update(park=PARKS[0],skateboard=0); dump(bundle/'bundle.json',manifest)
    (bundle/'skateboards.json').write_bytes(CATALOGUE.read_bytes())
    digest,_=load_bundle(bundle/'bundle.json'); index,_=idm.bundle_index(bundle)
    assert 'skateboards.json' in index['metadata']['training_files']
    assert stage._read_bundle(bundle,index)==digest


def test_copy_tuning_is_limited_to_personal_archive_uploads(tmp_path, monkeypatch):
    store = ar.Rclone()
    calls = []
    def capture(*args):
        assert Path(args[args.index("--files-from-raw") + 1]).read_text() == "frame.npy\n"
        assert "--immutable" in args
        calls.append(args)
    monkeypatch.setattr(store, "run", capture)
    remote = ar.DEFAULT_REMOTE + "/recordings/test/files"
    store.copy_members(tmp_path, remote, ["frame.npy"])
    store.copy_members(remote, tmp_path, ["frame.npy"])
    store.copy_members(tmp_path, REMOTE, ["frame.npy"])
    upload, *unchanged = calls
    assert upload[upload.index("--transfers") + 1] == "8"
    assert upload[upload.index("--drive-chunk-size") + 1] == "16Mi"
    assert upload[upload.index("--order-by") + 1] == "size,mixed,50"
    for args in unchanged:
        assert args[args.index("--transfers") + 1] == "4"
        assert "--drive-chunk-size" not in args and "--order-by" not in args


def test_lossless_packs_round_trip_recording_and_original_loader(recording, tmp_path):
    root, manifest, captures, take, ledger, bundle, bundle_digest = recording
    source, snapshot = idm.recording_index(root, manifest, captures, "take", closed=True)
    store = Store()
    receipt = ar.publish(store, REMOTE, root, source, snapshot, packed=True)
    index = ar.load_remote_index(store, REMOTE)
    assert index["schema"] == ar.drive_packs.SCHEMA
    assert index["files"] == source["files"] and index["metadata"] == source["metadata"]
    assert receipt["stored_bytes"] == sum(p["bytes"] for p in index["packs"])
    assert store.events == ["copy", "index"]
    for profile in ["training", "audit", "full"]:
        dest = tmp_path / profile
        only = idm.selection(index, profile)
        assert ar.restore(store, REMOTE, dest, selected=only, expected_index=receipt["index_sha256"])["verified"]
        assert ar.tree_names(dest, dest) == sorted(only or [r["path"] for r in index["files"]])
    assert idm.verify_restored_recording(tmp_path/"full", index)["bundle_digest"] == bundle_digest
    assert ar.publish(store, REMOTE, root, source, snapshot) == receipt
    ar.publish(store, REMOTE+"-old", root, source, snapshot)
    assert "encoding" not in ar.publish(store, REMOTE+"-old", root, source, snapshot, packed=True)
    assert idm.eviction_plan(store, REMOTE, root, expected_index=receipt["index_sha256"], closed=True)["apply"] is False


@pytest.mark.parametrize("packed,nested", [(False, False), (True, True)])
def test_clip_audit_restore_for_the_timed_reviewer(recording, tmp_path, monkeypatch, capsys, packed, nested):
    from trueskate_ai.collection.skateboards import CATALOGUE
    from trueskate_ai.idm.timed_recut import admitted_inputs

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/ops"))
    import drive_archive as cli

    root, manifest, captures, take, _, bundle, _ = recording
    if nested:
        row_dir = bundle / "take"
        row_dir.mkdir()
        data = idm.read(bundle / "bundle.json")
        row, = data["recordings"]
        for key in ("frames", "labels", "pts"):
            (bundle / row[key]).rename(row_dir / row[key])
            row[key] = "take/" + row[key]
        dump(bundle / "bundle.json", data)
        (bundle / "skateboards.json").write_bytes(CATALOGUE.read_bytes())
        admission = idm.read(take / "admission.json")
        admission["bundle_digest"] = load_bundle(bundle / "bundle.json")[0]
        dump(take / "admission.json", admission)
    source, snapshot = idm.recording_index(root, manifest, captures, "take", closed=True)
    store = Store()
    receipt = ar.publish(store, REMOTE, root, source, snapshot, packed=packed)
    dest = tmp_path / "clip-audit"
    monkeypatch.setattr(ar, "Rclone", lambda *a, **kw: store)
    cli.main(["--remote-root", "fixture:synthetic-idm", "restore", "--key", "recordings/round/take",
              "--target", str(dest), "--profile", "clip-audit", "--expected-index", receipt["index_sha256"]])
    result = json.loads(capsys.readouterr().out)
    assert result["verified"] and result["files"] == 10 + int(nested)
    restored = dest / take.relative_to(root)
    assert all((restored / name).read_bytes() == (take / name).read_bytes()
               for name in ("native.mp4", "plan.json", "receipts.json", "clock-evidence.json",
                            "admission.json", "native_pts.json", "labels.json"))
    assert (restored / "admitted-bundle/skateboards.json").exists() == nested
    assert not list(dest.rglob("frames.npy")) and not (dest / "qual").exists()
    original, row, pts, labels = admitted_inputs(restored)
    assert original["id"] == row["id"] == "take" and len(pts) == 120
    assert labels == idm.read(take / "labels.json")
    if packed:
        index = ar.load_remote_index(store, REMOTE)
        selected = ar.members(index, idm.selection(index, "clip-audit"))
        packs = ar.drive_packs.groups(selected)
        assert result["downloaded_pack_bytes"] == sum(p["bytes"] for p in index["packs"] if p["name"] in packs)
        frame, = [r for r in source["files"] if r["path"].endswith("/frames.npy")]
        assert ar.drive_packs.pack_name(frame) not in packs


@pytest.mark.parametrize("damage", ["plan.json", "admitted-bundle/pts.npy", "wrong-labels", "wrong-frame"])
def test_clip_audit_refuses_incomplete_or_inconsistent_rows(recording, damage):
    root, manifest, captures, take, _, _, _ = recording
    index, _ = idm.recording_index(root, manifest, captures, "take", closed=True)
    path = take.relative_to(root).as_posix()
    files = {item["path"]: item for item in index["files"]}
    if damage == "wrong-labels":
        files[path + "/admitted-bundle/labels.json"]["sha256"] = "f" * 64
    elif damage == "wrong-frame":
        index["metadata"]["evictable"] = [path + "/native.mp4", path + "/admitted-bundle/pts.npy"]
    else:
        index["files"].remove(files[f"{path}/{damage}"])
    with pytest.raises(ValueError):
        idm.selection(index, "clip-audit")


def test_pack_bad_cloud_bytes_source_change_and_duplicate_objects(tmp_path):
    root = tmp_path/"root"; root.mkdir(); (root/"example").write_bytes(b"original")
    idx, snap = ar.build_index(root, ["example"], "recording", {})
    store = Store()
    def break_cloud():
        path, = store.files.keys()
        store.files[path] = b"bad"
    store.after_copy = break_cloud
    with pytest.raises(ValueError, match="remote pack"):
        ar.publish(store, REMOTE, root, idx, snap, packed=True)
    assert REMOTE+"/"+ar.INDEX not in store.files
    store = Store(); store.after_copy = lambda: (root/"example").write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        ar.publish(store, REMOTE, root, idx, snap, packed=True)
    assert REMOTE+"/"+ar.INDEX not in store.files


def test_pack_selective_restore_skips_large_media_and_refuses_bad_zip(tmp_path):
    root=tmp_path/"root"; root.mkdir()
    (root/"movie.mp4").write_bytes(b"M" * (9*1024**2))
    (root/"labels.json").write_bytes(b"{}")
    idx,snap=ar.build_index(root,["movie.mp4","labels.json"],"recording",{})
    store=Store(); receipt=ar.publish(store,REMOTE,root,idx,snap,packed=True)
    downloaded=[]; original_copy=store.copy_members
    def logged_copy(source,target,names):
        names=list(names);downloaded.extend(names); original_copy(source,target,names)
    store.copy_members=logged_copy
    ar.restore(store,REMOTE,tmp_path/"out",selected=["labels.json"],expected_index=receipt["index_sha256"])
    assert downloaded == ["metadata.zip"]
    with pytest.raises(ValueError,match="identity"):
        ar.restore(store,REMOTE,tmp_path/"out2",expected_index="0"*64)
    cached = tmp_path/"bad.zip"
    import zipfile
    with zipfile.ZipFile(cached,"w") as z:
        z.writestr("labels.json",b"xx")
    with pytest.raises(ValueError,match="SHA-256"):
        ar.drive_packs.check_zip(cached,[idx["files"][0]])
    with zipfile.ZipFile(cached,"w") as z:
        z.writestr("../other",b"{}")
    with pytest.raises(ValueError,match="unexpected ZIP"):
        ar.drive_packs.check_zip(cached,[idx["files"][0]],target=root)


def test_reissued_packed_receipt_checks_decompressed_cloud_contents(tmp_path):
    import io
    import zipfile

    root=tmp_path/"root"; root.mkdir(); (root/"labels").write_bytes(b"aa")
    idx,snap=ar.build_index(root,["labels"],"recording",{}); store=Store()
    ar.publish(store,REMOTE,root,idx,snap,packed=True)
    altered=ar.load_remote_index(store,REMOTE)
    wrong=io.BytesIO()
    with zipfile.ZipFile(wrong,"w") as z:
        z.writestr("labels",b"bb")
    data=wrong.getvalue(); info=altered["packs"][0]
    info.update(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    store.files[REMOTE+"/packs/"+info["name"]]=data
    store.files[REMOTE+"/"+ar.INDEX]=ar.canonical(altered)
    with pytest.raises(ValueError,match="SHA-256"):
        ar.publish(store,REMOTE,root,idx,snap,packed=True)


def test_folder_id_shortcuts_stay_inside_dedicated_hierarchy():
    from trueskate_ai.data import drive_folders as df
    base=df.ROOT; parents=df.validate({base:"outer_id",base+"/round":"inner_id"})
    path=base+"/round/recording/packs"
    assert df.anchored(("copy","/private/tmp/upload",path),parents)==(
        ["--drive-root-folder-id","inner_id"],["copy","/private/tmp/upload","trueskate-drive-personal:recording/packs"])
    cloud=("copyto",path+"/a",path+"/b")
    assert df.anchored(cloud,parents)==(["--drive-root-folder-id","inner_id"],["copyto","trueskate-drive-personal:recording/packs/a","trueskate-drive-personal:recording/packs/b"])
    other=("copyto",path,"another-drive:folder")
    assert df.anchored(other,parents)==([],other)
    for cmd in [("cat",base+"-other/round"),("cat","another-drive:folder"),("lsjson","/tmp")]:
        assert df.anchored(cmd,parents)==([],cmd)
    with pytest.raises(ValueError):
        df.validate({base+"/../foo":"invalid"})


def test_exact_pack_reuse_requires_verified_receipt(tmp_path):
    root=tmp_path/"source";root.mkdir();(root/"shared.mp4").write_bytes(b"V"*(16*1024**2))
    (root/"labels.json").write_text("{}")
    idx,snap=ar.build_index(root,["labels.json","shared.mp4"],"recording",{})
    store=Store(); src=ar.DEFAULT_REMOTE+"/recordings/r/a"; dst=ar.DEFAULT_REMOTE+"/recordings/r/b"
    prior=ar.publish(store,src,root,idx,snap,packed=True)
    directory=tmp_path/"receipts";directory.mkdir()
    (directory/"a.index").write_bytes(store.cat(src+"/"+ar.INDEX))
    (directory/"a.json").write_text(json.dumps(prior))
    moves=[]
    def copy_cloud(source,target):
        moves.append((source,target));store.files[target]=store.files[source]
    store.copy_from_drive=copy_cloud
    other=ar.publish(store,dst,root,idx,snap,packed=True,pack_receipts=directory)
    assert len(moves)==1 and moves[0][0].startswith(src+"/packs/") and moves[0][1].startswith(dst+"/packs/")
    assert other["copied_from_drive_bytes"] >= 16*1024**2
    assert ar.restore(store,dst,tmp_path/"restored",expected_index=other["index_sha256"])["verified"]
    def missing_reference(source,target):
        raise RuntimeError("source unavailable")
    store.copy_from_drive=missing_reference
    fallback=ar.publish(store,dst+"-fallback",root,idx,snap,packed=True,pack_receipts=directory)
    assert "copied_from_drive_bytes" not in fallback and fallback["verified"]
    store.copy_from_drive=lambda source,target:store.files.update({target:b"wrong"})
    with pytest.raises(ValueError,match="remote pack"):
        ar.publish(store,dst+"-bad",root,idx,snap,packed=True,pack_receipts=directory)
    assert dst+"-bad/"+ar.INDEX not in store.files
    (directory/"a.index").write_bytes(b"wrong")
    with pytest.raises(ValueError,match="receipt"):
        ar.publish(store,dst+"2",root,idx,snap,packed=True,pack_receipts=directory)
    assert dst+"2/"+ar.INDEX not in store.files


def test_packed_upload_bounds_buffers_across_four_recordings(tmp_path):
    store=ar.Rclone();calls=[];store.run=lambda *args:calls.append(args)
    store.copy_members(tmp_path,ar.DEFAULT_REMOTE+"/recordings/r/a/packs",["metadata.zip"])
    args,=calls
    assert args[args.index("--transfers")+1]=="4"
    assert args[args.index("--drive-chunk-size")+1]=="16Mi" and "--immutable" in args


def test_bundle_index_reuses_exact_hashes_from_training_loader(recording, monkeypatch):
    *_, bundle, bundle_digest = recording
    digest = ar.digest
    payloads = {"frames.npy", "labels.json", "pts.npy"}
    expected = {name: digest(bundle / name) for name in payloads}

    def hash_other_members(path):
        assert path.name not in payloads
        return digest(path)

    monkeypatch.setattr(ar, "digest", hash_other_members)
    index, snapshot = idm.bundle_index(bundle)
    assert index["metadata"]["bundle_digest"] == bundle_digest
    assert {row["path"]: row["sha256"] for row in ar.members(index, payloads)} == expected
    assert ar.unchanged(bundle, snapshot)


def test_bundle_index_rejects_changed_member_after_loader_verifies_it(recording, monkeypatch):
    *_, bundle, _ = recording

    def load_then_mutate(manifest, *, member_hashes):
        checked = load_bundle(manifest, member_hashes=member_hashes)
        with (bundle / "frames.npy").open("ab") as output:
            output.write(b"changed")
        return checked

    monkeypatch.setattr(idm, "_load_timed_bundle", load_then_mutate)
    with pytest.raises(ValueError, match="bundle member changed during validation"):
        idm.bundle_index(bundle)


def test_real_rclone_resumes_an_upload_with_rebuilt_dates_but_refuses_new_contents(tmp_path):
    import os
    import shutil
    binary = shutil.which("rclone")
    if not binary:
        pytest.skip("rclone is not installed")
    source, target = tmp_path/"source", tmp_path/"target"
    source.mkdir(); target.mkdir()
    for name in ("a.zip", "b.zip"):
        (source/name).write_bytes(name.encode())
    store = ar.Rclone(binary)
    store.copy_members(source, str(target), ["a.zip"])
    os.utime(source/"a.zip", (1, 1))
    store.copy_members(source, str(target), ["a.zip", "b.zip"])
    assert (target/"b.zip").read_bytes() == b"b.zip"
    store.copy_index(b"{}", str(target/"index.json")); store.copy_index(b"{}", str(target/"index.json"))
    (source/"a.zip").write_bytes(b"other")
    with pytest.raises(Exception):
        store.copy_members(source, str(target), ["a.zip"])
    assert (target/"a.zip").read_bytes() == b"a.zip"
