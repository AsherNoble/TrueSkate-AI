import json
import hashlib

import numpy as np
import pytest
import torch

from trueskate_ai.idm.timed_contacts import SCHEMA,SPIN_XY,validate_labels,query_targets
from trueskate_ai.idm.timed_dataset import BUNDLE_SCHEMA,TimedWindows,load_bundle,pack,query_grid,select_episodes
from trueskate_ai.idm.timed_teacher import TimedTeacher,decode,loss_function
from trueskate_ai.idm.timed_training import score_episode


def labels():
    def stroke(k,a,b,xy):
        return dict(track=k,down_us=a,up_us=b,samples=[[a,*xy]],lift_xy=list(xy))
    rows=[stroke(1,3333,29006,[.75,.4]),stroke(0,5501,23777,[.25,.5]),
          stroke(2,7000,8501,SPIN_XY),stroke(2,30013,30750,SPIN_XY)]
    rows[1]["samples"].extend([[8061,.35,.55],[9972,.45,.57],[12907,.27,.52]])
    rows[1]["lift_xy"]=[.27,.52]
    return dict(schema=SCHEMA,timebase="native-video-us",source={"kind":"pico-usb-completion","admission":"passed",
                "video_sha256":"1"*64,"receipts_sha256":"2"*64,"clock_evidence_sha256":"3"*64},
                tracks_known=[True]*3,roles_known=[True]*2,contacts=rows,valid_intervals_us=[[0,5000000]])


def test_oracle_reconstructs_physical_tracks_spin_and_between_frame_pulse():
    lab=validate_labels(labels()); q=np.arange(0,34000,2000)
    truth=query_targets(lab,q)
    p={k:v.copy() for k,v in truth.items() if k not in ("roles","known")}
    for k in ("level","edges","moves"):
        p[k]=np.where(p[k],12.,-12.)
    events=decode(p,q,path="moves")
    assert [(c["track"],c["down_us"],c["up_us"]) for c in events]==[
        (c["track"],c["down_us"],c["up_us"]) for c in lab["contacts"]]
    counts,errors,_=score_episode(lab,events,0,34000)
    assert counts.tolist()==[4,4,4,4,0]
    assert np.max(errors)<1e-6


def test_heads_have_gradients_for_both_fingers_and_spin_mask():
    lab=labels();q=query_grid(0,50000)
    truth=query_targets(lab,q)
    target={k:torch.tensor(v)[None] for k,v in truth.items()}
    target["roles"][:]=False
    x=torch.randint(255,(1,4,3,32,16),dtype=torch.uint8)
    model=TimedTeacher(4)
    out=model(x,torch.arange(4)[None]/60,torch.tensor(q/1e6,dtype=torch.float32)[None])
    loss=loss_function(out,target);loss.backward()
    assert torch.isfinite(loss)
    assert (model.edges.weight.grad.norm(dim=1)>0).all()
    assert (model.board_edge_xy.weight.grad.norm(dim=1)>0).all()
    target["known"][:]=False
    assert loss_function(out,target).item()==0


def test_uncertain_visual_edge_spreads_evidence_and_masks_boundary_state():
    lab=labels()
    lab["contacts"][0]["down_interval_us"]=[1500,5500]
    truth=query_targets(validate_labels(lab),np.arange(0,12000,2000))
    soft=truth["soft_edges"][:,1,0]
    assert soft.sum()==pytest.approx(1)
    assert np.flatnonzero(soft>0).tolist()==[0,1,2]
    assert truth["level_known"][:,1].tolist()==[True,False,False,True,True,True]


def test_movement_order_only_supervised_where_measured():
    lab=labels()
    c=lab["contacts"][1]
    c["samples"]=[[5501,.25,.50],[7100,.3,.51],[8061,.35,.55],[9100,.40,.56],[12907,.27,.52]]
    c["sample_intervals_us"]=[[5501,5501],[7000,7200],[7920,8180],[9000,9200],[12807,13007]]
    q=np.arange(0,18000,2000)
    truth=query_targets(validate_labels(lab),q)
    # The 8061 us move may land on either side of 8000. Each bin definitely
    # has one other move; its second lane is uncertain. The later 9100 us
    # move has no fixed lane. The earlier 7100 us move stays in lane zero.
    assert truth["move_known"][3:5,0].tolist()==[[True,False],[True,False]]
    assert truth["move_identified"][3:5,0].tolist()==[[True,False],[False,False]]
    assert truth["move_lower"][3,0,0]==pytest.approx(.5)
    assert truth["move_upper"][3,0,0]==pytest.approx(.6)
    uncertain=(truth["xy_lower"]!=truth["xy_upper"]).any(axis=2)
    assert np.flatnonzero(uncertain[:,0]).tolist()==[4]
    assert truth["xy_lower"][4,0]==pytest.approx([.30,.51])
    assert truth["xy_upper"][4,0]==pytest.approx([.35,.55])
    assert not uncertain[:,1].any() and truth["move_known"][5:,0].all()
    target={k:torch.tensor(v)[None] for k,v in truth.items()}
    pred={k:torch.zeros_like(target[k],requires_grad=True)
          for k in ("level","edges","offsets","xy","edge_xy","moves","move_offsets","move_xy")}
    pred["move_offsets"]=torch.full_like(pred["move_offsets"],.55,requires_grad=True)
    with torch.no_grad():
        pred["xy"][0,4,0]=torch.tensor([.35,.55])  # new position is a permissible ordering
    loss_function(pred,target).backward()
    assert pred["moves"].grad[0,3,0,0]!=0 and pred["moves"].grad[0,3,0,1]==0
    assert pred["move_offsets"].grad[0,3,0,0]==0  # inside this measured interval
    assert np.all(pred["xy"].grad[0,4,0].numpy()==0)
    assert np.any(pred["xy"].grad[0,5,0].numpy()!=0)
    assert np.any(pred["move_xy"].grad[0,3,0,0].numpy()!=0)
    assert np.all(pred["move_xy"].grad[0,4,0].numpy()==0)


def test_uncertainty_crosses_query_window_and_rejects_inconsistent_samples():
    lab=labels()
    c=lab["contacts"][0]
    c["down_interval_us"]=[1500,5500]
    truth=query_targets(validate_labels(lab),np.arange(4000,10000,2000))
    assert truth["soft_edges"][0,1,0]>0 and not truth["level_known"][0,1]
    c["sample_intervals_us"]=[[2000,5500]]
    with pytest.raises(ValueError,match="intervals disagree"):
        validate_labels(lab)
    c["sample_intervals_us"]=[]
    with pytest.raises(ValueError,match="every completed"):
        validate_labels(lab)


def test_bundle_episodes_preserve_all_query_bins_across_window_boundaries(tmp_path):
    lab=labels()
    np.save(tmp_path/"frames.npy",np.zeros((300,288,128,3),dtype=np.uint8))
    np.save(tmp_path/"pts.npy",np.arange(300)/60)
    lp=tmp_path/"labels.json";lp.write_text(json.dumps(lab))
    row=dict(id="unit",group="fixture",park="fixture",deck="fixture",split="train",
        frames="frames.npy",pts="pts.npy",labels="labels.json",episodes=[[0,300]])
    manifest=tmp_path/"bundle.json"
    manifest.write_text(json.dumps(dict(schema=BUNDLE_SCHEMA,recordings=[row])))
    _,records=load_bundle(manifest)
    ds=TimedWindows(records,"train")
    assert sum(len(ds[i]["query_s"]) for i in range(len(ds)))==len(query_grid(0,round(299e6/60)))
    lab["source"]["kind"]="model1-prediction";lp.write_text(json.dumps(lab))
    with pytest.raises(ValueError,match="execution truth"):
        load_bundle(manifest)


def test_native_pack_binds_three_inputs_and_rejects_failed_clock(tmp_path,monkeypatch):
    import cv2
    video=tmp_path/"source.mp4"
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),60,(60,130))
    for i in range(130):
        writer.write(np.full((130,60,3),i,np.uint8))
    writer.release()
    receipts=tmp_path/"receipts.json";receipts.write_text("{}")
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    proof=dict(schema="pico-independent-video-clock-v1",status="passed",
               video_sha256=sha(video),receipts_sha256=sha(receipts))
    cp=tmp_path/"clock-evidence.json";cp.write_text(json.dumps(proof))
    lab=labels()
    lab["source"].update(video_sha256=sha(video),receipts_sha256=sha(receipts),clock_evidence_sha256=sha(cp))
    lp=tmp_path/"labels.json";lp.write_text(json.dumps(lab))
    row=dict(id="unit",group="fixture",split="train",park="fixture",deck="fixture",video=video.name,
             labels=lp.name,receipts=receipts.name,clock_evidence=cp.name,episodes=[[0,120]])
    sm=tmp_path/"sources.json";sm.write_text(json.dumps({"recordings":[row]}))
    dest=tmp_path/"packed"
    verified=[]
    monkeypatch.setattr("trueskate_ai.idm.timed_dataset._verify_capture",verified.append)
    assert pack(sm,dest)==load_bundle(dest/"bundle.json")[0]
    assert verified==[tmp_path]
    with pytest.raises(ValueError,match="requires a verified strict native clock"):
        pack(sm,tmp_path/"no-strict-clock",selected_only=True)
    # The current recorder already fully decodes a strict rational clock.
    # Packing must consume every RGB frame once and compare it to that clock.
    from trueskate_ai.collection import native_video
    native=native_video.native_frames
    frames=list(native(video))
    first=frames[0][1]
    native_clock=dict(width=first.width,height=first.height,time_base=str(first.time_base),
                      pts=[f.pts for _,f in frames])
    del frames
    native_path=tmp_path/"native-clock.json"
    native_path.write_text(json.dumps(native_clock))
    from fractions import Fraction
    def write_pts():
        (tmp_path/"native_pts.json").write_text(json.dumps([
            float(t*Fraction(native_clock["time_base"])) for t in native_clock["pts"]]))
    write_pts()
    passes=[]
    converted=[]
    class FrameProxy:
        def __init__(self,i,frame):self.i,self.frame=i,frame
        def __getattr__(self,key):return getattr(self.frame,key)
        def to_ndarray(self,*a,**kw):
            converted.append(self.i)
            return self.frame.to_ndarray(*a,**kw)
    def counted(path):
        passes.append(path)
        for i,(t,f) in enumerate(native(path)):yield t,FrameProxy(i,f)
    monkeypatch.setattr(native_video,"native_frames",counted)
    second=tmp_path/"strict"
    assert pack(sm,second)==load_bundle(second/"bundle.json")[0]
    assert passes==[video]
    for name in ("frames.npy","pts.npy","labels.json"):
        assert (second/"unit"/name).read_bytes()==(dest/"unit"/name).read_bytes()
    assert converted==list(range(130))
    converted.clear();passes.clear()
    sparse=tmp_path/"selected"
    identity=pack(sm,sparse,selected_only=True)
    sparse_manifest=sparse/"bundle.json"
    loaded_identity,records=load_bundle(sparse_manifest)
    assert identity==loaded_identity and records[0][0]["packed_intervals"]==[[0,120]]
    assert passes==[video] and converted==list(range(120))
    full=np.load(second/"unit"/"frames.npy")
    actual=records[0][1]
    assert actual.shape==full.shape and np.array_equal(actual[:120],full[:120])
    assert not actual[120:].any()
    assert (sparse/"unit"/"pts.npy").read_bytes()==(second/"unit"/"pts.npy").read_bytes()
    assert (sparse/"unit"/"labels.json").read_bytes()==(second/"unit"/"labels.json").read_bytes()
    meta=json.loads(sparse_manifest.read_text())
    meta["recordings"][0]["packed_intervals"]=[[1,120]]
    sparse_manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="unwritten native RGB"):
        load_bundle(sparse_manifest)
    meta["recordings"][0]["packed_intervals"]=[[0,120],[119,10]]
    sparse_manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="invalid packed native frame ranges"):
        load_bundle(sparse_manifest)
    # Explicit direct transform writes only the same admitted native indices,
    # and is reproducible by the helper shared with expert movie inference.
    from trueskate_ai.idm.timed_dataset import DIRECT_FRAME_TRANSFORM,make_frame_transform
    monkeypatch.setattr(native_video,"native_frames",native)
    direct=tmp_path/"direct"
    pack(sm,direct,selected_only=True,frame_transform=DIRECT_FRAME_TRANSFORM)
    _,direct_rows=load_bundle(direct/"bundle.json")
    assert direct_rows[0][0]["frame_transform"]==DIRECT_FRAME_TRANSFORM
    transform=make_frame_transform(DIRECT_FRAME_TRANSFORM)
    expected=np.stack([transform(f) for i,(_,f) in enumerate(native(video)) if i<120])
    assert np.array_equal(direct_rows[0][1][:120],expected)
    assert not direct_rows[0][1][120:].any()
    assert (direct/"unit"/"pts.npy").read_bytes()==(second/"unit"/"pts.npy").read_bytes()
    assert (direct/"unit"/"labels.json").read_bytes()==(second/"unit"/"labels.json").read_bytes()
    direct_meta=json.loads((direct/"bundle.json").read_text())
    direct_meta["recordings"][0]["frame_transform"]="unsupported"
    (direct/"bundle.json").write_text(json.dumps(direct_meta))
    with pytest.raises(ValueError,match="unsupported timed RGB"):
        load_bundle(direct/"bundle.json")
    # A mismatched PTS in a frame that would not be RGB-converted still rejects.
    native_clock["pts"][125]+=1
    native_path.write_text(json.dumps(native_clock));write_pts()
    with pytest.raises(ValueError,match="strict export clock"):
        pack(sm,tmp_path/"bad-unselected-pts",selected_only=True)
    assert not (tmp_path/"bad-unselected-pts").exists()
    native_clock["pts"][125]-=1
    native_clock["pts"][50]+=1
    native_path.write_text(json.dumps(native_clock))
    with pytest.raises(ValueError,match="saved native PTS disagree"):
        pack(sm,tmp_path/"mismatch-pts")
    write_pts()  # Even internally consistent sidecars must match the actual decoded video.
    with pytest.raises(ValueError,match="strict export clock"):
        pack(sm,tmp_path/"mismatch-video")
    assert not (tmp_path/"mismatch-video").exists()
    proof["status"]="failed";cp.write_text(json.dumps(proof))
    lab["source"]["clock_evidence_sha256"]=sha(cp)
    lp.write_text(json.dumps(lab))
    with pytest.raises(ValueError,match="does not qualify"):
        pack(sm,tmp_path/"invalid")
    assert not (tmp_path/"invalid").exists()


def test_selector_keeps_disjoint_episodes_with_real_events_in_each():
    lab=labels()
    lab["valid_intervals_us"]=[[0,25_000_000]]
    lab["contacts"]=[]
    for i in range(2,22):
        stamp=i*1_000_000
        lab["contacts"].append(dict(track=0,down_us=stamp,up_us=stamp+50_000,
                                   samples=[[stamp,.3,.4]],lift_xy=[.3,.4]))
    selected=select_episodes(np.arange(1400)/60,lab,{600:1,300:1,120:1})
    assert sorted(n for _,n in selected)==[120,300,600]
    assert all(a+n<=b for (a,n),(b,_) in zip(selected,selected[1:]))


def test_conservative_training_cap_is_shared_across_candidates(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"/"idm"))
    try:
        from train_trick_modal import reserve_timed_budget
        ledger=tmp_path/"reservations.json"
        reserve_timed_budget(ledger,"candidate1",11*3600,19.99)
        with pytest.raises(ValueError,match="cumulative"):
            reserve_timed_budget(ledger,"candidate2",11*3600,19.99)
        assert len(json.loads(ledger.read_text()))==1
    finally:
        sys.path.pop(0)


@pytest.fixture
def synthetic_recursive_bundle(tmp_path):
    """Three disjoint synthetic recordings; no past training data."""
    from trueskate_ai.collection.skateboards import CATALOGUE, PARKS
    rows = []
    for i, split in enumerate(("train", "validation", "test")):
        name = f"fixture-{split}"
        folder = tmp_path/name
        folder.mkdir()
        frames = np.zeros((120,288,128,3), dtype=np.uint8)
        frames[:, :, :, 0] = i
        frames[:5, 100:120, 40:60, 1] = 255
        np.save(folder/"frames.npy", frames)
        np.save(folder/"pts.npy", np.arange(120)/60)
        lab = labels()
        lab["source"].update(video_sha256=str(i+1)*64, park=PARKS[0], skateboard=i)
        (folder/"labels.json").write_text(json.dumps(lab))
        rows.append(dict(id=name,group=name,park=PARKS[0],skateboard=i,split=split,
            frames=f"{name}/frames.npy",pts=f"{name}/pts.npy",labels=f"{name}/labels.json",
            episodes=[[0,120]]))
    (tmp_path/"skateboards.json").write_bytes(CATALOGUE.read_bytes())
    manifest=tmp_path/"bundle.json"
    manifest.write_text(json.dumps(dict(schema=BUNDLE_SCHEMA,recordings=rows)))
    return manifest


def finger_file(manifest):
    """Name the fixture's board touches and leave every finger undefined."""
    from trueskate_ai.idm import finger_labels
    recordings = {}
    for row in json.loads(manifest.read_text())["recordings"]:
        path = manifest.parent/row["labels"]
        lab = json.loads(path.read_text())
        for i, c in enumerate(lab["contacts"]):
            c["gesture_id"] = f"t{i}"
        path.write_text(json.dumps(lab))
        recordings[row["id"]] = dict(labels_sha256=finger_labels.file_sha256(path), touches={
            c["gesture_id"]: dict(finger="undefined", reason="random") for c in lab["contacts"] if c["track"] < 2})
    path = manifest.with_name("finger-labels.json")
    path.write_text(json.dumps(dict(schema=finger_labels.SCHEMA, recordings=recordings)))
    return path


def test_collection_combine_requires_links_without_changing_other_callers(synthetic_recursive_bundle, monkeypatch):
    import os
    from trueskate_ai.idm.timed_dataset import combine_bundles
    src = synthetic_recursive_bundle
    root = src.parent
    linked = root / "linked"
    combine_bundles([src], linked, require_hardlinks=True)
    for row in json.loads(src.read_bytes())["recordings"]:
        for key in ("frames", "labels", "pts"):
            assert (root / row[key]).samefile(linked / row[key])

    def no_space(*_):
        raise OSError("hard links unavailable")

    monkeypatch.setattr(os, "link", no_space)
    with pytest.raises(OSError, match="hard links unavailable"):
        combine_bundles([src], root / "failed", require_hardlinks=True)
    assert not (root / "failed").exists()
    copied = combine_bundles([src], root / "copied")
    assert copied["bundle"] == load_bundle(linked / "bundle.json")[0]


def test_recut_reuses_only_complete_digest_bound_rgb(synthetic_recursive_bundle):
    import shutil
    from trueskate_ai.idm.timed_recut import _verified_admitted_frames

    source=synthetic_recursive_bundle
    folder=source.parent/"capture"
    bundle=folder/"admitted-bundle"
    bundle.mkdir(parents=True)
    data=json.loads(source.read_text())
    row=data["recordings"][0]
    for key in ("frames","pts","labels"):
        path=bundle/row[key]
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(source.parent/row[key],path)
    shutil.copyfile(source.parent/"skateboards.json",bundle/"skateboards.json")
    row["packed_intervals"]=[[0,120]]
    data["recordings"]=[row]
    manifest=bundle/"bundle.json"
    manifest.write_text(json.dumps(data))
    times=np.load(bundle/row["pts"]).tolist()
    admission=dict(bundle_digest=load_bundle(manifest)[0],labels_sha256=hashlib.sha256((bundle/row["labels"]).read_bytes()).hexdigest())
    reuse=lambda intervals: _verified_admitted_frames(folder,admission,row,times,intervals)
    assert np.array_equal(reuse([[10,80]])[10:90],np.load(bundle/row["frames"])[10:90])
    assert reuse([[100,30]]) is None
    with pytest.raises(ValueError,match="timestamps or labels"):
        _verified_admitted_frames(folder,admission,row,[t+.001 for t in times],[[10,80]])
    admission["bundle_digest"]="0"*64
    with pytest.raises(ValueError,match="digest"):
        reuse([[10,80]])
    (bundle/row["frames"]).unlink()
    assert reuse([[10,80]]) is None


def test_recursive_bundle_upload_includes_catalogue_and_identity(synthetic_recursive_bundle,monkeypatch):
    import contextlib
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    import sys

    path=Path(__file__).resolve().parents[1]/"scripts/idm/train_trick_modal.py"
    spec=importlib.util.spec_from_file_location("timed_upload_contract",path)
    wrapper=importlib.util.module_from_spec(spec);spec.loader.exec_module(wrapper)
    files={}
    class Batch:
        def put_file(self,local,remote):
            files[remote]=Path(local).read_bytes()
    @contextlib.contextmanager
    def batch_upload(force):
        assert force is False
        yield Batch()
    volume=SimpleNamespace(batch_upload=batch_upload)
    monkeypatch.setitem(sys.modules,"modal",SimpleNamespace(Volume=SimpleNamespace(from_name=lambda *a,**k:volume)))

    manifest=synthetic_recursive_bundle
    identity,_=load_bundle(manifest)
    assert wrapper.upload_timed(manifest.parent)["bundle_hash"]==identity
    assert files[f"/{identity}/skateboards.json"]==(manifest.parent/"skateboards.json").read_bytes()
    for relative in ["bundle.json",*(str(p.relative_to(manifest.parent)) for p in manifest.parent.glob("fixture-*/*"))]:
        assert files[f"/{identity}/{relative}"]==(manifest.parent/relative).read_bytes()


@pytest.mark.parametrize("direct",[False,True])
def test_recursive_timed_teacher_train_resume_and_preflight(synthetic_recursive_bundle,direct,monkeypatch):
    from trueskate_ai.idm.timed_training import bundle_preflight, train, load_model
    manifest=synthetic_recursive_bundle
    from trueskate_ai.idm.timed_dataset import DIRECT_FRAME_TRANSFORM,LEGACY_FRAME_TRANSFORM,make_frame_transform
    if direct:
        data=json.loads(manifest.read_text());data["recordings"][0]["frame_transform"]=DIRECT_FRAME_TRANSFORM
        manifest.write_text(json.dumps(data))
    preflight=bundle_preflight(manifest,width=12)
    assert preflight["trainable"] and preflight["parameters"]==97723
    assert preflight["splits"]["train"]["windows"]==1
    assert preflight["splits"]["train"]["contacts"]=={0:1,1:1,2:2}
    assert preflight["splits"]["train"]["simultaneous_contact_pairs"]=={"0+1":1,"0+2":1,"1+2":1}
    out=manifest.parent/"run"
    history=train(manifest,out,epochs=1,width=12,device="cpu",expected_bundle=preflight["bundle"])
    assert len(history)==1 and history[0]["epoch"]==1
    history=train(manifest,out,epochs=2,width=12,device="cpu",resume=True)
    assert len(history)==2 and history[-1]["epoch"]==2
    _,chosen=load_model(out/"best.pt","cpu")
    assert chosen["config"]["bundle"]==preflight["bundle"]
    assert chosen["epoch"] in (1,2)
    assert chosen["config"].get("frame_transform",LEGACY_FRAME_TRANSFORM)==(DIRECT_FRAME_TRANSFORM if direct else LEGACY_FRAME_TRANSFORM)
    if direct:assert chosen["config"]["training_frame_transforms"]=={DIRECT_FRAME_TRANSFORM:1}
    from scripts.idm.train_trick_modal import summary
    info=summary(out)
    assert info["chosen_epoch"]==chosen["epoch"] and info["epochs"]==2
    assert info["bundle"]==preflight["bundle"]
    assert len(info["epoch_seconds"])==2
    # Recursive inference is runnable on a fresh video without spending GPU.
    import cv2
    from trueskate_ai.idm.timed_training import export_video
    video=manifest.parent/"held-out-synthetic.mp4"
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),60,(64,144))
    assert writer.isOpened()
    for i in range(120):
        writer.write(np.full((144,64,3),i,np.uint8))
    writer.release()
    from trueskate_ai.idm import timed_training
    used=[]
    def transform(version):
        used.append(version)
        return make_frame_transform(version)
    monkeypatch.setattr(timed_training,"make_frame_transform",transform)
    exported=export_video(out/"best.pt",video,"cpu")
    assert used==[DIRECT_FRAME_TRANSFORM if direct else LEGACY_FRAME_TRANSFORM]
    assert exported["source"].get("frame_transform",LEGACY_FRAME_TRANSFORM)==used[0]
    assert exported["source"]["kind"]=="model1-prediction"
    assert exported["source"]["training_bundle"]==preflight["bundle"]
    assert exported["roles_known"]==[False,False]
    with pytest.raises(ValueError,match="resume bundle"):
        train(manifest,out,epochs=3,width=4,device="cpu",resume=True)


def test_timed_job_reuse_does_not_reserve_or_relaunch_another_job(tmp_path):
    from types import SimpleNamespace
    from scripts.idm.train_trick_modal import execute
    job=tmp_path/"job.json"
    ledger=tmp_path/"ledger.json"
    prior=dict(job_id="fc-offline-fixture",timed_launch=dict(run="original",bundle_hash="1"*64,
               recipe=dict(epochs=2,base_channels=12),seconds=1200,resume=False))
    job.write_text(json.dumps(prior))
    args=SimpleNamespace(command="train",run="original",bundle_hash="1"*64,epochs=2,
                         base_channels=12,pico=False,timed=True,max_seconds=1200,
                         approved_budget_usd=19.99,job_file=job,budget_ledger=ledger)
    assert execute(args)==prior
    assert not ledger.exists()
    args.run="another"
    with pytest.raises(ValueError,match="different timed launch"):
        execute(args)
    assert not ledger.exists()


@pytest.mark.parametrize("selected_only",[False,True])
def test_compact_bundle_preserves_admitted_pixels_times_labels_and_windows(synthetic_recursive_bundle,selected_only):
    from copy import deepcopy
    from trueskate_ai.idm.timed_training import bundle_preflight
    from trueskate_ai.idm.timed_dataset import compact_bundle

    manifest=synthetic_recursive_bundle
    data=json.loads(manifest.read_text())
    row=data["recordings"][0]
    row["episodes"]=[[10,120],[220,120]]
    # Unused gaps include deliberately different frames and native timestamp
    # representations. The admitted slices must be identical, not recomputed.
    frames=np.zeros((360,288,128,3),dtype=np.uint8)
    for i in range(len(frames)):
        frames[i,:,:,1]=i%255
    if selected_only:
        row["packed_intervals"]=row["episodes"]
        frames[:10]=0;frames[130:220]=0;frames[340:]=0
    raw_times=np.arange(len(frames))/60
    np.save(manifest.parent/row["frames"],frames)
    np.save(manifest.parent/row["pts"],raw_times)
    lp=manifest.parent/row["labels"]
    original=json.loads(lp.read_text())
    original["valid_intervals_us"]=[[0,6000000]]
    events=[]
    for delta in (500000,4000000):
        for c in deepcopy(original["contacts"]):
            c["down_us"]+=delta
            c["up_us"]+=delta
            for sample in c["samples"]:
                sample[0]+=delta
            events.append(c)
    original["contacts"]=events
    lp.write_text(json.dumps(original))
    manifest.write_text(json.dumps(data))

    source_identity,sources=load_bundle(manifest)
    preflight=bundle_preflight(manifest)
    out=manifest.parent/"compacted"
    result=compact_bundle(manifest,out)
    assert result["compact_of"]==source_identity and result["compact_bytes"]<result["source_bytes"]
    identity,records=load_bundle(out/"bundle.json")
    assert identity==result["bundle"] and identity!=source_identity
    rewritten=records[0][0]
    assert rewritten["source_episodes"]==row["episodes"]
    assert "packed_intervals" not in rewritten
    if selected_only:
        assert rewritten["source_packed_intervals"]==row["packed_intervals"]
    assert rewritten["episodes"]==[[0,120],[120,120]]
    assert rewritten["source_member_sha256"]["labels"]==hashlib.sha256(lp.read_bytes()).hexdigest()
    assert (out/rewritten["labels"]).read_bytes()==lp.read_bytes()
    assert np.array_equal(np.load(out/rewritten["frames"]), np.concatenate([frames[10:130],frames[220:340]]))
    assert np.array_equal(np.load(out/rewritten["pts"]), np.concatenate([raw_times[10:130],raw_times[220:340]]))
    assert bundle_preflight(out/"bundle.json")["splits"]==preflight["splits"]
    for split in ("train","validation","test"):
        raw,packed=TimedWindows(sources,split),TimedWindows(records,split)
        assert len(raw)==len(packed)
        for i in range(len(raw)):
            assert all(torch.equal(raw[i][key],packed[i][key]) for key in raw[i])
    assert load_bundle(manifest)[0]==source_identity
    with pytest.raises(ValueError,match="original admitted"):
        compact_bundle(out/"bundle.json",manifest.parent/"recursive-compaction")
    (manifest.parent/"timed-test-exposure.json").touch()
    with pytest.raises(ValueError,match="already exposed"):
        compact_bundle(manifest,manifest.parent/"after-test")


def test_repeated_episode_quota_finds_non_descending_feasible_order(monkeypatch):
    from trueskate_ai.idm import timed_dataset
    valid={(0,120),(120,600),(720,300),(1020,120)}
    calls=[]
    def admissible(t,lab,a,n):
        calls.append((a,n))
        return (a,n) in valid
    monkeypatch.setattr(timed_dataset,'oracle_episode',admissible)
    t=np.arange(1160)/60
    quotas={600:1,300:1,120:2}
    assert select_episodes(t,labels(),quotas)==[[0,120],[120,600],[720,300],[1020,120]]
    assert len(calls)==len(set(calls))  # raw oracle never skips or rechecks a candidate
    valid.remove((1020,120))
    with pytest.raises(ValueError,match='cannot supply all requested'):
        select_episodes(t,labels(),quotas)


def test_repeated_short_options_share_exact_oracle_checks_and_maximize_short_yield(monkeypatch):
    from trueskate_ai.idm import timed_dataset
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
    from run_timed_pico_campaign import repeat_short_options
    valid={(0,300),(0,120),(120,120),(240,120),(360,120)}
    calls=[]
    def admissible(t,lab,a,n):
        calls.append((a,n));return (a,n) in valid
    monkeypatch.setattr(timed_dataset,'oracle_episode',admissible)
    chosen=timed_dataset.select_episode_options(np.arange(600)/60,labels(),repeat_short_options(4))
    assert chosen==[[0,120],[120,120],[240,120],[360,120]]
    assert len(calls)==len(set(calls))
    valid.add((0,600));calls.clear()
    # A qualified long clip is explicitly preferred over a higher count of
    # short clips, but never overlaps them or exceeds the requested quota.
    chosen=timed_dataset.select_episode_options(np.arange(600)/60,labels(),repeat_short_options(4))
    assert chosen==[[0,600]]
    assert len(calls)==len(set(calls))


def test_repeated_short_ties_favor_mixed_lengths(monkeypatch):
    from trueskate_ai.idm import timed_dataset
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
    from run_timed_pico_campaign import repeat_short_options
    valid={(0,300),(300,300),(0,120),(120,120),(300,120)}
    monkeypatch.setattr(timed_dataset,'oracle_episode',lambda t,lab,a,n:(a,n) in valid)
    chosen=timed_dataset.select_episode_options(np.arange(700)/60,labels(),repeat_short_options(2))
    assert {n for _,n in chosen}=={120,300} and len(chosen)==2


def test_continuous_dense_selection_counts_only_oracle_valid_nonoverlapping_clips(monkeypatch):
    from trueskate_ai.idm import timed_dataset
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
    from run_timed_pico_campaign import choose_episodes
    valid={(0,600),(600,300),*((900+i*120,120) for i in range(10))}
    calls=[]
    def admissible(t,lab,a,n):
        calls.append((a,n));return (a,n) in valid
    monkeypatch.setattr(timed_dataset,'oracle_episode',admissible)
    pts=np.arange(2400)/60
    chosen=choose_episodes(pts,labels(),smoke=False,remaining=20,clips_per_recording=12,repeat_short_windows=True)
    assert len(chosen)==12 and {n for _,n in chosen}=={120,300,600}
    assert all(a+n<=b for (a,n),(b,_) in zip(chosen,chosen[1:]))
    assert len(calls)==len(set(calls))
    chosen=choose_episodes(pts,labels(),smoke=False,remaining=3,clips_per_recording=12,repeat_short_windows=True)
    assert len(chosen)==3 and {n for _,n in chosen}=={120,300,600}
    # In a different movie the high count takes precedence over one long.
    valid={(i*120,120) for i in range(12)}|{(0,600)}
    chosen=choose_episodes(pts,labels(),smoke=False,clips_per_recording=12,repeat_short_windows=True)
    assert len(chosen)==12 and {n for _,n in chosen}=={120}


def test_continuous_high_cap_is_bound_to_new_source_profile(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
    from run_timed_pico_campaign import recording_clip_cap,CONTINUOUS_PROFILE
    state=dict(clips_per_recording=4,continuous_clips_per_recording=12)
    old=tmp_path/'old.json';old.write_text('{}')
    new=tmp_path/'new.json';new.write_text(json.dumps(dict(timing_profile=CONTINUOUS_PROFILE)))
    assert recording_clip_cap(state,dict(plan=str(old)))==4
    assert recording_clip_cap(state,dict(plan=str(new)))==12
    assert recording_clip_cap(dict(clips_per_recording=4),dict(plan=str(new)))==4


def test_native_overlap_policy_uses_widest_sufficient_exact_stride_and_unique_spans(monkeypatch):
    from trueskate_ai.idm import timed_dataset as td
    # At stride60 only 6 valid; stride30 supplies 12, enough for 10.
    monkeypatch.setattr(td,'oracle_episode',lambda t,lab,a,n:n==120 and a<360 and a%30==0)
    selected,policy=td.choose_overlap_profile(np.arange(480)/60,labels(),10)
    assert policy==dict(profile=td.OVERLAP_PROFILE,stride_frames=30)
    assert len(selected)==10 and len(set(map(tuple,selected)))==10
    assert all(a%30==0 for a,_ in selected)
    assert td.choose_overlap_profile(np.arange(480)/60,labels(),6)[1]['stride_frames']==60
    selected,policy=td.choose_overlap_profile(np.arange(480)/60,labels(),20)
    assert len(selected)==12 and policy['stride_frames']==30  # tie wins widest
    with pytest.raises(ValueError,match='duplicate'):
        td.validate_episode_spans(dict(episodes=[[0,120],[0,120]],episode_selection=policy),480)


def test_overlap_membership_compacts_native_union_once_and_legacy_stays_disjoint(synthetic_recursive_bundle):
    from copy import deepcopy
    from trueskate_ai.idm import timed_dataset as td
    manifest=synthetic_recursive_bundle;data=json.loads(manifest.read_text());row=data['recordings'][0]
    selection=dict(profile=td.OVERLAP_PROFILE,stride_frames=60)
    episodes=[[0,120],[60,120],[120,120],[240,120]]
    row.update(episodes=episodes,episode_selection=selection,packed_intervals=[[0,360]])
    frames=np.zeros((360,288,128,3),np.uint8)
    for i in range(len(frames)):frames[i,:,:,1]=i%255
    times=np.arange(len(frames))/60
    np.save(manifest.parent/row['frames'],frames);np.save(manifest.parent/row['pts'],times)
    path=manifest.parent/row['labels'];lab=json.loads(path.read_text())
    lab['valid_intervals_us']=[[0,6000000]]
    events=[]
    for delta in (1100000,2200000,4500000):
        for c in deepcopy(lab['contacts']):
            c['down_us']+=delta;c['up_us']+=delta
            for sample in c['samples']:sample[0]+=delta
            events.append(c)
    lab['contacts']=events;path.write_text(json.dumps(lab));manifest.write_text(json.dumps(data))
    identity,records=td.load_bundle(manifest)
    assert len(td.TimedWindows(records,row['split']))==4
    assert td.evaluation_episodes(row)==[[0,240],[240,120]]
    out=manifest.parent/'overlap-compact'
    result=td.compact_bundle(manifest,out)
    _,compact=td.load_bundle(out/'bundle.json');packed=compact[0][0]
    assert result['compact_of']==identity and packed['source_episodes']==episodes and packed['episodes']==episodes
    assert len(compact[0][2])==360 and np.array_equal(compact[0][1],frames)
    assert np.all(np.diff(compact[0][2])>0)
    del row['episode_selection'];manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='overlapping'):td.load_bundle(manifest)


def test_prospective_overlap_policy_excludes_all_earlier_ids(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
    from run_timed_pico_campaign import recording_clip_cap,overlap_policy,CONTINUOUS_PROFILE
    old=tmp_path/'old.json';old.write_text(json.dumps(dict(timing_profile=CONTINUOUS_PROFILE)))
    state=dict(clips_per_recording=4,continuous_clips_per_recording=12,
               continuous_overlap_selection=dict(strides=[60,30,15],cap=20,historical_ids=['old']))
    assert overlap_policy(state,dict(id='old',plan=str(old))) is None
    assert recording_clip_cap(state,dict(id='old',plan=str(old)))==12
    assert recording_clip_cap(state,dict(id='new',plan=str(old)))==20


def test_combine_joins_one_recording_bundles_and_test_scores_once(synthetic_recursive_bundle):
    from pathlib import Path
    from trueskate_ai.idm.timed_dataset import combine_bundles
    from trueskate_ai.idm.timed_training import test_once, train
    root=synthetic_recursive_bundle.parent
    data=json.loads(synthetic_recursive_bundle.read_text())
    singles=[]
    for row in data["recordings"]:
        single=root/f"single-{row['id']}"
        (single/row["id"]).mkdir(parents=True)
        for key in ("frames","pts","labels"):
            (single/row[key]).write_bytes((root/row[key]).read_bytes())
        (single/"skateboards.json").write_bytes((root/"skateboards.json").read_bytes())
        (single/"bundle.json").write_text(json.dumps(dict(schema=BUNDLE_SCHEMA,recordings=[row])))
        singles.append(single/"bundle.json")
    out=root/"combined"
    result=combine_bundles(singles,out)
    assert result["recordings"]==3 and result["episodes"]==3
    identity,records=load_bundle(out/"bundle.json")
    assert identity==result["bundle"]
    assert sorted(r[0]["split"] for r in records)==["test","train","validation"]
    for row,frames,_,_ in records:
        assert np.array_equal(frames,np.load(root/f"{row['id']}/frames.npy"))
    with pytest.raises(FileExistsError):
        combine_bundles(singles,out)
    with pytest.raises(ValueError,match="duplicate"):
        combine_bundles(singles+singles[:1],root/"twice")
    run=root/"run"
    train(out/"bundle.json",run,epochs=1,width=4,device="cpu",expected_bundle=identity,lr=3e-4)
    assert torch.load(run/"latest.pt",weights_only=False)["config"]["lr"]==3e-4
    scored=test_once(out/"bundle.json",run,"cpu",expected_bundle=identity)
    assert scored["bundle"]==identity and scored["epoch"]==1 and "strict_f1" in scored["test"]
    assert set(scored["test"]["matched_error_summary"])=={"all","track-0","track-1","track-2"}
    assert json.loads((run/"test-results.json").read_text())==scored
    with pytest.raises(FileExistsError):
        test_once(out/"bundle.json",run,"cpu")
    # A second run on the same bundle never scores its test split again.
    again=root/"run-2"
    train(out/"bundle.json",again,epochs=1,width=4,device="cpu",expected_bundle=identity)
    with pytest.raises(FileExistsError):
        test_once(out/"bundle.json",again,"cpu",expected_bundle=identity)
    assert not (again/"test-exposure.json").exists() and not (again/"test-results.json").exists()
    assert json.loads((root/"test-exposure"/f"{identity}.json").read_text())["run"]=="run"
    from scripts.idm.train_trick_modal import summary
    assert summary(run)["test"]==scored


@pytest.mark.parametrize("count",[2,130,128+120,400])
def test_streaming_inference_matches_whole_segment(count):
    from trueskate_ai.idm.timed_training import StreamingInference, infer_arrays
    from trueskate_ai.idm.timed_teacher import TimedTeacher
    torch.manual_seed(1)
    base=TimedTeacher(4)
    class Pulsing(torch.nn.Module):
        # Periodic activity on top of the real network, so decode finds contacts.
        def forward(self,video,frame_s,query_s):
            out=base(video,frame_s,query_s)
            wave=torch.sin(query_s*25)[...,None]
            out["level"]=out["level"]+6*wave
            out["edges"]=out["edges"]+6*torch.cos(query_s*25)[...,None,None]*torch.tensor([1.,-1.])
            return out
    model=Pulsing()
    rng=np.random.default_rng(count)
    frames=rng.integers(0,255,(count,288,128,3),dtype=np.uint8)
    pts=np.cumsum(rng.integers(15000,18500,count)).astype(np.int64)
    whole=infer_arrays(model,frames,pts,"cpu")
    stream=StreamingInference(model,"cpu")
    for t,f in zip(pts,frames):
        stream.push(int(t),f)
    q,events=stream.finish()
    assert np.array_equal(q,whole[0])
    assert json.dumps(events)==json.dumps(whole[1])
    assert count<200 or len(events)>2
    assert len(stream.frames)<=WINDOW_LIMIT
WINDOW_LIMIT=120+8+7+1


def test_onoff_weight_scales_only_contact_on_off_terms():
    lab=labels();q=query_grid(0,50000)
    target={k:torch.tensor(v)[None] for k,v in query_targets(lab,q).items()}
    target["roles"][:]=True  # no swapped-order minimum, so the loss is linear in the weight
    model=TimedTeacher(4)
    torch.manual_seed(0)
    out=model(torch.randint(255,(1,4,3,32,16),dtype=torch.uint8),torch.arange(4)[None]/60,
              torch.tensor(q/1e6,dtype=torch.float32)[None])
    base,heavy,heavier=(loss_function(out,target,w).item() for w in (1.,3.,10.))
    assert base<heavy<heavier
    # Linear in the weight: the difference is exactly the on/off part.
    assert abs((heavier-base)-4.5*(heavy-base))<1e-4*heavier


def test_v2_warm_start_scores_init_as_epoch_zero_and_stops_on_patience(synthetic_recursive_bundle,monkeypatch):
    from trueskate_ai.idm import timed_training
    from trueskate_ai.idm.timed_training import train, load_model
    manifest=synthetic_recursive_bundle
    first=manifest.parent/"v1"
    train(manifest,first,epochs=1,width=4,device="cpu")
    scores=iter([.5,.2,.3,.1,.9])
    real=timed_training.evaluate
    def scored(*a,**k):
        val=real(*a,**k)
        if k:  # the training score never selects a checkpoint
            return val
        val["event_f1"]=next(scores);val["strict_f1"]=0.
        return val
    monkeypatch.setattr(timed_training,"evaluate",scored)
    out=manifest.parent/"v2"
    history=train(manifest,out,epochs=10,width=4,device="cpu",init=first/"best.pt",onoff_weight=3.,patience=2,lr=1e-4)
    # Epoch 0 (the warm start) stays best; two worse epochs stop the run before the 0.9 epoch.
    assert [row["epoch"] for row in history]==[0,1,2]
    _,chosen=load_model(out/"best.pt","cpu")
    assert chosen["epoch"]==0
    assert chosen["config"]["onoff_weight"]==3. and chosen["config"]["patience"]==2
    assert chosen["config"]["select"]=="event_f1" and len(chosen["config"]["init"])==64
    # Resuming a finished early stop trains nothing more.
    assert train(manifest,out,epochs=10,width=4,device="cpu",init=first/"best.pt",onoff_weight=3.,patience=2,
                 lr=1e-4,resume=True)==history
    with pytest.raises(ValueError,match="same width"):
        train(manifest,manifest.parent/"v2b",epochs=1,width=8,device="cpu",init=first/"best.pt")


def test_grown_checkpoint_warm_starts_with_its_own_architecture_and_resumes(synthetic_recursive_bundle):
    from trueskate_ai.idm.timed_growth import grow_checkpoint
    from trueskate_ai.idm.timed_training import evaluate, load_bundle, load_model, train
    manifest=synthetic_recursive_bundle
    train(manifest,manifest.parent/"v2",epochs=1,width=4,device="cpu")
    small,ck=load_model(manifest.parent/"v2"/"best.pt","cpu")
    grown=manifest.parent/"v3-init.pt"
    torch.save(grow_checkpoint(ck,noise=0.),grown)
    out=manifest.parent/"v3"
    history=train(manifest,out,epochs=1,device="cpu",init=grown,lr=1e-4)  # no width: taken from the checkpoint
    _,records=load_bundle(manifest)
    # Epoch 0 scores the grown model, which predicts what v2 predicted.
    assert history[0]["validation"]==evaluate(small,records,"validation","cpu")
    model,data=load_model(out/"latest.pt","cpu")
    assert data["config"]["width"]>4 and data["config"]["extra_temporal"]==1 and data["config"]["weighted_norm"]
    assert len(model.temporal_extra)==1
    history=train(manifest,out,epochs=2,device="cpu",init=grown,lr=1e-4,resume=True)
    assert [row["epoch"] for row in history]==[0,1,2]
    with pytest.raises(ValueError,match="same width"):
        train(manifest,manifest.parent/"v3b",epochs=1,width=4,device="cpu",init=grown)


def _held_prediction(lab,q):
    truth=query_targets(validate_labels(lab),q)
    p={k:v.copy() for k,v in truth.items() if k not in ("roles","known")}
    for k in ("level","edges"):
        p[k]=np.where(p[k],12.,-12.)
    p["moves"]=np.full_like(p["moves"],-12.)  # a silent move head, as trained up to v2
    return p


def test_held_path_recovers_movement_from_held_position_head():
    lab=labels();q=np.arange(0,34000,2000)
    p=_held_prediction(lab,q)
    moved=next(c for c in decode(p,q) if c["track"]==0)
    # Each change appears at the first 2 ms query holding it; 8061 and 9972 us
    # share the bin ending at 10000 us, so only the later position survives.
    assert np.array([s[1:] for s in moved["samples"]])==pytest.approx(np.array([[.25,.5],[.45,.57],[.27,.52]]))
    assert [s[0] for s in moved["samples"][1:]]==[10000,14000]
    assert all(c["samples"]==[[c["down_us"],*c["samples"][0][1:]]] for c in decode(p,q) if c["track"]!=0)
    assert len(next(c for c in decode(p,q,path="moves") if c["track"]==0)["samples"])==1


def test_held_path_ignores_changes_below_step():
    lab=labels();q=np.arange(0,34000,2000)
    lab["contacts"][1]["samples"]=lab["contacts"][1]["samples"][:1]
    lab["contacts"][1]["lift_xy"]=[.25,.5]
    p=_held_prediction(lab,q)
    p["xy"][:,0]+=np.linspace(0,.004,len(q))[:,None]  # sub-step drift only
    still=next(c for c in decode(p,q) if c["track"]==0)
    assert len(still["samples"])==1
    with pytest.raises(ValueError):
        decode(p,q,path="other")


def test_rotating_unique_queries_cover_native_union_without_crossing_compacted_gap():
    from trueskate_ai.idm.timed_dataset import TimedWindows, query_grid
    pts = np.arange(540, dtype=np.int64) * 16667
    pts[420:] += 900000
    row = dict(id="fixture", split="train", episodes=[[0, 300], [120, 300], [420, 120]],
               source_episodes=[[0, 300], [120, 300], [800, 120]],
               episode_selection=dict(profile="native-overlap-stride-v1", stride_frames=60))
    records = [(row, None, pts, None)]
    expected = np.concatenate([query_grid(pts[0], pts[419]), query_grid(pts[420], pts[-1])])
    def cuts(epoch):
        windows = TimedWindows(records, "train", unique_epoch=epoch, seed=5).windows
        seen = []
        for _, _, _, _, a, b, first, stop, last in windows:
            assert b <= 420 or a >= 420
            seen.extend(query_grid(first, min(last, stop+1998)))
        np.testing.assert_array_equal(seen, expected)
        return [(w[6],w[7]) for w in windows]
    assert cuts(7) == cuts(7)
    assert cuts(7) != cuts(8)


def test_unique_training_resume_reproduces_uninterrupted_weights(synthetic_recursive_bundle):
    from trueskate_ai.idm.timed_training import load_model, train
    manifest = synthetic_recursive_bundle
    full, partial = (manifest.parent/name for name in ("all-epochs", "resumed-epochs"))
    args = dict(width=4, device="cpu", unique_windows=True, fingers=finger_file(manifest))
    train(manifest, full, epochs=2, **args)
    train(manifest, partial, epochs=1, **args)
    train(manifest, partial, epochs=2, resume=True, **args)
    a, _ = load_model(full/"latest.pt", "cpu")
    b, _ = load_model(partial/"latest.pt", "cpu")
    for x, y in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_v4_modal_assembly_registers_before_launch(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    modal = pytest.importorskip("modal")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts/idm"))
    from v4_stage import assemble
    ledger = tmp_path / "reserved.json"

    def stop_before_launch(*args, **kwargs):
        assert ledger.is_file()
        raise RuntimeError("offline registration complete")

    monkeypatch.setattr(modal.App, "run", stop_before_launch)
    args = SimpleNamespace(ledger=ledger, hashes=["a"*64, "b"*64], max_seconds=120,
                           cap=25., volume="offline-registration")
    with pytest.raises(RuntimeError, match="offline registration complete"):
        assemble(args)


def test_v4_modal_assembly_leaves_out_excluded_recordings(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from trueskate_ai.idm import timed_dataset as td
    modal = pytest.importorskip("modal")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts/idm"))
    from v4_stage import assemble
    held, seen = [], {}
    monkeypatch.setattr(modal.App, "function", lambda self, **_: lambda fn: held.append(fn) or fn)

    def stop_before_launch(*args, **kwargs):
        raise RuntimeError("not launched")

    def record(sources, out, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("combined")

    monkeypatch.setattr(modal.App, "run", stop_before_launch)
    monkeypatch.setattr(td, "combine_bundles", record)
    with pytest.raises(RuntimeError, match="not launched"):
        assemble(SimpleNamespace(ledger=tmp_path/"reserved.json", hashes=["a"*64, "b"*64], max_seconds=120,
                                 cap=25., volume="offline-registration"))
    with pytest.raises(RuntimeError, match="combined"):
        held[0](["a"*64, "b"*64])
    assert seen["exclude"] == td.excluded_recordings() and seen["expected_digests"] == ["a"*64, "b"*64]


def test_v4_stage_and_resume_share_one_capped_ledger(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts/idm"))
    from train_trick_modal import reserve_cloud_cost, reserve_timed_budget
    ledger = tmp_path/"reserved.json"
    reserve_cloud_cost(ledger, "Drive-stage", 1800, .08, 25.)
    reserve_timed_budget(ledger, "v4", 43200, 25., v4=True)
    reserve_timed_budget(ledger, "v4", 20000, 25., v4=True)
    with pytest.raises(ValueError, match="budget exhausted"):
        reserve_timed_budget(ledger, "v4", 20000, 25., v4=True)
    assert len(json.loads(ledger.read_text())) == 3


def test_assembly_rejects_wrong_tranche_digest(synthetic_recursive_bundle):
    from trueskate_ai.idm.timed_dataset import combine_bundles
    out = synthetic_recursive_bundle.parent/"new-bundle"
    with pytest.raises(ValueError, match="requested digest"):
        combine_bundles([synthetic_recursive_bundle], out, expected_digests=["0"*64])
    assert not out.exists()


def test_baseline_bound_to_actual_growth_parent(synthetic_recursive_bundle):
    from trueskate_ai.idm.timed_training import train
    from trueskate_ai.idm.timed_growth import grow_checkpoint
    p=synthetic_recursive_bundle
    fingers=finger_file(p)
    train(p,p.parent/"parent",epochs=1,width=4,device="cpu")
    parent=p.parent/"parent/best.pt"
    grown=p.parent/"grown.pt"
    digest=hashlib.sha256(parent.read_bytes()).hexdigest()
    torch.save(grow_checkpoint(torch.load(parent,weights_only=False),noise=0.,source_sha256=digest),grown)
    metrics=train(p,p.parent/"grown-run",epochs=1,device="cpu",init=grown,unique_windows=True,fingers=fingers,baseline=parent)
    base=json.loads((p.parent/"grown-run/baseline-validation.json").read_text())
    assert base["checkpoint"]==digest
    assert base["validation"]==metrics[0]["validation"]
    with pytest.raises(ValueError,match="growth parent"):
        train(p,p.parent/"bad",epochs=1,device="cpu",init=grown,baseline=grown)


def test_excluded_recordings_stay_listed_but_never_train(synthetic_recursive_bundle, tmp_path, monkeypatch):
    from trueskate_ai.idm import timed_dataset as td
    from trueskate_ai.idm.timed_training import train
    ledger = td.excluded_recordings()
    assert len(ledger) == 18 and set(ledger.values()) == {"three-buffer display state"}
    root = synthetic_recursive_bundle.parent
    data = json.loads(synthetic_recursive_bundle.read_text())
    singles = []
    for row in data["recordings"]:
        single = root/f"single-{row['id']}"
        (single/row["id"]).mkdir(parents=True)
        for key in ("frames", "pts", "labels"):
            (single/row[key]).write_bytes((root/row[key]).read_bytes())
        (single/"skateboards.json").write_bytes((root/"skateboards.json").read_bytes())
        (single/"bundle.json").write_text(json.dumps(dict(schema=BUNDLE_SCHEMA, recordings=[row])))
        singles.append(single/"bundle.json")
    fake = tmp_path/"excluded.json"
    fake.write_text(json.dumps(dict(schema="excluded-recordings-v1", recordings=[
        dict(id="fixture-test", reason="three-buffer display state")])))
    monkeypatch.setattr(td, "EXCLUDED_PATH", fake)
    with pytest.raises(ValueError, match="1 excluded"):
        train(synthetic_recursive_bundle, root/"refused", epochs=1, width=4, device="cpu")
    assert not (root/"refused").exists()
    result = td.combine_bundles(singles, root/"kept", exclude=td.excluded_recordings())
    assert result["recordings"] == 2 and result["excluded"] == 1
    made = json.loads((root/"kept/bundle.json").read_text())
    source, _ = load_bundle(singles[2])
    assert made["excluded"] == [dict(id="fixture-test", reason="three-buffer display state",
                                     split="test", source_bundle=source)]
    assert not (root/"kept/fixture-test").exists()
    td.refuse_excluded(root/"kept/bundle.json")
    with pytest.raises(ValueError, match="every recording"):
        td.combine_bundles(singles[2:], root/"none", exclude=td.excluded_recordings())
    fake.write_text(json.dumps(dict(schema="excluded-recordings-v1", recordings=[
        dict(id="a", reason="x"), dict(id="a", reason="y")])))
    with pytest.raises(ValueError, match="duplicate"):
        td.excluded_recordings()
