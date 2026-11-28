import json
import hashlib

import numpy as np
import pytest
import torch

from trueskate_ai.model1.timed_contacts import SCHEMA,SPIN_XY,validate_labels,query_targets
from trueskate_ai.model1.timed_dataset import BUNDLE_SCHEMA,TimedWindows,load_bundle,pack,query_grid,select_episodes
from trueskate_ai.model1.timed_teacher import TimedTeacher,decode,loss_function
from trueskate_ai.model1.timed_training import score_episode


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
    events=decode(p,q)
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
    monkeypatch.setattr("trueskate_ai.model1.timed_dataset._verify_capture",verified.append)
    assert pack(sm,dest)==load_bundle(dest/"bundle.json")[0]
    assert verified==[tmp_path]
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
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"/"model1"))
    try:
        from train_trick_modal import reserve_timed_budget
        ledger=tmp_path/"reservations.json"
        reserve_timed_budget(ledger,"candidate1",11*3600,19.99)
        with pytest.raises(ValueError,match="cumulative"):
            reserve_timed_budget(ledger,"candidate2",11*3600,19.99)
        assert len(json.loads(ledger.read_text()))==1
    finally:
        sys.path.pop(0)
