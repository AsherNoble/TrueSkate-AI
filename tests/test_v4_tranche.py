from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"/"ops"))
import build_v4_tranche as b
from v4_replay_sources import prepare


def test_allocate_counts_real_admissions_and_reserved_rows(tmp_path,monkeypatch):
    monkeypatch.setattr(b,"verify_plan",lambda p:None)
    folder=tmp_path
    index={"bulk": {"train":[],"validation":[],"test":[]}}
    for n in range(8):
        rid=f"r{n}"
        plan=dict(sequences=[dict(origin="procedural")],seed=n,split="train")
        path=folder/(rid+".json")
        path.write_text(json.dumps(plan))
        index["bulk"]["train"].append(dict(id=rid,seed=n,split="train",plan=path.name,
                                           sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    ix=folder/"index.json"
    ix.write_text(json.dumps(index))
    park=b.PARKS[0]
    history=dict(manifest_sha256="a",reserved_ids=["r0","unused"],admitted=[
        dict(recipe="v2",clips=b.TARGET-9,park=park,skateboard=0,split="train")])
    manifest,files=b.allocation([history],{"random":ix},{park:dict(park_reference="r",display_cadence_qualification="d")},
                                {},1500,folder)
    assert sum(x["clips"] for x in manifest["quotas"])==9
    assert len(files)==3 and "r0" not in files
    assert all(r["skateboard"]!=0 for r in manifest["recordings"])
    with pytest.raises(ValueError,match="duplicate"):
        b.allocation([history,history],{}, {park:{}}, {},1500,folder)


def test_recipe_identity_and_source_exclusion():
    assert b.recipe_of({"sequences":[{"origin":"procedural"},{"origin":"human-derived"}]}, {})=="legacy-mixed"
    seq=dict(origin="human-derived",teacher={"checkpoint":"sha"},label_origin="model1-prediction")
    assert b.recipe_of({"sequences":[seq]}, {"sha":"v3"})=="v3"
    with pytest.raises(ValueError,match="unknown"):
        b.recipe_of({"sequences":[seq]}, {})
    rows=[dict(id=i,video_sha256=i,seed_family=i,split="train") for i in ("a","b")]
    prev=dict(prior_families=[],prior_videos=[],admitted_plan_seeds=[],recordings=rows)
    plan=dict(split="train",seed=12,sequences=[dict(rows[0],origin="human-derived")])
    raw=dict(gesture_files={"a":"a.json","b":"b.json"},checkpoint="sha")
    ready=dict(recordings=2,checkpoint="sha",training_bundle="v3")
    new,sub=prepare(prev,[plan],raw,ready)
    assert new["recordings"]==rows[1:] and new["prior_bundle"]=="v3"
    assert list(sub["gesture_files"])==["b"]


def test_first_take_leaves_enough_for_storage_before_reclamation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import v4_capture_space as disk
    from v4_runtime import Blocked, Rig, STORAGE_RESERVE

    ledger = tmp_path / "campaign.json"
    ledger.write_text(json.dumps(dict(recordings={}, pending_exports=[])))
    before = ledger.read_bytes()
    usage = SimpleNamespace(free=63 * disk.GIB - 1)
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda _: usage)
    assert disk.batch_room(tmp_path) == 0
    assert ledger.read_bytes() == before
    usage.free += 1
    assert disk.batch_room(tmp_path) == 1
    usage.free -= disk.TAKE + disk.SCRATCH
    rig = Rig(tmp_path)
    assert rig.free(STORAGE_RESERVE) == 58 * disk.GIB
    usage.free -= 1
    with pytest.raises(Blocked, match="scratch"):
        rig.free(STORAGE_RESERVE)


@pytest.mark.parametrize("extra,room", [(-1,0), (0,1), (3*1024**3-1,1), (3*1024**3,2), (20*1024**3,2)])
def test_space_keeps_storage_scratch_pending_and_new_takes(tmp_path, monkeypatch, extra, room):
    from types import SimpleNamespace
    import v4_capture_space as disk
    # No trustworthy PTS or frame count exists for the pending export.
    ledger = dict(recordings={"held":"withheld", "open":"pending"}, pending_exports=[{"id":"open"}])
    (tmp_path / "campaign.json").write_text(json.dumps(ledger))
    free = (50+8+2+3+3) * 1024**3 + extra
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda *_: SimpleNamespace(free=free))
    assert disk.batch_room(tmp_path) == room


def test_admitted_space_uses_real_recut_and_rechecks_changed_bytes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import v4_capture_space as disk
    from trueskate_ai.idm.timed_contacts import SCHEMA
    from trueskate_ai.idm.timed_dataset import OVERLAP_PROFILE, select_overlapping_episodes
    from trueskate_ai.idm.timed_recut import recut_episodes

    name = "three-minutes"
    folder = tmp_path/name
    (folder/"admitted-bundle").mkdir(parents=True)
    (tmp_path/"campaign.json").write_text(json.dumps(dict(recordings={name:"admitted"})))
    t = np.arange(3000)/60
    lab = dict(schema=SCHEMA, timebase="native-video-us",
               source=dict(kind="pico-usb-completion", admission="passed", video_sha256="1"*64,
                           receipts_sha256="2"*64, clock_evidence_sha256="3"*64),
               tracks_known=[True]*3, roles_known=[True]*2, valid_intervals_us=[[0,50_000_000]],
               contacts=[dict(track=0, down_us=a, up_us=a+85_000, samples=[[a,.3,.4]], lift_xy=[.3,.4])
                         for a in range(1_000_000,49_000_000,1_500_000)])
    data = json.dumps(lab).encode()
    profile = dict(profile=OVERLAP_PROFILE,stride_frames=60)
    old = select_overlapping_episodes(t,lab,profile,20)
    recut, _, _ = recut_episodes(t,lab,old,profile)
    unique = {i for a,n in recut for i in range(a,a+n)}
    assert 0 < len(unique) < sum(n for _,n in recut) and len(unique) < len(t)
    row = dict(id=name, episodes=old, episode_selection=profile)
    (folder/"native_pts.json").write_text(json.dumps(t.tolist()))
    (folder/"labels.json").write_bytes(data)
    (folder/"admission.json").write_text(json.dumps(dict(row,status="admitted",labels_sha256=hashlib.sha256(data).hexdigest())))
    (folder/"admitted-bundle"/"bundle.json").write_text(json.dumps(dict(recordings=[row])))
    expected = len(unique)*(128*288*3+8) + len(data) + 16*1024**2
    assert disk.reservation(tmp_path) == expected
    usage = SimpleNamespace(free=63 * disk.GIB + expected - 1)
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda _: usage)
    assert disk.batch_room(tmp_path) == 0
    usage.free += 1
    assert disk.batch_room(tmp_path) == 1
    (folder/"labels.json").write_bytes(data+b" ")
    with pytest.raises(ValueError,match="disagrees with admission"):
        disk.reservation(tmp_path)


def test_close_refuses_unsettled_exports_before_pack(tmp_path,monkeypatch):
    import fcntl
    import close_v4_tranche as close
    lease=tmp_path/"lease"
    lease.write_text("owner")
    monkeypatch.setattr(close,"LEASE",lease)
    capture=tmp_path/"captures"
    capture.mkdir()
    (capture/"PAUSE").touch()
    manifest=tmp_path/"manifest.json"
    manifest.write_text("{}")
    (capture/"campaign.json").write_text(json.dumps(dict(manifest_sha256=b.file_hash(manifest),
                                                          pending_exports=[dict(id="still-live")])))
    monkeypatch.setattr(close,"restore_verified",lambda *_: {"restored":True})
    with pytest.raises(ValueError,match="unsettled"):
        close.close(manifest,capture,tmp_path/"out",{},None,None,"owner")
    for name in ("campaign.lock", "offline-label-worker.lock"):
        with (capture/name).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(BlockingIOError):
                close.close(manifest,capture,tmp_path/"out",{},None,None,"owner")
    assert not (tmp_path/"out").exists()


def test_v4_park_profile_requires_full_ten_park_case_matrix(monkeypatch):
    import os
    import subprocess
    wt=Path(__file__).resolve().parents[1]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(wt/"src",wt/"scripts/ops"))))
    code="""from fixed_scene_selector import PARKS, required_cases, read_profile
from pathlib import Path
import sys
assert len(PARKS) == int(sys.argv[1])
assert set(read_profile(Path(sys.argv[2]))['parks']) == set(PARKS)
assert sum(1 for k,a,b,i in required_cases() if k=='park' and i==0) == len(PARKS)**2"""
    for count,profile in [(5,"xr2_fixed_selector.json"),(10,"xr2_fixed_selector_round4.json")]:
        if count==10: env["TRUESKATE_PARK_PROFILE"]="round4"
        else: env.pop("TRUESKATE_PARK_PROFILE",None)
        subprocess.run([sys.executable,"-c",code,str(count),str(wt/"config"/profile)],env=env,check=True)


def test_v4_fixed_park_routes_avoid_the_floating_restore_control():
    config = Path(__file__).resolve().parents[1] / "config"
    profile = json.loads((config / "xr2_fixed_selector_round4.json").read_text())
    original = json.loads((config / "xr2_fixed_selector.json").read_text())
    for key in ("skateboards", "board_open", "board_home", "board_close"):
        assert profile[key] == original[key]
    assert profile["park_open"] == [["tap", 124, 849]]
    assert profile["park_home"] == []  # Each category remembers its own scroll position.
    tabs = {52: {"SLS 2025 Paris", "Skateboard GB 2024"},
            155: {"Skatepark: Inbound", "Skatepark: Double Infinity"},
            258: {"SLS 2016 Super Crown", "SLS 2016 Newark", "SLS 2015: New Jersey",
                  "SLS 2015: LosAngeles", "SLS 2013: Super Crown"},
            361: {"The Berrics"}}
    assert set(profile["parks"]) == set.union(*tabs.values())
    for park, route in profile["parks"].items():
        tab, *scrolls = route["moves"]
        assert tab == ["tap", tab[1], 154] and park in tabs[tab[1]]
        assert all(a[0] == "drag" and a[1] == a[3] == 205 for a in scrolls)
        if tab[1] == 155:
            # Bound the tap to the intersection with and without the key strip.
            upper, lower = ((379, 388) if park == "Skatepark: Double Infinity" else (552, 561))
            assert upper < route["select"][1] < lower
            # The two new entries near the top must not affect these two positions.
            assert scrolls == [["drag", 205, 750, 205, 210, .45]] * 4 + [["drag", 205, 270, 205, 700, .9]]
        else:
            count = 4 if tab[1] == 258 else 3
            assert scrolls[:count] == [["drag", 205, 220, 205, 760, .35]] * count
            assert all(a[2] > a[4] for a in scrolls[count:])
        x, y = route["select"]
        # Observed Restore Purchases at y=735 with progress visible.
        assert 350 <= x <= 360 and 290 <= y <= 640


def test_first_mixed_tranche_spreads_over_all_qualified_parks(tmp_path,monkeypatch):
    monkeypatch.setattr(b,"verify_plan",lambda p:None)
    entries=[]
    for seed in range(42):
        rid=f"r{seed}"
        plan=dict(sequences=[dict(origin="procedural")],seed=seed,split="train")
        path=tmp_path/(rid+".json")
        path.write_text(json.dumps(plan))
        entries.append(dict(id=rid,seed=seed,plan=path.name,sha256=b.file_hash(path)))
    ix=tmp_path/"index.json"
    ix.write_text(json.dumps({"bulk":{"train":entries}}))
    parks={p:dict(park_reference="ref",display_cadence_qualification="cadence") for p in b.PARKS}
    prior=dict(manifest_sha256="a",reserved_ids=["prior"],admitted=[
        dict(recipe="v2",clips=146,park=b.PARKS[0],skateboard=0,split="train")])
    manifest,_=b.allocation([prior],{"random":ix},parks,{},1500,tmp_path)
    counted=Counter({b.PARKS[0]:146})
    for row in manifest["quotas"]:
        counted[row["park"]]+=row["clips"]
    assert set(r["park"] for r in manifest["recordings"])==set(parks)
    assert max(counted.values())-min(counted.values())<=146
    assert sum(r["clips"]==146 for r in manifest["quotas"]) == 10
    assert all(r["retain_recut_frames"] for r in manifest["recordings"])


def _mix_fixture(tmp_path, monkeypatch, *, amount=21):
    teachers = {"teacher2":"v2","teacher3":"v3"}
    pools = {}
    for recipe in b.RECIPES:
        entries = []
        for i in range(amount):
            rid = recipe+"-"+str(i)
            plan = dict(seed=recipe+str(i), split="train", sequences=[dict(origin="procedural")])
            if recipe != "random":
                plan["sequences"] = [dict(origin="human-derived", label_origin="model1-prediction",
                                          teacher={"checkpoint":"teacher"+recipe[-1]})]
            path = tmp_path/(rid+".json")
            path.write_text(json.dumps(plan))
            entries.append(dict(id=rid,seed=plan["seed"],plan=path.name,sha256=b.file_hash(path)))
        index = tmp_path/(recipe+"-index.json")
        index.write_text(json.dumps({"bulk":{"train":entries,"validation":[],"test":[]}}))
        pools[recipe] = index
    parks = {p:dict(park_reference="fixture",display_cadence_qualification="fixture") for p in b.PARKS}
    history = dict(manifest_sha256="prior",reserved_ids=["prior-unused"],admitted=[
        dict(recipe=r,clips=n,park=b.PARKS[0],skateboard=0,split="train")
        for r,n in zip(b.RECIPES,(958,771,903))])
    calls = []
    monkeypatch.setattr(b, "verify_plan", lambda p:calls.append(p["seed"]))
    def run(limit=438, **options):
        return b.allocation([history],pools,parks,teachers,limit,tmp_path,**options)
    return run,pools,history,calls


def test_mix_only_changes_the_last_necessary_deficit_choice(tmp_path, monkeypatch):
    run,_,_,calls = _mix_fixture(tmp_path,monkeypatch)
    plain, first = run()
    assert Counter(k.split("-")[0] for k in first) == {"v2":6,"v3":3}
    assert len(plain["quotas"]) == 3
    calls.clear()
    fixed, second = run(ensure_mix=True)
    assert fixed["quotas"] == plain["quotas"] and list(first)[:6] == list(second)[:6]
    assert Counter(k.split("-")[0] for k in second) == {"v2":3,"v3":3,"random":3}
    assert len(set(calls)) == len(second) == 9 and "prior-unused" not in second
    assert all(r["retain_recut_frames"] for r in fixed["recordings"])


@pytest.mark.parametrize("limit", [1,73,145,146,147,292,439,584,730,876,1460,1500])
def test_mix_preserves_existing_sufficient_cases(tmp_path,monkeypatch,limit):
    run,_,_,_ = _mix_fixture(tmp_path,monkeypatch)
    assert run(limit) == run(limit,ensure_mix=True)


def test_mix_retains_a_complete_three_block_order(tmp_path,monkeypatch):
    run,_,history,_ = _mix_fixture(tmp_path,monkeypatch)
    history["admitted"][0]["clips"]=812
    assert run() == run(ensure_mix=True)
    with pytest.raises(ValueError,match="explicit"):
        run(ensure_mix=1)


def test_mix_refuses_when_missing_recipe_is_exhausted(tmp_path,monkeypatch):
    run,pools,_,_ = _mix_fixture(tmp_path,monkeypatch)
    del pools["random"]
    with pytest.raises(ValueError,match="required recipe"):
        run(ensure_mix=True)


def test_mix_rejects_impossible_quota_even_after_reservations(tmp_path,monkeypatch):
    run,_,history,_ = _mix_fixture(tmp_path,monkeypatch,amount=3)
    history["reserved_ids"] = ["v2-0","v2-1"] + [
        recipe+"-"+str(i) for recipe in ("random","v3") for i in range(3)]
    plain, artifacts = run(146)
    assert len(artifacts)==1 and plain["quotas"][0]["clips"]==146
    with pytest.raises(ValueError,match="73 clips"):
        run(146,ensure_mix=True)
    _, available = run(73,ensure_mix=True)
    assert set(available)=={"v2-2"}


def test_mix_verifies_the_newly_needed_input(tmp_path,monkeypatch):
    run,_,_,calls = _mix_fixture(tmp_path,monkeypatch)
    changed = tmp_path/"random-0.json"
    changed.write_text(changed.read_text()+"\n")
    with pytest.raises(ValueError,match="provenance"):
        run(ensure_mix=True)
    assert len(calls)==6


def test_mix_checks_distinct_quota_cells(tmp_path,monkeypatch):
    monkeypatch.setattr(b,"SLOTS",(0,))
    monkeypatch.setattr(b,"PARKS",b.PARKS[:2])
    run,pools,history,_ = _mix_fixture(tmp_path,monkeypatch)
    history["admitted"] = []
    del pools["random"]
    plain,_ = run()
    assert len(plain["quotas"])==2
    assert run() == run(ensure_mix=True)


def test_mix_counts_all_rows_in_the_same_merged_quota(tmp_path,monkeypatch):
    monkeypatch.setattr(b,"SLOTS",(0,))
    monkeypatch.setattr(b,"PARKS",b.PARKS[:1])
    run,pools,history,_ = _mix_fixture(tmp_path,monkeypatch,amount=4)
    history["admitted"] = []
    del pools["v2"],pools["v3"]
    original = run(292)
    manifest, artifacts = original
    assert len(manifest["quotas"])==1 and manifest["quotas"][0]["clips"]==292
    assert len(artifacts)==4
    assert run(292,ensure_mix=True)==original


@pytest.mark.parametrize("limit", [293,364,365])
def test_recipe_stock_can_only_cover_the_tail(tmp_path, monkeypatch, limit):
    run, _, history, seen = _mix_fixture(tmp_path, monkeypatch, amount=3)
    history["reserved_ids"] = ["v2-0","v2-1"]
    old, files = run(limit)
    assert list(files)[0] == "v2-2"
    seen.clear()
    new, selected = run(limit, ensure_mix=True)
    assert new["quotas"] == old["quotas"]
    assert list(selected) == ["v3-0","v3-1","v3-2","random-0","random-1","random-2","v2-2"]
    assert len(set(seen)) == len(selected)
    assert not set(selected) & set(history["reserved_ids"])


def test_recipe_stock_cannot_use_one_row_for_74(tmp_path, monkeypatch):
    run, _, history, seen = _mix_fixture(tmp_path, monkeypatch, amount=3)
    history["reserved_ids"] = ["v2-0","v2-1"]
    with pytest.raises(ValueError,match="73 clips"):
        run(366, ensure_mix=True)
    assert not seen


def test_recipe_stock_rejects_changed_tail_at_source(tmp_path, monkeypatch):
    run, _, history, seen = _mix_fixture(tmp_path, monkeypatch, amount=3)
    history["reserved_ids"] = ["v2-0","v2-1"]
    file = tmp_path/"v2-2.json"
    file.write_text(file.read_text()+" ")
    with pytest.raises(ValueError,match="provenance"):
        run(365, ensure_mix=True)
    assert len(seen) == 6


def test_recipe_stock_preserves_feasible_lower_priority_split(tmp_path, monkeypatch):
    run, pools, history, seen = _mix_fixture(tmp_path, monkeypatch, amount=3)
    history["reserved_ids"] = ["v2-0","v2-1"]
    idx = json.loads(pools["v2"].read_text())
    last = idx["bulk"]["train"].pop()
    file = tmp_path/last["plan"]
    plan = json.loads(file.read_text())
    plan["split"] = "validation"
    file.write_text(json.dumps(plan))
    last["sha256"] = b.file_hash(file)
    idx["bulk"]["validation"] = [last]
    pools["v2"].write_text(json.dumps(idx))
    _, selected = run(365, ensure_mix=True)
    assert json.loads(selected["v2-2"].read_text())["split"] == "validation"
    assert len(seen) == 7


def test_recipe_stock_before_three_quota_threshold(tmp_path, monkeypatch):
    run, _, history, _ = _mix_fixture(tmp_path, monkeypatch, amount=3)
    history["reserved_ids"] = ["v2-0","v2-1"]
    assert len(run(146)[1]) == 1
    assert list(run(146, ensure_mix=True)[1]) == ["v3-0","v3-1","v3-2"]


@pytest.mark.parametrize("length,ok", [(.001, False), (.1, True)])
def test_allocation_refuses_replays_that_barely_move(tmp_path, monkeypatch, length, ok):
    monkeypatch.setattr(b, "verify_plan", lambda p: None)
    rows = []
    for n in range(3):
        plan = dict(seed=n, split="train",
                    sequences=[dict(sequence_id="s", origin="human-derived", label_origin="model1-prediction",
                                    teacher=dict(checkpoint="sha"))],
                    gestures=[dict(sequence_id="s", finger=1, xs=[.5, .5+length], ys=[.5, .5])]*10)
        path = tmp_path/f"r{n}.json"
        path.write_text(json.dumps(plan))
        rows.append(dict(id=f"r{n}", seed=n, split="train", plan=path.name,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    index = tmp_path/"index.json"
    index.write_text(json.dumps(dict(bulk=dict(train=rows, validation=[], test=[]))))
    def allocate():
        return b.allocation([], {"v3": index}, {b.PARKS[0]: dict(park_reference="r", display_cadence_qualification="d")},
                            {"sha": "v3"}, 73, tmp_path)
    if ok:
        assert len(allocate()[1]) == 3
    else:
        with pytest.raises(ValueError, match="v3 pool is not fit to collect: only 0 of 30"):
            allocate()
