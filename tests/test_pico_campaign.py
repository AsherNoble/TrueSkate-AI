import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ops"))
sys.path.insert(0, str(ROOT / "scripts/model1"))
import collect_pico_gestures as collector
import pico_campaign_training as cloud
import run_pico_episode_campaign as campaign
from trueskate_ai.collection import pico_gestures as pg
from trueskate_ai.data.control_hitboxes import segment_is_safe
from trueskate_ai.model1 import pico_clips as pc
from trueskate_ai.model1.trick import training


@pytest.mark.parametrize("seed", range(440) if os.environ.get("PICO_ALL_SEEDS") == "1" else [3, 13, 14])
@pytest.mark.parametrize("dense", [True, False])
def test_executed_paths(seed, dense):
    gestures = pg.schedule(random.Random(seed), 50, dense=dense, single_finger=True)
    knots, lead = pg.knots(gestures, 50)
    prev = None
    for knot in knots[lead:]:
        xy = tuple(v / 10000 for v in knot.coords[:2]) if knot.mask else None
        if xy:
            assert segment_is_safe(prev or xy, xy)
        prev = xy


def test_lost_start(monkeypatch):
    uid = "22222222-1111-4444-8888-000000000001"
    calls, events = [], []
    def request(url, payload=None):
        calls.append(url)
        if payload:
            raise TimeoutError()
        return {"value": None if len(calls) == 1 else {"uuid": uid}}
    monkeypatch.setattr(collector, "http", request)
    assert collector.start_recording("", 60, lambda kind, **kw: events.append(kind), "segment") == {"uuid": uid, "recovered_start": True}
    assert calls == ["/wda/video", "/wda/video/start", "/wda/video"]
    assert events == ["start-intent", "start-failure", "start-confirmed"]


def test_park_guard(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(7)
    def frame():
        shot = np.full((896, 414, 3), 100, np.uint8)
        shot[150:490, 70:380] = rng.integers(0, 155, (340, 310, 3), dtype=np.uint8)
        return shot
    image, ref = tmp_path/"shot.png", tmp_path/"ref.png"
    valid = frame()
    Image.fromarray(valid).save(ref)
    Image.fromarray(valid).save(image)
    assert collector.verify_workshop(image, ref)["park"] == "Workshop"
    Image.fromarray(frame()).save(image)
    with pytest.raises(ValueError, match="Workshop"):
        collector.verify_workshop(image, ref)
    valid[290:615, 15:400] = 255
    Image.fromarray(valid).save(image)
    with pytest.raises(ValueError):
        collector.verify_workshop(image, ref)


def test_workshop_closed_door_matches_across_grips_and_rejects_each_wrong_landmark(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(18)
    known = np.full((896, 414, 3), 110, np.uint8)
    known[90:380] = rng.integers(10, 215, (290, 414, 3), dtype=np.uint8)
    reference, image = tmp_path/'known.png', tmp_path/'current.png'
    Image.fromarray(known).save(reference)
    current = known.copy()
    current[392:630, 157:258] = 36
    Image.fromarray(current).save(image)
    assert collector.verify_workshop(image, reference, closed_door=True)['park'] == 'Workshop'
    for x0,y0,x1,y1 in ((58,113,144,257),(270,113,380,257),(144,189,207,355),(207,189,270,355)):
        changed = current.copy()
        changed[y0:y1, x0:x1] = 240 - changed[y0:y1, x0:x1]
        Image.fromarray(changed).save(image)
        with pytest.raises(ValueError, match='Workshop scenery unverified'):
            collector.verify_workshop(image, reference, closed_door=True)


def test_compact_diy_toolbar_on_playable_background_is_still_an_editor():
    from trueskate_ai.collection.gameplay_filter import is_editor_frame
    from PIL import Image
    image = np.full((896, 414, 3), 110, np.uint8)
    image[759:787, 12:402] = 22
    image[759:787, 60:99] = (190, 10, 30)
    image[792:865, 18:396] = 40
    assert not is_editor_frame(Image.fromarray(image))
    image[800:818, 22:380] = 242
    assert is_editor_frame(Image.fromarray(image))


class FakeModal:
    def __init__(self):
        self.launched = {}
        self.outcome = "PENDING"
        self.complete = False

    def launch(self, token, seconds, resume):
        self.launched[token] = (seconds, resume)
        if len(self.launched) == 1:
            raise TimeoutError("lost launch response")
        return token

    def lookup(self, token):
        return token if token in self.launched else None

    def status(self, job):
        return self.outcome

    def checkpoint(self):
        return {"epoch": 1, "complete": self.complete}


def test_modal_reconciliation_and_budget(tmp_path):
    client = FakeModal()
    def step():
        return cloud.handoff(tmp_path, client, "run", "bundle")
    with pytest.raises(TimeoutError):
        step()
    assert not step() and len(client.launched) == 1
    client.outcome = "TERMINATED"
    assert not step() and list(client.launched.values())[-1][1]
    with pytest.raises(RuntimeError, match="budget"):
        while not step():
            pass
    client.outcome, client.complete = "SUCCESS", True
    assert step() and step()
    attempts = json.loads((tmp_path/"training-ledger.json").read_text())["attempts"]
    assert sum(a["reserved_usd"] for a in attempts) <= 20


def test_repair_and_replay(tmp_path):
    batch = tmp_path/"batch-0000"
    batch.mkdir()
    movie = batch/"segment-0001.mp4"
    movie.write_bytes(b"saved")
    name, uid = movie.stem, "22222222-1111-4444-8888-000000000001"
    rows = [dict(event="segment", ok=True, name=name, recording={"uuid": uid}, pull={"bytes": 5}),
            dict(event="delete-failed", name=name), dict(event="finished", segments=1, start_failures=0, failed_sessions=0)]
    (batch/"events.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (batch/(name+".json")).write_text("{}")
    state = dict(batches=[batch.name], recordings=[], processed={})
    args = SimpleNamespace(out=tmp_path, repair=None, replay_only=True, failed_sessions=3)
    with pytest.raises(ValueError, match="incomplete"):
        campaign.record_repair(tmp_path, state, batch.name, name, uid, {"after": 0})
    proof = dict(after=0, remaining_uuids=[], locations=["Attachments", "tmp/Attachments"])
    campaign.record_repair(tmp_path, state, batch.name, name, uid, proof)
    # Crash after committing recovery but before the processing decision.
    campaign.run(args)
    ledger = (tmp_path/"ledger.json").read_bytes()
    campaign.run(args)
    assert ledger == (tmp_path/"ledger.json").read_bytes()
    assert json.loads(ledger)["processed"] == {"batch-0000/segment-0001": 0}
    assert rows == campaign.events(batch/"events.jsonl")


class CpuEpisodes:
    target_version = "complete-source-v1"
    variable = True

    def __init__(self):
        self.meta, self.rows, self.items = [], [], []
        for n in (120, 300, 600):
            t = np.arange(n)/60
            s = np.zeros((n, 2, 3))
            onset = 30 if n == 120 else 110
            s[onset:onset+24, 0] = (1., .4, .6)
            contacts = np.array([[0, t[onset], t[onset+24]]])
            meta = pc.clip_meta(s, t, 0, recording=str(n), source=(t, s, contacts), frame_count=n)
            assert pc.admitted_starts(s, t, contacts, (t,s,contacts), 0, frame_count=n)[0] == [0]
            self.meta.append(meta)
            self.rows.append(dict(id=str(n), recording=str(n), run=0, device="synthetic"))
            self.items.append(dict(video=torch.zeros(n, 3, 16, 8, dtype=torch.uint8),
                                   **{k: torch.as_tensor(v) for k,v in pc.targets(meta, s).items()}))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def test_cpu_resume_all_lengths(tmp_path):
    torch.set_num_threads(1)
    episodes = CpuEpisodes()
    windows = training.PicoTrainingWindows(episodes)
    assert len(windows) == 9 and any(not w["mask"].any() for w in windows)
    options = dict(recipe=training.Recipe(epochs=2, batch_size=1, base_channels=4), identity=dict(bundle="fixture"))
    assert not training.fit(windows, episodes, tmp_path, stop_after_epochs=1, **options)["complete"]
    assert training.fit(windows, episodes, tmp_path, resume=True, **options)["complete"]
    samples = json.loads((tmp_path/"validation-002.json").read_text())["samples"]
    assert [row["recording"] for row in samples] == ["120", "300", "600"]


def test_native_packed_bundle_all_lengths(tmp_path):
    import subprocess
    from build_pico_bundle import episode_entry, EPISODE_QUOTA
    from test_pico_corrected_pipeline import write_bundle, production_meta
    from trueskate_ai.collection import pico_timing
    from trueskate_ai.collection.pico_trajectory import reconstruct

    root = write_bundle(tmp_path/"store")
    fixture = root/"labels/r.npz"
    with np.load(fixture) as data:
        payload = {k: data[k] for k in data.files}
    movie = tmp_path/"segment.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=32x64:r=60",
                    "-frames:v", "1080", "-c:v", "libx264", "-threads", "1", str(movie)], check=True)
    labels = tmp_path/"segment.labels.npz"
    t = np.arange(1080)/60
    gestures = [dict(finger=0, family="hold", onset_ms=frame*1000/60, times_ms=[0., 400.],
                     xs=[.4,.4], ys=[.6,.6]) for frame in (30, 645, 960)]
    kt, ks, contacts, _ = reconstruct(production_meta(gestures, seconds=18))
    mapping = json.loads(str(payload["alignment_json"]))
    mapping["regions"][0].update(board_end_s=kt[-1], video_end_s=kt[-1])
    spatial = json.loads(str(payload["spatial_evidence_json"]))
    spatial["source_video_identity"] = pc.file_hash(movie)
    payload.update(pico_timing.mapped_payload(kt,ks,contacts,t,mapping,spatial_evidence=spatial),
                   source_video_identity=spatial["source_video_identity"])
    np.savez_compressed(labels, **payload)
    entry = episode_entry(labels, root, dict.fromkeys(EPISODE_QUOTA, 1))
    assert sorted(n for _,n in entry["episodes"]) == [120,300,600]
    with np.load(root/entry["frames"]) as compressed:
        assert compressed["frames"].shape == (1020,288,128,3)
    manifest = dict(kind=pc.KIND, version=pc.VERSION, image_width=128, image_height=288, stride=1,
                    recordings=[entry], remaining={n:v-1 for n,v in EPISODE_QUOTA.items()})
    (root/"bundle.json").write_text(json.dumps(manifest))
    expanded = pc.expand(root, tmp_path/"expanded")
    dataset = pc.PicoClipDataset(expanded, entry["split"])
    assert [len(item["video"]) for item in dataset] == [n for _,n in entry["episodes"]]
    assert all(len(m["strokes"]) for m in dataset.meta)


def test_crash_during_uuid_reconciliation(tmp_path, monkeypatch):
    import contextlib
    import record_pico_kickflips as phone_api
    batch = tmp_path/"batch-0000"
    batch.mkdir()
    uid = "22222222-1111-4444-8888-000000000001"
    rows = [dict(event="start-intent", name="segment-0001")]
    state, calls = {}, []
    phone = {"active": {"uuid": uid}}
    @contextlib.contextmanager
    def session(*args):
        yield {"address":"local", "rsd_port":1}, "phone", "base"
    def request(url, payload=None):
        calls.append(url)
        if url.endswith("/stop"):
            phone["active"] = None
            raise TimeoutError("lost stop reply")
        return {"value": phone["active"]}
    monkeypatch.setattr(phone_api, "phone_session", session)
    monkeypatch.setattr(phone_api, "http", request)
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda *a, **kw: b'{"remaining_uuids":[]}')
    args = SimpleNamespace(tunnel_python="python", phone_ip=None)
    with pytest.raises(TimeoutError):
        campaign.reconcile_interrupted(tmp_path, batch.name, rows, args, state)
    recovered_state = json.loads((tmp_path/"ledger.json").read_text())
    final = campaign.reconcile_interrupted(tmp_path, batch.name, rows, args, recovered_state)
    assert final == dict(segments=1, start_failures=1, failed_sessions=0)
    assert recovered_state["interrupted"][batch.name]["uuid"] == uid
    assert calls.count("phone/wda/video/stop") == 1 and not any(url.endswith("/start") for url in calls)


@pytest.mark.parametrize('returned',[1,0,None])
def test_opt_in_hevc_request_keeps_exact_owned_uuid_even_on_mismatch(monkeypatch,returned):
    uid='22222222-1111-4444-8888-000000000001';calls=[];events=[]
    def request(url,payload=None):
        calls.append((url,payload))
        if payload is None:return {'value':None}
        return {'value':{'uuid':uid,'codec':returned,'fps':60}}
    monkeypatch.setattr(collector,'http',request)
    result=collector.start_recording('',60,lambda kind,**kw:events.append(kind),'segment',native_codec='hevc')
    assert calls==[('/wda/video',None),('/wda/video/start',{'fps':60,'codec':1})]
    assert result['uuid']==uid and result['requested_native_codec']=='hevc'
    assert bool(result.get('native_codec_mismatch')) is (returned!=1)
    assert events==['start-intent','start-confirmed']
