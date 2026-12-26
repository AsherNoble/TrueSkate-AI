"""The timed reviewer shows held inputs and original game pixels at the same instant."""
import json
from pathlib import Path
import socket
import threading

import numpy as np
import pytest

from test_finger_review_playback import eventually, isolated_review, moving_source
from trueskate_ai.idm import timed_review
from trueskate_ai.idm.timed_contacts import SCHEMA, SPIN_XY
from trueskate_ai.idm.timed_dataset import BUNDLE_SCHEMA, FRAME_SHAPE, file_hash, load_bundle
from trueskate_ai.idm.trick import review


def capture(folder):
    folder.mkdir()
    movie = moving_source(folder, "ffmpeg")["video"]
    movie.rename(folder/"native.mp4")
    video_hash = file_hash(folder/"native.mp4")
    pts = np.arange(360)/60
    bundle = folder/"admitted-bundle"
    bundle.mkdir()
    path = bundle/"frames.npy"
    movie_array = np.lib.format.open_memmap(path, mode="w+", dtype="uint8", shape=(len(pts), *FRAME_SHAPE))
    del movie_array
    np.save(bundle/"pts.npy", pts)
    contacts = []
    for track, down, up, xy in ((0,400_000,1_200_000,[.12,.55]),(1,600_000,1_400_000,[.7,.58]),
                                (2,700_000,1_100_000,SPIN_XY)):
        samples = [[down,*xy]]
        if track == 0:
            samples.append([999_999,.3,.63])
        contacts.append(dict(track=track, role=("index","middle","spin")[track], down_us=down,
                             up_us=up, samples=samples, lift_xy=samples[-1][1:]))
    labels = dict(schema=SCHEMA,timebase="native-video-us",tracks_known=[True]*3,roles_known=[True]*2,
                  valid_intervals_us=[[0,6_000_000]],contacts=contacts,
                  source=dict(kind="pico-usb-completion",admission="passed",video_sha256=video_hash,
                              receipts_sha256="1"*64,clock_evidence_sha256="2"*64))
    (bundle/"labels.json").write_text(json.dumps(labels))
    row = dict(id="fixture",group="fixture",split="train",park="Workshop",deck="unidentified",
               episodes=[[0,300]],frames="frames.npy",pts="pts.npy",labels="labels.json")
    manifest = bundle/"bundle.json"
    manifest.write_text(json.dumps(dict(schema=BUNDLE_SCHEMA,recordings=[row])))
    identity,_ = load_bundle(manifest)
    admission = dict(schema="pico-timed-capture-admission-v1",status="admitted",
                     id=row["id"],episodes=row["episodes"],video_sha256=video_hash,bundle_digest=identity)
    (folder/"admission.json").write_text(json.dumps(admission))
    return folder


def test_timed_review_preserves_spins_overlaps_and_native_frame_limits(tmp_path):
    folder = capture(tmp_path/"capture")
    out = tmp_path/"reviewer"
    with pytest.raises(ValueError,match="requested 2 clips, found 1"):
        timed_review.prepare([folder],out,2)
    (manifest,_) = timed_review.prepare([folder],out,1)
    sample = manifest["samples"][0]
    assert sample["board_overlap"] and sample["spin"]
    assert len(sample["frame_times_s"]) == 300
    assert [st["family"] for st in sample["strokes"]] == ["index","middle","spin"]
    assert sample["frame_states"][59] == pytest.approx([1,.12,.55,1,.7,.58,1])
    assert sample["frame_states"][60] == pytest.approx([1,.3,.63,1,.7,.58,1])
    assert sample["frame_states"][66] == pytest.approx([1,.3,.63,1,.7,.58,0])
    assert sample["frame_states"][72] == pytest.approx([0,0,0,1,.7,.58,0])
    selection=review.load_selection(out)
    assert selection["clips"][0]["frames"] == 300
    assert selection["sha256"] == manifest["sha256"]
    with (folder/"native.mp4").open("ab") as modified:
        modified.write(b"changed")
    with pytest.raises(ValueError,match="matching their admitted movies"):
        timed_review.prepare([folder],out,1)


def test_native_timed_review_space_step_and_export(tmp_path):
    folder = capture(tmp_path/"capture")
    out = tmp_path/"reviewer"
    prepared = timed_review.prepare([folder],out,1)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1",0))
        port=probe.getsockname()[1]
    saved=[]
    def run():
        saved.append(review.serve(out,port=port,prepared=prepared))
    thread=threading.Thread(target=run,daemon=True)
    thread.start()
    try:
        with isolated_review(tmp_path) as (page, _):
            page.call("Page.addScriptToEvaluateOnNewDocument",source="""
                localStorage.setItem('trick-speed-review-ui', JSON.stringify({autoplay:false,speed:'1'}));
            """)
            page.call("Page.navigate",url=f"http://127.0.0.1:{port}")
            js=page.evaluate
            eventually(lambda: js("document.querySelector('#loading')?.hidden===true"))
            assert js("document.querySelector('#lastFrame').textContent")=="299"
            # Jump using the visible gesture button. Wait for the source image.
            js("document.querySelectorAll('.touch')[2].click()")
            eventually(lambda: js("document.querySelector('#frameNo').textContent==='42'"))
            assert js("Array.from(document.querySelectorAll('#rings circle[visibility=visible]'),n=>n.dataset.track)")==["0","1","2"]
            assert js("document.querySelectorAll('.touch.here').length")==3
            def source_index():
                rgb=js("Array.from(document.querySelector('canvas').getContext('2d').getImageData(8,8,1,1).data).slice(0,3)")
                from test_finger_review_playback import PALETTE
                distances=np.max(np.abs(PALETTE-np.array(rgb)),axis=1)
                assert distances.min()<10
                return int(distances.argmin())
            assert source_index()==42
            page.key("ArrowRight")
            eventually(lambda: js("document.querySelector('#frameNo').textContent==='43'"))
            assert source_index()==43
            page.key("Space")
            eventually(lambda: js("Number(document.querySelector('#frameNo').textContent)>47"))
            page.key("Space")
            eventually(lambda: js("document.querySelector('#play').textContent==='Play'"))
            assert source_index()==js("Number(document.querySelector('#frameNo').textContent)")
            js("document.querySelector('[data-verdict=K]').click();document.querySelector('#export').click()")
            eventually(lambda: saved)
            assert json.loads(Path(saved[0]).read_text())["clips"]==[dict(code="01",verdict="K",reason="")]
    finally:
        if thread.is_alive():
            (out/"review"/"verdicts.json").write_text("{}")
        thread.join(5)


def test_integer_skateboard_is_provenance_only_and_visible_in_review(tmp_path):
    from trueskate_ai.collection.skateboards import CATALOGUE
    from trueskate_ai.idm.timed_dataset import TimedWindows
    folder = capture(tmp_path/'capture')
    bundle = folder/'admitted-bundle'
    manifest = bundle/'bundle.json'
    data = json.loads(manifest.read_text())
    row, = data['recordings']
    row.pop('deck')
    row['skateboard'] = 0
    manifest.write_text(json.dumps(data))
    (bundle/'skateboards.json').write_bytes(CATALOGUE.read_bytes())
    labels_path = bundle/'labels.json'
    labels = json.loads(labels_path.read_text())
    labels['source']['skateboard'] = 0
    labels_path.write_text(json.dumps(labels))
    identity, records = load_bundle(manifest)
    assert records[0][0]['skateboard'] == 0
    assert 'skateboard' not in TimedWindows(records,'train')[0]
    admission = json.loads((folder/'admission.json').read_text())
    admission['bundle_digest'] = identity
    (folder/'admission.json').write_text(json.dumps(admission))
    review_manifest,_ = timed_review.prepare([folder],tmp_path/'review',1)
    sample, = review_manifest['samples']
    assert sample['skateboard'] == 0
    assert 'Slot 00' in sample['skateboard_description']
    labels['source']['skateboard'] = 1
    labels_path.write_text(json.dumps(labels))
    with pytest.raises(ValueError,match='condition'):
        load_bundle(manifest)


def split_episodes(folder, episodes, *, drop_frames=False):
    """Give a fixture capture several admitted episodes; optionally drop its training frames."""
    bundle = folder/"admitted-bundle"
    with (folder/"native.mp4").open("ab") as movie:  # a distinct recording of the same frames
        movie.write(folder.name.encode())
    labels = json.loads((bundle/"labels.json").read_text())
    labels["source"]["video_sha256"] = file_hash(folder/"native.mp4")
    (bundle/"labels.json").write_text(json.dumps(labels))
    data = json.loads((bundle/"bundle.json").read_text())
    data["recordings"][0]["episodes"] = episodes
    (bundle/"bundle.json").write_text(json.dumps(data))
    admission = json.loads((folder/"admission.json").read_text())
    admission.update(episodes=episodes, labels_sha256=file_hash(bundle/"labels.json"),
                     video_sha256=labels["source"]["video_sha256"])
    if not drop_frames:
        admission["bundle_digest"] = load_bundle(bundle/"bundle.json")[0]
    (folder/"admission.json").write_text(json.dumps(admission))
    if drop_frames:
        (bundle/"frames.npy").unlink()
    return folder


def test_seeded_random_pick_spans_captures_and_needs_no_training_frames(tmp_path):
    first = split_episodes(capture(tmp_path/"a"), [[0, 120], [120, 120], [240, 120]], drop_frames=True)
    second = split_episodes(capture(tmp_path/"b"), [[0, 300]])
    picked, population = timed_review.random_pick([first, second], 3, 7)
    assert population == 4 and len(picked) == 3
    assert picked == timed_review.random_pick([first, second], 3, 7)[0]
    with pytest.raises(ValueError, match="requested 5 clips, found 4"):
        timed_review.random_pick([first, second], 5, 7)
    manifest, _ = timed_review.prepare([first, second], tmp_path/"review", 3, seed=7)
    expected = [(name == "b", start) for name, start, _ in picked]
    assert sorted((c["frames"] == 300, c["run"]) for c in review.load_selection(tmp_path/"review")["clips"]) == \
        sorted(expected)
    assert [s["code"] for s in manifest["samples"]] == ["01", "02", "03"]
    assert [len(s["frame_times_s"]) for s in manifest["samples"]] == [c["frames"] for c in
                                                                     review.load_selection(tmp_path/"review")["clips"]]
    selection = review.load_selection(tmp_path/"review")
    assert selection["seed"] == 7 and selection["population"] == 4
    labels = first/"admitted-bundle"/"labels.json"
    labels.write_text(labels.read_text() + " ")
    with pytest.raises(ValueError, match="differ from the admitted labels"):
        timed_review.prepare([first, second], tmp_path/"other", 4, seed=7)


def test_recut_episode_override_is_bound_and_rechecked(tmp_path):
    from trueskate_ai.idm.timed_recut import RECUT_SCHEMA
    first = split_episodes(capture(tmp_path/"a"), [[0, 120], [120, 120], [240, 120]], drop_frames=True)
    admission = json.loads((first/"admission.json").read_text())

    def listing(name, **changes):
        row = dict(id=admission["id"], old_episodes=admission["episodes"], labels_sha256=admission["labels_sha256"],
                   video_sha256=admission["video_sha256"], bundle_digest=admission["bundle_digest"],
                   episodes=[[0, 120]], episode_selection=None) | changes
        path = tmp_path/name
        path.write_text(json.dumps(dict(schema=RECUT_SCHEMA, fade_us=400_000, end_margin_us=200_000, recordings=[row])))
        return timed_review.load_overrides(path)

    picked, population = timed_review.random_pick([first], 1, 7, listing("ok.json"))
    assert population == 1 and picked == {(first.name, 0, 120)}
    with pytest.raises(ValueError, match="differs from its admission"):
        timed_review.random_pick([first], 1, 7, listing("stale.json", old_episodes=[[0, 120]]))
    # A first frame at the head of the valid interval breaks the trail rule.
    with pytest.raises(ValueError, match="fails the clip rules"):
        timed_review.prepare([first], tmp_path/"review", 1, seed=7, overrides=listing("ok.json"))
