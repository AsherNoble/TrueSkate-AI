import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from trueskate_ai.idm import finger_labels as fl
from trueskate_ai.idm.timed_contacts import SCHEMA, SPIN_XY, query_targets, validate_labels
from trueskate_ai.idm.timed_dataset import BUNDLE_SCHEMA, load_bundle
from trueskate_ai.idm.timed_metrics import finger_report
from trueskate_ai.idm.timed_teacher import loss_function
from trueskate_ai.idm.timed_training import score_episode, train
from trueskate_ai.policy.scene import finger_touches as ft
from trueskate_ai.policy.scene.finger_review import Review

SHA = "a"*64


def touch(name, track, down, up, xy=(.4, .5)):
    return dict(gesture_id=name, track=track, down_us=down, up_us=up, samples=[[down, *xy]], lift_xy=list(xy))


def execution(rows):
    rows = [*rows, dict(gesture_id="spin", track=2, down_us=30_013, up_us=30_750,
                        samples=[[30_013, *SPIN_XY]], lift_xy=list(SPIN_XY))]
    return validate_labels(dict(schema=SCHEMA, timebase="native-video-us", tracks_known=[True]*3, roles_known=[True]*2,
        contacts=rows, valid_intervals_us=[[0, 5_000_000]], source=dict(kind="pico-usb-completion",
        admission="passed", video_sha256="1"*64, receipts_sha256="2"*64, clock_evidence_sha256="3"*64)))


def entry(**fingers):
    return dict(labels_sha256=SHA, touches={k: dict(finger=v, reason="random" if v == "undefined" else "manual",
                **({} if v == "undefined" else {"touch": k})) for k, v in fingers.items()})


def tensors(labels):
    truth = query_targets(labels, np.arange(0, 60_000, 2_000))
    return {k: torch.tensor(v)[None] for k, v in truth.items()}


def confident(target):
    """Predictions which reproduce ``target`` exactly."""
    pred = {k: target[k].clone().float() for k in ("offsets", "xy", "edge_xy", "move_offsets", "move_xy")}
    return pred | {k: torch.where(target[k] > 0, 12., -12.) for k in ("level", "edges", "moves")}


def test_only_known_fingers_constrain_the_loss_and_each_touch_is_judged_alone():
    known, free = touch("a", 0, 3_000, 9_000), touch("b", 0, 21_000, 27_000)
    labels = execution([known, free])
    def loss(guess_a, guess_b, **fingers):
        prediction = execution([dict(known, track=guess_a), dict(free, track=guess_b)])
        return loss_function(confident(tensors(prediction)), tensors(fl.apply(labels, entry(**fingers), SHA))).item()
    right = loss(0, 0, a="index", b="undefined")
    assert loss(0, 1, a="index", b="undefined") == pytest.approx(right, abs=1e-5)
    assert loss(1, 0, a="index", b="undefined") > right+1
    assert loss(1, 1, a="index", b="undefined") > right+1
    # The operator's finger wins over the track the Pico happened to use.
    assert loss(1, 0, a="middle", b="undefined") == pytest.approx(right, abs=1e-5)
    # Missing an undefined touch still costs: only its finger is free.
    absent = confident(tensors(execution([known])))
    assert loss_function(absent, tensors(fl.apply(labels, entry(a="index", b="undefined"), SHA))).item() > right+1


def test_executed_track_of_an_undefined_touch_does_not_matter():
    torch.manual_seed(0)
    rows = [touch("a", 0, 3_000, 9_000), touch("b", 1, 5_000, 12_000, (.7, .3)), touch("c", 1, 21_000, 27_000)]
    target = tensors(fl.apply(execution(rows), entry(a="undefined", b="undefined", c="undefined"), SHA))
    pred = {k: torch.randn_like(v.float()) for k, v in confident(target).items()}
    flipped = [dict(r, track=1-r["track"]) for r in rows]
    other = tensors(fl.apply(execution(flipped), entry(a="undefined", b="undefined", c="undefined"), SHA))
    assert loss_function(pred, target).item() == pytest.approx(loss_function(pred, other).item(), rel=1e-5)


def test_overlap_keeps_two_fingers_and_carries_the_known_one():
    rows = [touch("a", 0, 3_000, 9_000), touch("b", 1, 5_000, 12_000, (.7, .3)), touch("c", 0, 21_000, 27_000)]
    labels = execution(rows)
    before = copy.deepcopy(labels)
    result = validate_labels(fl.apply(labels, entry(a="middle", b="undefined", c="undefined"), SHA))
    assert labels == before
    assert [c["track"] for c in result["contacts"]] == [1, 0, 0, 2]
    assert [known for _, known in result["finger_spans"]] == [True, False]
    timing = [(c["down_us"], c["up_us"], c["samples"], c["lift_xy"]) for c in result["contacts"]]
    assert timing == [(c["down_us"], c["up_us"], c["samples"], c["lift_xy"]) for c in labels["contacts"]]
    with pytest.raises(ValueError, match="same finger"):
        fl.apply(labels, entry(a="index", b="index", c="undefined"), SHA)
    for bad in (None, entry(a="index", b="undefined"), dict(entry(a="index", b="undefined", c="undefined"), labels_sha256="b"*64)):
        with pytest.raises(ValueError):
            fl.apply(labels, bad, SHA)
    guessed = entry(a="index", b="undefined", c="undefined")
    guessed["touches"]["a"]["reason"] = "random"
    with pytest.raises(ValueError, match="operator review"):
        fl.apply(labels, guessed, SHA)


def test_touch_score_ignores_the_finger_which_is_scored_separately():
    rows = [touch("a", 0, 3_000, 9_000), touch("b", 1, 21_000, 27_000), touch("c", 0, 40_000, 47_000)]
    truth = fl.apply(execution(rows), entry(a="index", b="middle", c="undefined"), SHA)
    guesses = [dict(c, track=1-c["track"]) if c["gesture_id"] in "ac" else c for c in truth["contacts"]]
    fingers = []
    counts, _, tracks = score_episode(truth, guesses, 0, 60_000, finger_results=fingers)
    assert counts.tolist() == [4, 4, 4, 4, 0] and len(tracks) == 2
    report = finger_report(fingers)
    assert (report["index"]["right"], report["index"]["wrong"]) == (0, 1)
    assert (report["middle"]["accuracy"], report["balanced_accuracy"]) == (1, .5)
    assert report["random_chosen"] == dict(index=0, middle=1, missed=0)
    # The same touch on both fingers: one is matched and the other is an extra.
    doubled = [*truth["contacts"], dict(truth["contacts"][0], track=1)]
    fingers = []
    counts, _, _ = score_episode(truth, doubled, 0, 60_000, finger_results=fingers)
    assert counts.tolist() == [4, 5, 4, 4, 1] and finger_report(fingers)["reported_on_both"] == 1


def test_pooled_matching_uses_position_when_two_fingers_land_together():
    rows = [touch("a", 0, 3_000, 9_000, (.2, .2)), touch("b", 1, 3_400, 9_000, (.8, .8))]
    truth = fl.apply(execution(rows), entry(a="index", b="middle"), SHA)
    late = [dict(touch("a", 0, 3_400, 9_000, (.2, .2))), dict(touch("b", 1, 3_000, 9_000, (.8, .8)))]
    counts, _, _ = score_episode(truth, late, 0, 20_000)
    assert counts.tolist() == [2, 2, 2, 2, 0]


def plan(gestures, sequences):
    return dict(gestures=[dict(g, xs=[.4], ys=[.5]) for g in gestures], sequences=sequences)


def test_resolution_uses_reviews_only_and_shares_one_label_across_detections():
    labels = execution([touch("r", 0, 3_000, 9_000), touch("h", 1, 11_000, 15_000), touch("m", 0, 21_000, 27_000)])
    where = dict(origin="human-derived", video_sha256="v", gesture_sha256="g")
    p = plan([dict(gesture_id="r", sequence_id="s0", finger=0, role="index", role_source="programmed"),
              dict(gesture_id="h", sequence_id="s1", finger=1, role="middle", source_gesture_index=2),
              dict(gesture_id="m", sequence_id="s2", finger=0, role="unknown", source_gesture_index=0,
                   source_down_us=1_000_000, source_track=0)],
             [dict(sequence_id="s0", origin="procedural"), dict(where, sequence_id="s1", source_recording="kick"),
              dict(where, sequence_id="s2", label_origin="model1-prediction")])
    reviewed = {("kick", "g", 2): dict(role="middle", role_source="operator_rule")}
    rows, problems = fl.resolve(labels, p, reviewed, {})
    assert [rows[k]["finger"] for k in "rhm"] == ["undefined", "middle", "undefined"] and not problems
    def member(down, track, xy=(.4, .5)):
        return dict(down_us=down, up_us=down+9_000, track=track, xy=list(xy))
    batch = dict(movies=[dict(id="film", video_sha256="v", gesture_sha256="t",
                              touches=[dict(id="T", members=[member(1_010_000, 1), member(1_000_000, 0)])])])
    def found(role):
        return fl.touch_index([(batch, dict(recordings=[dict(source_recording="film", gesture_sha256="t",
                                                            gestures=[dict(role=role)])]))])
    rows, _ = fl.resolve(labels, p, reviewed, found("middle"))
    assert rows["m"] == dict(finger="middle", reason="manual", touch="T")
    p["gestures"][2]["source_down_us"] = 1_020_000  # a later IDM's onset for the same touch
    assert fl.resolve(labels, p, reviewed, found("middle"))[0]["m"]["finger"] == "middle"
    for role in ("unsure", "invalid", None):
        assert fl.resolve(labels, p, reviewed, found(role))[0]["m"]["finger"] == "undefined"
    p["gestures"][0]["finger"] = 1
    with pytest.raises(ValueError, match="differs from the plan"):
        fl.resolve(labels, p, reviewed, {})


def test_a_fragment_beside_the_labelled_touch_takes_the_other_finger():
    labels = execution([touch("bit", 0, 3_000, 9_000), touch("real", 1, 9_000, 27_000)])
    where = dict(origin="human-derived", video_sha256="v", gesture_sha256="g", label_origin="model1-prediction")
    p = plan([dict(gesture_id=k, sequence_id="s", finger=f, role="unknown", source_gesture_index=f,
                   source_down_us=down, source_track=f) for k, f, down in (("bit", 0, 990_000), ("real", 1, 1_000_000))],
             [dict(where, sequence_id="s")])
    def resolve(role):
        return fl.resolve(labels, p, {}, {("v", 1_000_000, 1): dict(role=role, touch="T", xy=[.4, .5])})
    rows, problems = resolve("middle")
    assert not problems and rows["real"] == dict(finger="middle", reason="manual", touch="T")
    assert (rows["bit"]["finger"], rows["bit"]["reason"]) == ("undefined", "fragment")
    for role, tracks in (("middle", {"bit": 0, "real": 1}), ("index", {"bit": 1, "real": 0})):
        used = fl.apply(labels, dict(labels_sha256=SHA, touches=resolve(role)[0]), SHA)
        assert {c["gesture_id"]: c["track"] for c in used["contacts"] if c["track"] < 2} == tracks
        assert used["roles_known"] == [True, True]


def test_loader_requires_every_recording_and_v4_requires_the_file(tmp_path):
    np.save(tmp_path/"frames.npy", np.zeros((300, 288, 128, 3), np.uint8))
    np.save(tmp_path/"pts.npy", np.arange(300)/60)
    path = tmp_path/"labels.json"
    path.write_text(json.dumps(execution([touch("a", 0, 3_000, 9_000)])))
    (tmp_path/"bundle.json").write_text(json.dumps(dict(schema=BUNDLE_SCHEMA, recordings=[dict(id="unit", group="g",
        park="p", deck="d", split="train", frames="frames.npy", pts="pts.npy", labels="labels.json", episodes=[[0, 300]])])))
    fingers = tmp_path/"fingers.json"
    def save(recordings):
        fingers.write_text(json.dumps(dict(schema=fl.SCHEMA, recordings=recordings)))
    row = dict(entry(a="middle"), labels_sha256=fl.file_sha256(path))
    save(dict(unit=row))
    plain, _ = load_bundle(tmp_path/"bundle.json")
    identity, records = load_bundle(tmp_path/"bundle.json", fingers=fingers)
    assert identity == plain and records[0][3]["contacts"][0]["track"] == 1
    save({})
    with pytest.raises(ValueError, match="unit: recording has no finger labels"):
        load_bundle(tmp_path/"bundle.json", fingers=fingers)
    with pytest.raises(ValueError, match="requires finger labels"):
        train(tmp_path/"bundle.json", tmp_path/"run", epochs=1, width=4, device="cpu", unique_windows=True)


def test_builder_matches_the_executed_plan_and_refuses_ambiguity():
    spec = importlib.util.spec_from_file_location("bfl", Path(__file__).parents[1]/"scripts/idm/build_finger_labels.py")
    bfl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bfl)
    labels = execution([touch("r", 0, 3_000, 9_000)])
    good = plan([dict(gesture_id="r", sequence_id="s", finger=0, role="index")], [dict(sequence_id="s", origin="procedural")])
    other = copy.deepcopy(good)
    other["gestures"][0]["finger"] = 1
    assert bfl.match_plan("x", labels, [other, good]) is good
    changed = copy.deepcopy(good)
    changed["sequences"][0]["origin"] = "human-derived"
    with pytest.raises(ValueError, match="disagree"):
        bfl.match_plan("x", labels, [good, changed])
    with pytest.raises(ValueError, match="no plan"):
        bfl.match_plan("x", labels, [])


def test_batch_hides_validation_guesses_and_round_trips_to_labels(tmp_path):
    def hit(down, track, teacher="t", xy=(.4, .5)):
        return dict(down_us=down, up_us=down+9_000, track=track, xy=list(xy), samples=[[down, *xy]],
                    lift_xy=list(xy), teacher=teacher, epoch=1)
    rows = [hit(1_000_000, 0), hit(1_020_000, 1, "u"), hit(1_000_000, 1, xy=(.45, .5)), hit(9_000_000, 1)]
    groups = ft.merge(rows)
    assert sorted(len(g) for g in groups) == [1, 1, 2]  # one IDM's simultaneous tracks stay two touches
    movies = []
    for split in ("train", "validation"):
        video = tmp_path/f"{split}.mov"
        video.write_bytes(split.encode())
        movies.append(dict(id=split, video=str(video), video_sha256=fl.file_sha256(video), split=split,
                           touches=[dict(id=f"{split}{i}", members=g) for i, g in enumerate(groups)]))
    found = dict(schema="x", movies=movies)
    # A later IDM saw the first touch and its fragment as one moving gesture.
    swipe = dict(down_us=995_000, up_us=1_060_000, samples=[[995_000, .4, .5], [1_040_000, .6, .5]], lift_xy=[.7, .5], track=1)
    joined = ft.attach_paths([dict(id="a", members=groups[0]), dict(id="b", members=[hit(1_045_000, groups[0][0]["track"], xy=(.6, .5))]),
                              dict(id="c", members=[hit(9_000_000, 1)])], [swipe])
    assert [(t["id"], len(t["members"]), t.get("moves")) for t in joined] == [("a", len(groups[0])+1, True), ("c", 1, None)]
    assert "track" not in joined[0]["display"] and not ft.stretches(dict(touches=[joined[1]]))
    batch = ft.choose(found, dict(train=10, validation=1), points=True)
    assert {m["split"]: len(m["touches"]) for m in batch["movies"]} == dict(train=3, validation=batch and
            len(next(m for m in batch["movies"] if m["split"] == "validation")["touches"]))
    ft.write_batch(batch, tmp_path/"batch")
    sources = ft.load_batch(tmp_path/"batch")
    review = Review(sources, tmp_path/"batch")
    sent = {r["id"]: r for r in review.manifest()["sources"]}
    assert all("guesses" in g for g in sent["train"]["gestures"])
    assert "guess" not in json.dumps(sent["validation"]) and "track" not in json.dumps(sent["validation"])
    review.edit("edit", dict(revision=0, source="train", index=0, role="index"))
    exported = json.loads(Path(review.edit("export", dict(revision=1))["path"]).read_text())
    labels = fl.touch_index([(json.loads((tmp_path/"batch/batch.json").read_text()), exported)])
    first = next(m for m in batch["movies"] if m["id"] == "train")["touches"][0]
    assert {v["touch"] for v in labels.values()} == {first["id"]} and len(labels) == len(first["members"])
    skipped = ft.choose(found, dict(train=10), skip={first["id"]}, points=True)
    assert first["id"] not in {t["id"] for m in skipped["movies"] for t in m["touches"]}


def test_touches_from_excluded_footage_never_teach_a_finger(monkeypatch):
    from trueskate_ai import excluded_footage
    labels = execution([touch("h", 1, 11_000, 15_000)])
    p = plan([dict(gesture_id="h", sequence_id="s", finger=1, role="middle", source_gesture_index=2)],
             [dict(sequence_id="s", origin="human-derived", video_sha256="v", gesture_sha256="g", source_recording="kick")])
    reviewed = {("kick", "g", 2): dict(role="middle", role_source="operator_rule")}
    assert fl.resolve(labels, p, reviewed, {})[0]["h"]["finger"] == "middle"
    monkeypatch.setitem(excluded_footage.EXCLUDED, "v", dict(bytes=1, reason="side"))
    assert fl.resolve(labels, p, reviewed, {})[0]["h"] == dict(finger="undefined", reason="excluded recording")
