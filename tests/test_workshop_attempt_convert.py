"""Offline attempt conversion: fake media, real frozen event and timing contracts."""
import copy
import json
from pathlib import Path

import pytest

from trueskate_ai.collection.tap_timing_calibration import TapOnset
from trueskate_ai.collection.wda_action_timing import BOUNDARIES
from trueskate_ai.data import workshop_attempt_convert as converter
from trueskate_ai.research.curved_audit import digest, reset_payload
from trueskate_ai.research.workshop_transfer_pilot import _command, _control_payload


def _fixture(tmp_path, *, active=False):
    candidate = dict(sha256="c" * 64, points=[[.3, .4], [.65, .45]],
                     times_ms=[0, 400])
    command = _command("sample" if active else "no_touch", 14,
                       {"actions": [{"type": "pointer"}]} if active else {"actions": []},
                       dispatch=active, candidate_sha256=candidate["sha256"])
    specs = [_command("control", 1.5, _control_payload(), role="start"),
             _command("reset", 3, reset_payload()), command,
             _command("reset", 22, reset_payload()),
             _command("control", 30, _control_payload(), role="middle"),
             _command("reset", 49, reset_payload()),
             _command("control", 57, _control_payload(), role="end")]
    trial = dict(trial_id="trial_01", candidate_kind="single_contact" if active else "no_touch",
                 candidate_sha256=candidate["sha256"], commands=specs,
                 training_admission=False)
    manifest = dict(schema="xr2-workshop-transfer-pilot-v1", sha256="a" * 64,
                    wda_revision="b" * 40, device="iPhone_XR2",
                    park="The Workshop", device_logical_size=[414, 896],
                    settings={"mode": "fixture"}, board={"deck": "fixture"},
                    initial_state={"camera": "fixture"}, trials=[trial],
                    candidates=[candidate])
    manifest["sha256"] = digest({k: v for k, v in manifest.items() if k != "sha256"})
    plan = converter.seal_export_plan(
        manifest, run_id="fixture", open_skate_sha="d" * 40,
        trueskate_ai_sha="e" * 40,
        assignments=[dict(trial_id="trial_01", split="train",
                          action_class="no_touch" if not active else "short_drag",
                          parameter_cell="cell_01")])
    root = tmp_path / "attempts"
    directory = root / "trial_01"
    directory.mkdir(parents=True)
    events, schedule, records = [], [], []
    for spec in specs:
        slot = spec["slot_s"]
        events.append(dict(spec=spec, dispatched=spec.get("dispatch", True), success=True,
                           call_start_monotonic_s=1000 + slot,
                           call_end_monotonic_s=1000 + slot + .2,
                           call_start_epoch_s=2000 + slot,
                           call_end_epoch_s=2000 + slot + .2))
        schedule.append(dict(kind=spec["kind"], slot_s=slot,
                             woke_monotonic_s=1000 + slot, lateness_s=0))
        if spec.get("dispatch", True):
            stamps = {name: dict(monotonic_s=100 + slot + .01 * i,
                                 epoch_s=2000 + slot + .01 * i)
                      for i, name in enumerate(BOUNDARIES)}
            records.append(dict(sequence=len(records), outcome="success",
                                missing_ios_callback=False, ios_callback_result="success",
                                session_id="wda-fixture", **stamps))
    execution = dict(schema="xr2-workshop-transfer-execution-v1",
                     manifest_sha256=manifest["sha256"], trial_id="trial_01",
                     events=events, schedule=schedule, error=None, failures=[],
                     timing_report_retained=True,
                     pre_record_events=[dict(kind="pre_record_reset",
                                             payload_sha256=digest(reset_payload()), success=True)],
                     video=dict(start_call_monotonic_s=1000))
    report = dict(schema_version=1, build_revision=manifest["wda_revision"],
                  dropped_records=0, records=records)
    planned = dict(manifest_sha256=manifest["sha256"], trial=trial,
                   wda_revision=manifest["wda_revision"], settings=manifest["settings"],
                   board=manifest["board"], initial_state=manifest["initial_state"])
    reservation = dict(manifest_sha256=manifest["sha256"], trial_id="trial_01",
                       candidate_sha256=candidate["sha256"])
    for name, value in (("execution.json", execution), ("wda-timing.json", report),
                        ("planned.json", planned), ("reservation.json", reservation)):
        (directory / name).write_text(json.dumps(value))
    (directory / "original.mov").write_bytes(b"fake native movie for offline unit test")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    return manifest, plan, root, manifest_path, plan_path, execution, report, planned


def _fake_media(monkeypatch):
    pts = [i / 30 for i in range(1800)]
    monkeypatch.setattr(converter, "_probe_video", lambda path: (pts, [828, 1792]))
    monkeypatch.setattr(converter, "_encode", lambda mov, output, selected:
                        output.write_bytes(b"compact exact-frame fixture"))
    monkeypatch.setattr(converter, "_detect_control", lambda mov, pts, approx:
                        TapOnset(onset_s=approx + .1, score=10., threshold=6.))
    monkeypatch.setattr(converter, "verify_manifest", lambda value, *, repo: value)


def test_no_touch_attempt_exports_virtual_onset_and_qualification(tmp_path, monkeypatch):
    manifest, plan, attempts, manifest_path, plan_path, *_ = _fixture(tmp_path)
    _fake_media(monkeypatch)
    output = tmp_path / "bundle"
    records = converter.convert_attempts(
        manifest_path=manifest_path, plan_path=plan_path, attempts_root=attempts,
        output=output, repo=tmp_path, trial_ids=["trial_01"])
    record = records[0]
    assert record["command"]["contacts"] == []
    assert record["split"] == "train"
    assert record["capture"]["calibration"]["visible_onset_pts_s"] == pytest.approx(14.1)
    assert record["capture"]["calibration"]["middle_heldout_residual_s"] == pytest.approx(0)
    assert len(record["capture"]["frame_pts_s"]) == 32
    segment = output / record["capture"]["source_sample_path"]
    source, report, execution, planned = converter.load_no_touch_attempt_evidence(
        segment, root=output)
    assert source["no_touch_observation"]["sample_command_dispatched"] is False
    assert len(source["gestures"]) == 6
    assert len(report["records"]) == 6
    qualification = json.loads((attempts / "trial_01" / "qualification.json").read_text())
    assert qualification["schema"] == converter.QUALIFICATION_SCHEMA
    assert qualification["accepted"] is True
    assert qualification["manifest_sha256"] == manifest["sha256"]
    assert all(qualification["technical_capture"].values())
    assert qualification["training_admission"] is False


def test_relabelled_active_attempt_and_extra_wda_record_fail(tmp_path):
    manifest, plan, attempts, _, _, execution, report, planned = _fixture(tmp_path)
    mapped, _ = converter._audit_events(manifest, manifest["trials"][0], execution, report)
    assert len(mapped) == 7
    segment = dict(schema=converter.SEGMENT_SCHEMA, trial_id="trial_01",
                   manifest_sha256=manifest["sha256"],
                   gestures=[dict(kind=item["spec"]["kind"], role=item["spec"].get("role"),
                                  payload_sha256=item["spec"]["payload_sha256"],
                                  wda_action_sequence=item["wda_action_sequence"],
                                  calibration_control=item["spec"]["kind"] == "control")
                             for item in mapped if item["record"]],
                   wda_action_count=6,
                   no_touch_observation=dict(accepted=True, sample_command_dispatched=False,
                                             candidate_sha256=manifest["trials"][0]["candidate_sha256"]))
    changed = copy.deepcopy(planned)
    changed["trial"]["candidate_kind"] = "single_contact"
    with pytest.raises(ValueError, match="no-touch source"):
        converter.validate_no_touch_attempt_evidence(segment, report, execution, changed)
    extra = copy.deepcopy(report)
    extra["records"].append({**copy.deepcopy(extra["records"][-1]), "sequence": 6})
    with pytest.raises(ValueError, match="expected 6 WDA"):
        converter.validate_no_touch_attempt_evidence(segment, extra, execution, planned)
    missing = copy.deepcopy(segment)
    missing["gestures"].pop()
    with pytest.raises(ValueError, match="omitted dispatched"):
        converter.validate_no_touch_attempt_evidence(missing, report, execution, planned)


def test_conversion_fails_closed_on_missing_visible_control_or_plan_inventory(tmp_path, monkeypatch):
    manifest, plan, attempts, manifest_path, plan_path, *_ = _fixture(tmp_path)
    _fake_media(monkeypatch)
    monkeypatch.setattr(converter, "_detect_control", lambda *args: None)
    with pytest.raises(ValueError, match="visible start control"):
        converter.convert_attempts(manifest_path=manifest_path, plan_path=plan_path,
                                   attempts_root=attempts, output=tmp_path / "failed",
                                   repo=tmp_path, trial_ids=["trial_01"])
    assert not (tmp_path / "failed").exists()
    assert not (attempts / "trial_01" / "qualification.json").exists()
    bad = copy.deepcopy(plan)
    bad["trials"] = []
    bad["sha256"] = digest({k: v for k, v in bad.items() if k != "sha256"})
    with pytest.raises(ValueError, match="inventory"):
        converter.verify_export_plan(bad, manifest)


def test_middle_control_is_independent_holdout_gate(tmp_path, monkeypatch):
    _, _, attempts, manifest_path, plan_path, *_ = _fixture(tmp_path)
    _fake_media(monkeypatch)
    monkeypatch.setattr(converter, "_detect_control", lambda mov, pts, approx:
                        TapOnset(onset_s=approx + (.3 if approx == 30 else .1),
                                 score=10., threshold=6.))
    with pytest.raises(ValueError, match="held-out middle residual"):
        converter.convert_attempts(manifest_path=manifest_path, plan_path=plan_path,
                                   attempts_root=attempts, output=tmp_path / "failed",
                                   repo=tmp_path, trial_ids=["trial_01"])
    assert not (attempts / "trial_01" / "qualification.json").exists()


def test_export_plan_inventory_has_no_eight_trial_cap(tmp_path):
    manifest, *_ = _fixture(tmp_path)
    manifest["trials"] = [dict(manifest["trials"][0], trial_id=f"trial_{i:02d}")
                          for i in range(1, 10)]
    plan = converter.seal_export_plan(
        manifest, run_id="nine", open_skate_sha="d" * 40,
        trueskate_ai_sha="e" * 40,
        assignments=[dict(trial_id=f"trial_{i:02d}", split="pilot",
                          action_class="no_touch_after_reset", parameter_cell=f"cell_{i:02d}")
                     for i in range(1, 10)])
    assert len(converter.verify_export_plan(plan, manifest)["trials"]) == 9
