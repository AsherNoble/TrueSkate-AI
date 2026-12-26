"""Offline conversion of frozen XR2 Workshop attempts to evidence-backed trials.

All labels are submitted commands. In particular a no-touch onset is a virtual
schedule anchor interpolated between WDA controls, not an observed contact.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from trueskate_ai.collection.tap_timing_calibration import (
    detect_tap_onset, fit_two_anchor_timeline,
)
from trueskate_ai.collection.wda_action_timing import validate_action_timing_report
from trueskate_ai.data.timing_screen import TWO_ANCHOR_METHOD
from trueskate_ai.data.workshop_trial_export import _probe_video, _sha256
from trueskate_ai.research.curved_audit import digest, reset_payload
from trueskate_ai.research.workshop_transfer_pilot import _control_payload, verify_manifest

PLAN_SCHEMA = "xr2-workshop-attempt-export-plan-v1"
QUALIFICATION_SCHEMA = "xr2-workshop-trial-qualification-v1"
SEGMENT_SCHEMA = "xr2-workshop-attempt-segment-v1"
TRIAL_SCHEMA = "workshop-trial-v1"
SPLITS = frozenset({"pilot", "train", "val", "test"})
CONTROL_POINT = (0.5, 0.5)
PRE_S = 0.5
POST_S = 1.8
MAX_FRAMES = 32
MAX_RATE_ERROR = 0.0008
MAX_MIDDLE_RESIDUAL_S = 1.5 / 30
MAX_SCHEDULE_ERROR_S = 0.15


def _read(path: Path) -> dict:
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _source(path: Path) -> Path:
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"required regular source file is missing: {path}")
    return path


def verify_export_plan(plan: dict, manifest: dict) -> dict:
    if (plan.get("schema") != PLAN_SCHEMA or
            plan.get("sha256") != digest({k: v for k, v in plan.items() if k != "sha256"}) or
            plan.get("manifest_sha256") != manifest["sha256"] or
            not isinstance(plan.get("run_id"), str) or not plan["run_id"] or
            not isinstance(plan.get("open_skate_sha"), str) or not plan["open_skate_sha"] or
            not isinstance(plan.get("trueskate_ai_sha"), str) or not plan["trueskate_ai_sha"]):
        raise ValueError("export plan identity or seal is invalid")
    rows = plan.get("trials")
    if (not isinstance(rows, list) or len(rows) != len(manifest["trials"]) or
            {r.get("trial_id") for r in rows if isinstance(r, dict)} !=
            {t["trial_id"] for t in manifest["trials"]}):
        raise ValueError("export plan must inventory every frozen trial exactly once")
    for row in rows:
        if (not isinstance(row, dict) or set(row) !=
                {"trial_id", "split", "action_class", "parameter_cell"} or
                row["split"] not in SPLITS or
                not all(isinstance(row[k], str) and row[k] for k in
                        ("action_class", "parameter_cell"))):
            raise ValueError("every export assignment needs frozen split, action class and cell")
        trial = next(item for item in manifest["trials"] if item["trial_id"] == row["trial_id"])
        if ((trial["candidate_kind"] == "no_touch") !=
                row["action_class"].startswith("no_touch")):
            raise ValueError("frozen action class contradicts candidate kind")
    return plan


def seal_export_plan(manifest: dict, *, run_id: str, open_skate_sha: str,
                     trueskate_ai_sha: str, assignments: list[dict]) -> dict:
    """Seal explicit assignments; never infer class, split, or outcome."""
    body = dict(schema=PLAN_SCHEMA, manifest_sha256=manifest["sha256"],
                run_id=run_id, open_skate_sha=open_skate_sha,
                trueskate_ai_sha=trueskate_ai_sha, trials=assignments)
    result = {**body, "sha256": digest(body)}
    return verify_export_plan(result, manifest)


def _audit_events(manifest: dict, trial: dict, execution: dict, report: dict) -> tuple[list[dict], list[dict]]:
    specs = trial["commands"]
    events = execution.get("events")
    if (execution.get("schema") != "xr2-workshop-transfer-execution-v1" or
            execution.get("manifest_sha256") != manifest["sha256"] or
            execution.get("trial_id") != trial["trial_id"] or
            execution.get("error") is not None or execution.get("failures") != [] or
            not isinstance(events, list) or len(events) != len(specs) or
            execution.get("timing_report_retained") is not True):
        raise ValueError("attempt execution is incomplete or mismatches frozen trial")
    schedule = execution.get("schedule")
    if not isinstance(schedule, list) or len(schedule) != len(specs):
        raise ValueError("attempt schedule is incomplete")
    expected_count = sum(spec.get("dispatch", True) for spec in specs)
    records = validate_action_timing_report(
        report, expected_revision=manifest["wda_revision"], expected_count=expected_count)
    result = []
    record_index = 0
    previous_host = -math.inf
    first_wake = None
    first_slot = None
    for spec, event, wake in zip(specs, events, schedule):
        if (event.get("spec") != spec or event.get("dispatched") is not spec.get("dispatch", True) or
                event.get("success") is not True or
                wake.get("kind") != spec["kind"] or wake.get("slot_s") != spec["slot_s"] or
                not isinstance(wake.get("lateness_s"), (int, float)) or
                abs(float(wake["lateness_s"])) > 0.10 or
                spec["payload_sha256"] != digest(spec["payload"])):
            raise ValueError("executed command or schedule differs from frozen payload")
        start = float(event["call_start_monotonic_s"])
        end = float(event["call_end_monotonic_s"])
        woke = float(wake["woke_monotonic_s"])
        if first_wake is None:
            first_wake, first_slot = woke, float(spec["slot_s"])
        if (not all(math.isfinite(v) for v in (start, end, woke)) or
                start < previous_host or end < start or
                abs(start - woke) > MAX_SCHEDULE_ERROR_S or
                abs((woke - first_wake) - (float(spec["slot_s"]) - first_slot)) >
                MAX_SCHEDULE_ERROR_S):
            raise ValueError("host event timeline is invalid")
        previous_host = end
        if event["dispatched"]:
            record = records[record_index]
            # Match the WDA request to the exact host dispatch interval. WDA
            # sequence alone is insufficient if another action was interleaved.
            entered = float(record["request_entered"]["epoch_s"])
            submitted = float(record["submitted_to_ios"]["epoch_s"])
            if (not float(event["call_start_epoch_s"]) - .1 <= entered <=
                    submitted <= float(event["call_end_epoch_s"]) + .1):
                raise ValueError("WDA record is not inside its dispatched host event")
            result.append({"spec": spec, "event": event, "record": record,
                           "wda_action_sequence": record_index})
            record_index += 1
        else:
            if spec["kind"] != "no_touch" or spec["payload"] != {"actions": []}:
                raise ValueError("only the sealed no-touch sample can omit dispatch")
            result.append({"spec": spec, "event": event, "record": None,
                           "wda_action_sequence": None})
    if record_index != len(records):
        raise ValueError("WDA record mapping is not bijective")
    sample = [item for item in result if item["spec"]["kind"] in {"sample", "no_touch"}]
    if len(sample) != 1 or ((trial["candidate_kind"] == "no_touch") !=
                            (sample[0]["record"] is None)):
        raise ValueError("candidate kind and sample dispatch disagree")
    pre = execution.get("pre_record_events")
    if (not isinstance(pre, list) or len(pre) != 1 or
            pre[0].get("kind") != "pre_record_reset" or
            pre[0].get("payload_sha256") != digest(reset_payload()) or
            pre[0].get("success") is not True):
        raise ValueError("pre-record reset provenance is missing")
    return result, records


def _detect_control(mov: Path, pts: list[float], approx_s: float):
    # Host schedule is only a search hint. It never sets the fit or clip labels.
    from scripts.collection.align_xctest_traces import _decode_calibration_window
    frames, times = _decode_calibration_window(
        mov, command_video_s=approx_s, fps=30, reference_window_s=1.2,
        search_after_s=.8, resize_width=414, source_frame_times=pts)
    onset = detect_tap_onset(frames, times, point_xy=CONTROL_POINT,
                             command_s=approx_s, reference_window_s=1.2)
    if onset is None or not approx_s - 1.2 <= onset.onset_s <= approx_s + .8:
        raise ValueError("visible centre control was not detected in its search window")
    return onset


def _calibrate(mapped: list[dict], execution: dict, mov: Path,
               pts: list[float], sample_slot_s: float) -> tuple[dict, float]:
    controls = {item["spec"].get("role"): item for item in mapped
                if item["spec"]["kind"] == "control"}
    if set(controls) != {"start", "middle", "end"}:
        raise ValueError("start, held-out middle, and end controls are required")
    first_host = float(execution["video"]["start_call_monotonic_s"])
    detections = []
    for role in ("start", "middle", "end"):
        item = controls[role]
        approx = float(item["event"]["call_start_monotonic_s"]) - first_host
        onset = _detect_control(mov, pts, approx)
        if onset is None:
            raise ValueError(f"visible {role} control was not detected")
        submitted = item["record"]["submitted_to_ios"]
        detections.append(dict(role=role, wda_action_sequence=item["wda_action_sequence"],
                               submitted_to_ios_monotonic_s=float(submitted["monotonic_s"]),
                               submitted_to_ios_epoch_s=float(submitted["epoch_s"]),
                               onset_video_s=float(onset.onset_s),
                               detector_score=float(onset.score),
                               detector_threshold=float(onset.threshold)))
    start, middle, end = detections
    fit = fit_two_anchor_timeline(
        start["submitted_to_ios_monotonic_s"], start["onset_video_s"],
        end["submitted_to_ios_monotonic_s"], end["onset_video_s"])
    middle_residual = middle["onset_video_s"] - fit.video_time_s(
        middle["submitted_to_ios_monotonic_s"])
    middle_fraction = ((controls["middle"]["spec"]["slot_s"] -
                        controls["start"]["spec"]["slot_s"]) /
                       (controls["end"]["spec"]["slot_s"] -
                        controls["start"]["spec"]["slot_s"]))
    scheduled_middle_wda = (start["submitted_to_ios_monotonic_s"] + middle_fraction *
                            (end["submitted_to_ios_monotonic_s"] -
                             start["submitted_to_ios_monotonic_s"]))
    schedule_middle_residual = middle["submitted_to_ios_monotonic_s"] - scheduled_middle_wda
    if (abs(fit.rate - 1) > MAX_RATE_ERROR or
            abs(middle_residual) > MAX_MIDDLE_RESIDUAL_S or
            abs(schedule_middle_residual) > MAX_SCHEDULE_ERROR_S):
        raise ValueError("two-anchor rate or held-out middle residual fails calibration gate")
    middle["heldout_residual_s"] = middle_residual
    sample = next(item for item in mapped if item["spec"]["kind"] in {"sample", "no_touch"})
    if sample["record"] is None:
        fraction = (sample_slot_s - controls["start"]["spec"]["slot_s"]) / (
            controls["end"]["spec"]["slot_s"] - controls["start"]["spec"]["slot_s"])
        if not 0 < fraction < 1:
            raise ValueError("no-touch virtual onset is outside visible controls")
        virtual_wda = (start["submitted_to_ios_monotonic_s"] + fraction *
                       (end["submitted_to_ios_monotonic_s"] - start["submitted_to_ios_monotonic_s"]))
        onset_s = fit.video_time_s(virtual_wda)
        onset_source = "virtual_frozen_slot_interpolated_between_wda_controls_v1"
    else:
        onset_s = fit.video_time_s(float(sample["record"]["submitted_to_ios"]["monotonic_s"]))
        onset_source = "wda_submitted_mapped_by_visible_controls_v1"
    if not 0 < onset_s < pts[-1]:
        raise ValueError("calibrated sample onset is outside native MOV")
    return dict(method=TWO_ANCHOR_METHOD, accepted=True, rate=fit.rate,
                intercept_s=fit.intercept_s, anchor_span_s=fit.anchor_span_s,
                detections=detections, middle_heldout_residual_s=middle_residual,
                middle_schedule_residual_s=schedule_middle_residual,
                visible_onset_pts_s=onset_s, onset_source=onset_source,
                contact_timing_status="not_measured"), onset_s


def _selected_pts(pts: list[float], onset: float, mapped: list[dict]) -> list[int]:
    indices = [i for i, t in enumerate(pts) if onset - PRE_S <= t <= onset + POST_S]
    if len(indices) < MAX_FRAMES:
        raise ValueError("sample crop has fewer than 32 native frames")
    start, end = pts[indices[0]], pts[indices[-1]]
    for item in mapped:
        if item["spec"]["kind"] in {"reset", "control"}:
            # The fitted onset of a reset is unmeasured. Exclude its submitted
            # WDA instant with a wide margin rather than assuming a pixel time.
            mapped_time = item.get("mapped_video_s")
            if mapped_time is None or start - .5 <= mapped_time <= end + .5:
                raise ValueError("sample crop overlaps a control or reset")
    return [indices[round(k * (len(indices) - 1) / (MAX_FRAMES - 1))]
            for k in range(MAX_FRAMES)]


def _validate_bundle(records: list[dict], stage: Path) -> None:
    """Local fail-closed file and split checks; no Open Skate import required."""
    sessions: dict[str, str] = {}
    media: dict[str, str] = {}
    commands: dict[str, str] = {}
    cells: dict[str, str] = {}
    for record in records:
        split = record["split"]
        session = record["session_id"]
        if session in sessions and sessions[session] != split:
            raise ValueError("session leaks across export splits")
        sessions[session] = split
        capture = record["capture"]
        for path_key, hash_key in (("video_path", "sha256"),
                                   ("native_video_path", "native_sha256"),
                                   ("timing_evidence_path", "timing_evidence_sha256"),
                                   ("source_sample_path", "source_sample_sha256")):
            source = stage / capture[path_key]
            if not source.is_file() or _sha256(source) != capture[hash_key]:
                raise ValueError(f"bundle evidence changed: {path_key}")
        if any(abs((p - t) - capture["calibration"]["visible_onset_pts_s"]) > .00025
               for p, t in zip(capture["frame_pts_s"], capture["frame_times_s"])):
            raise ValueError("native frame times disagree with visible onset anchor")
        for key in ("native_sha256", "source_sample_sha256"):
            identity = capture[key]
            if identity in media and media[identity] != split:
                raise ValueError("source media leaks across export splits")
            media[identity] = split
        if split != "pilot" and record["command"]["contacts"]:
            identity = record["command"]["source_payload_sha256"]
            if identity in commands and commands[identity] != split:
                raise ValueError("active command leaks across export splits")
            commands[identity] = split
            cell = record["parameter_cell"]
            if cell in cells and cells[cell] != split:
                raise ValueError("parameter cell leaks across export splits")
            cells[cell] = split


def _encode(mov: Path, output: Path, selected: list[int]) -> None:
    expression = "+".join(f"eq(n\\,{index})" for index in selected)
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(mov), "-vf",
         f"select={expression},scale=414:-2,setpts=N/(30*TB)",
         "-fps_mode", "passthrough", "-frames:v", str(len(selected)),
         "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(output)],
        capture_output=True, text=True)
    if result.returncode != 0 or not output.is_file():
        raise ValueError(f"exact-frame compact video encode failed: {result.stderr[:200]}")
    compact_pts, _ = _probe_video(output)
    if len(compact_pts) != len(selected):
        raise ValueError("compact video frame count differs from exact native PTS selection")


def validate_no_touch_attempt_evidence(source_manifest: dict, timing_report: dict,
                                       execution: dict, planned: dict,
                                       pilot_manifest: dict | None = None) -> None:
    """Re-audit raw dispatch evidence independently of the derived no-touch row."""
    if (source_manifest.get("schema") != SEGMENT_SCHEMA or
            source_manifest.get("trial_id") != planned.get("trial", {}).get("trial_id") or
            source_manifest.get("manifest_sha256") != planned.get("manifest_sha256") or
            planned.get("trial", {}).get("candidate_kind") != "no_touch" or
            planned.get("trial", {}).get("training_admission") is not False):
        raise ValueError("no-touch source and frozen planned attempt disagree")
    if pilot_manifest is not None:
        if (pilot_manifest.get("schema") != "xr2-workshop-transfer-pilot-v1" or
                pilot_manifest.get("sha256") != digest({
                k: v for k, v in pilot_manifest.items() if k != "sha256"}) or
                pilot_manifest["sha256"] != planned["manifest_sha256"] or
                pilot_manifest.get("wda_revision") != planned.get("wda_revision") or
                [trial for trial in pilot_manifest.get("trials", [])
                 if trial.get("trial_id") == planned["trial"]["trial_id"]] != [planned["trial"]]):
            raise ValueError("planned no-touch attempt differs from sealed pilot manifest")
    frozen = {"sha256": planned["manifest_sha256"],
              "wda_revision": planned["wda_revision"]}
    mapped, records = _audit_events(frozen, planned["trial"], execution, timing_report)
    sample = [item for item in mapped if item["spec"]["kind"] == "no_touch"]
    if len(sample) != 1 or sample[0]["record"] is not None:
        raise ValueError("no-touch sample was dispatched or relabelled")
    expected = []
    for item in mapped:
        spec = item["spec"]
        if spec["kind"] == "no_touch":
            continue
        if spec["kind"] not in {"control", "reset"} or (
                spec["kind"] == "reset" and spec["payload"] != reset_payload()) or (
                spec["kind"] == "control" and spec["payload"] != _control_payload()):
            raise ValueError("no-touch attempt contains a non-control payload")
        expected.append((spec["kind"], spec.get("role"), spec["payload_sha256"],
                         item["wda_action_sequence"]))
    observed = source_manifest.get("gestures")
    if not isinstance(observed, list) or len(observed) != len(expected):
        raise ValueError("no-touch segment omitted dispatched evidence")
    for event, identity in zip(observed, expected):
        if (not isinstance(event, dict) or
                (event.get("kind"), event.get("role"), event.get("payload_sha256"),
                 event.get("wda_action_sequence")) != identity or
                event.get("calibration_control") is not (identity[0] == "control")):
            raise ValueError("no-touch segment gesture differs from WDA dispatch audit")
    observation = source_manifest.get("no_touch_observation")
    if (not isinstance(observation, dict) or observation.get("accepted") is not True or
            observation.get("sample_command_dispatched") is not False or
            observation.get("candidate_sha256") != planned["trial"]["candidate_sha256"] or
            source_manifest.get("wda_action_count") != len(records)):
        raise ValueError("no-touch observation contradicts raw execution")


def load_no_touch_attempt_evidence(source_manifest_path: Path, *, root: Path) -> tuple[dict, dict, dict, dict]:
    """Load and hash all raw evidence referenced by a derived segment record."""
    root = Path(root).resolve(strict=True)
    segment = _read(source_manifest_path)
    references = segment.get("evidence")
    if not isinstance(references, dict):
        raise ValueError("no-touch segment has no raw evidence references")
    payloads = []
    for name in ("wda-timing.json", "execution.json", "planned.json", "pilot-manifest.json"):
        ref = references.get(name)
        if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
            raise ValueError(f"no-touch segment lacks {name} evidence")
        relative = Path(ref["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("raw no-touch evidence escapes export root")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or _sha256(_source(path)) != ref["sha256"]:
            raise ValueError(f"raw no-touch evidence changed: {name}")
        payloads.append(_read(path))
    validate_no_touch_attempt_evidence(segment, *payloads)
    return segment, *payloads[:3]


def _prepare_attempt(manifest: dict, plan: dict, trial: dict, assignment: dict,
                     directory: Path, stage: Path) -> dict:
    sources = {name: _source(directory / name) for name in
               ("original.mov", "wda-timing.json", "execution.json", "planned.json", "reservation.json")}
    execution = _read(sources["execution.json"])
    planned = _read(sources["planned.json"])
    reservation = _read(sources["reservation.json"])
    if (planned.get("manifest_sha256") != manifest["sha256"] or
            planned.get("trial") != trial or
            any(planned.get(key) != manifest[key] for key in ("settings", "board", "initial_state")) or
            reservation.get("manifest_sha256") != manifest["sha256"] or
            reservation.get("trial_id") != trial["trial_id"] or
            reservation.get("candidate_sha256") != trial["candidate_sha256"]):
        raise ValueError("planned or reserved attempt differs from frozen manifest")
    mapped, _ = _audit_events(manifest, trial, execution, _read(sources["wda-timing.json"]))
    pts, native_size = _probe_video(sources["original.mov"])
    if native_size != [828, 1792] or len(pts) < 64:
        raise ValueError("attempt lacks XR2 native video and exact frame PTS")
    sample = next(item for item in mapped if item["spec"]["kind"] in {"sample", "no_touch"})
    calibration, onset = _calibrate(mapped, execution, sources["original.mov"], pts,
                                    float(sample["spec"]["slot_s"]))
    for item in mapped:
        if item["record"] is not None:
            item["mapped_video_s"] = (calibration["intercept_s"] + calibration["rate"] *
                                      float(item["record"]["submitted_to_ios"]["monotonic_s"]))
    selected = _selected_pts(pts, onset, mapped)
    selected_times = [pts[index] for index in selected]
    selected_relative = [t - onset for t in selected_times]
    session_id = f"{manifest['sha256'][:16]}:{trial['trial_id']}"
    trial_id = f"{plan['run_id']}:{trial['trial_id']}"
    sample_dir = stage / "samples" / trial["trial_id"]
    sample_dir.mkdir(parents=True)
    clip = sample_dir / "frames.mp4"
    _encode(sources["original.mov"], clip, selected)
    evidence = stage / "evidence" / trial["trial_id"]
    evidence.mkdir(parents=True)
    hashes = {name: _sha256(path) for name, path in sources.items()}
    for name, path in sources.items():
        shutil.copyfile(path, evidence / name)
        if _sha256(evidence / name) != hashes[name]:
            raise ValueError(f"copied source evidence changed: {name}")
    segment_events = []
    for item in mapped:
        spec = item["spec"]
        if spec["kind"] == "no_touch":
            continue
        if spec["kind"] == "reset" and spec["payload"] != reset_payload():
            raise ValueError("recorded reset is not the frozen known reset payload")
        segment_events.append(dict(kind=spec["kind"], role=spec.get("role"),
                                   calibration_control=spec["kind"] == "control",
                                   payload_sha256=spec["payload_sha256"],
                                   point=[.5, .5] if spec["kind"] == "control" else
                                   [207 / 414, 49 / 896] if spec["kind"] == "reset" else None,
                                   wda_action_sequence=item["wda_action_sequence"],
                                   wda_submitted_monotonic_s=float(item["record"]["submitted_to_ios"]["monotonic_s"])))
    segment = dict(schema=SEGMENT_SCHEMA, device=manifest["device"], park=manifest["park"],
                   manifest_sha256=manifest["sha256"], trial_id=trial["trial_id"],
                   gestures=segment_events, wda_action_count=len([x for x in mapped if x["record"]]),
                   no_touch_observation=None,
                   evidence={
                       **{name: dict(path=f"evidence/{trial['trial_id']}/{name}",
                                     sha256=hashes[name]) for name in
                          ("wda-timing.json", "execution.json", "planned.json")},
                       "pilot-manifest.json": dict(path="pilot-manifest.json",
                                                   sha256=_sha256(stage / "pilot-manifest.json")),
                   })
    if sample["record"] is None:
        segment["no_touch_observation"] = dict(
            accepted=True, sample_command_dispatched=False,
            method="sealed_no_dispatch_and_calibrated_schedule_v1",
            reviewer="automated_wda_bijection_v1", window_pts_s=[selected_times[0], selected_times[-1]],
            virtual_onset_pts_s=onset, candidate_sha256=trial["candidate_sha256"])
    segment_path = evidence / "segment-manifest.json"
    segment_path.write_text(json.dumps(segment, indent=2, sort_keys=True) + "\n")
    if sample["record"] is None:
        validate_no_touch_attempt_evidence(segment, _read(sources["wda-timing.json"]),
                                           execution, planned, manifest)
    segment_sha = _sha256(segment_path)
    points = []
    if sample["record"] is not None:
        candidate = next(c for c in manifest["candidates"] if c["sha256"] == trial["candidate_sha256"])
        xy = candidate["points"]
        duration = candidate["times_ms"][-1] / 1000
        points = [{"t_s": 0., "x": xy[0][0], "y": xy[0][1], "down": True},
                  {"t_s": duration, "x": xy[1][0], "y": xy[1][1], "down": True},
                  {"t_s": duration, "x": xy[1][0], "y": xy[1][1], "down": False}]
    capture = dict(video_path=f"samples/{trial['trial_id']}/frames.mp4", sha256=_sha256(clip),
                   sample_video_size=[414, 896], frame_pts_s=selected_times,
                   frame_times_s=selected_relative,
                   timing_evidence_path=f"evidence/{trial['trial_id']}/wda-timing.json",
                   timing_evidence_sha256=hashes["wda-timing.json"],
                   native_video_path=f"evidence/{trial['trial_id']}/original.mov",
                   native_sha256=hashes["original.mov"],
                   source_sample_path=f"evidence/{trial['trial_id']}/segment-manifest.json",
                   source_sample_sha256=segment_sha,
                   execution_path=f"evidence/{trial['trial_id']}/execution.json",
                   execution_sha256=hashes["execution.json"],
                   planned_path=f"evidence/{trial['trial_id']}/planned.json",
                   planned_sha256=hashes["planned.json"],
                   source_manifest_path=f"evidence/{trial['trial_id']}/segment-manifest.json",
                   source_mov_path=f"evidence/{trial['trial_id']}/original.mov",
                   source_mov_sha256=hashes["original.mov"],
                   calibration=calibration,
                   wda_submitted_monotonic_s=(None if sample["record"] is None else
                       float(sample["record"]["submitted_to_ios"]["monotonic_s"])))
    record = dict(schema=TRIAL_SCHEMA, trial_id=trial_id, run_id=plan["run_id"],
                  session_id=session_id, split=assignment["split"],
                  action_class=assignment["action_class"],
                  parameter_cell=assignment["parameter_cell"],
                  device=manifest["device"], park=manifest["park"],
                  device_logical_size=manifest["device_logical_size"], video_size=native_size,
                  settings=manifest["settings"], board=manifest["board"],
                  initial_state=manifest["initial_state"],
                  command=dict(kind="known_submitted", executor="appium_wda_w3c_actions",
                               contacts=[] if not points else
                               [{"finger_id": "finger_0", "points": points}],
                               source_payload_sha256=sample["spec"]["payload_sha256"],
                               source_candidate_sha256=trial["candidate_sha256"]),
                  capture=capture,
                  quality=dict(accepted=True, reasons=[], training_admission=False),
                  provenance=dict(trueskate_ai_sha=plan["trueskate_ai_sha"],
                                  open_skate_sha=plan["open_skate_sha"],
                                  pilot_manifest_sha256=manifest["sha256"],
                                  export_plan_sha256=plan["sha256"],
                                  source_attempt=trial["trial_id"], source_sha256=hashes,
                                  contact_timing_status="not_measured"))
    trial_path = stage / "trials" / f"{trial['trial_id']}.json"
    trial_path.parent.mkdir(parents=True, exist_ok=True)
    trial_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def convert_attempts(*, manifest_path: Path, plan_path: Path, attempts_root: Path,
                     output: Path, repo: Path, trial_ids: list[str] | None = None) -> list[dict]:
    """Convert selected frozen attempts; every selected ID must be present and valid."""
    manifest = verify_manifest(_read(manifest_path), repo=repo)
    plan = verify_export_plan(_read(plan_path), manifest)
    attempts_root = Path(attempts_root).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    ids = trial_ids if trial_ids is not None else [t["trial_id"] for t in manifest["trials"]]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= {t["trial_id"] for t in manifest["trials"]}:
        raise ValueError("selected trial IDs must be distinct frozen inventory entries")
    if ids == ["trial_01"] and (attempts_root / "trial_01" / "qualification.json").exists():
        raise ValueError("trial_01 qualification already exists")
    assignment = {r["trial_id"]: r for r in plan["trials"]}
    trials = {r["trial_id"]: r for r in manifest["trials"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".workshop-attempt-export-", dir=output.parent))
    try:
        shutil.copyfile(manifest_path, stage / "pilot-manifest.json")
        shutil.copyfile(plan_path, stage / "export-plan.json")
        records = [_prepare_attempt(manifest, plan, trials[tid], assignment[tid],
                                    attempts_root / tid, stage) for tid in ids]
        (stage / "index.json").write_text(json.dumps(dict(
            schema=TRIAL_SCHEMA, run_id=plan["run_id"],
            pilot_manifest_sha256=manifest["sha256"], export_plan_sha256=plan["sha256"],
            trials=[f"trials/{tid}.json" for tid in ids], training_admission=False),
            indent=2, sort_keys=True) + "\n")
        _validate_bundle(records, stage)
        if ids == ["trial_01"]:
            directory = attempts_root / "trial_01"
            for name, expected in records[0]["provenance"]["source_sha256"].items():
                if _sha256(_source(directory / name)) != expected:
                    raise ValueError("trial_01 source changed during qualification conversion")
        os.replace(stage, output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    if ids == ["trial_01"]:
        directory = attempts_root / "trial_01"
        evidence = records[0]["provenance"]["source_sha256"]
        qualification = dict(schema=QUALIFICATION_SCHEMA, trial_id="trial_01",
                             manifest_sha256=manifest["sha256"], source_sha256=evidence,
                             accepted=True, technical_capture=dict(
                                 native_pts_verified=True, wda_event_bijection=True,
                                 two_anchor_calibration_passed=True,
                                 middle_control_heldout_passed=True,
                                 sample_crop_excludes_resets=True), training_admission=False)
        target = directory / "qualification.json"
        if target.exists():
            raise ValueError("trial_01 qualification already exists")
        temporary = directory / ".qualification.json.tmp"
        temporary.write_text(json.dumps(qualification, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, target)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze-plan", help="Seal explicit per-trial assignments")
    freeze.add_argument("--manifest", required=True, type=Path)
    freeze.add_argument("--assignments", required=True, type=Path,
                        help="JSON object with trials list; every frozen trial exactly once")
    freeze.add_argument("--output", required=True, type=Path)
    freeze.add_argument("--run-id", required=True)
    freeze.add_argument("--open-skate-sha", required=True)
    freeze.add_argument("--trueskate-ai-sha", required=True)
    convert = commands.add_parser("convert", help="Convert retained offline attempts")
    convert.add_argument("--manifest", required=True, type=Path)
    convert.add_argument("--plan", required=True, type=Path)
    convert.add_argument("--attempts-root", required=True, type=Path)
    convert.add_argument("--output", required=True, type=Path)
    convert.add_argument("--trial-id", action="append")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    if args.command == "freeze-plan":
        manifest = verify_manifest(_read(args.manifest), repo=repo)
        assignments = _read(args.assignments).get("trials")
        plan = seal_export_plan(manifest, run_id=args.run_id,
                                open_skate_sha=args.open_skate_sha,
                                trueskate_ai_sha=args.trueskate_ai_sha,
                                assignments=assignments)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(plan, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(json.dumps(dict(output=str(args.output), trials=len(assignments),
                              plan_sha256=plan["sha256"])))
        return
    records = convert_attempts(manifest_path=args.manifest, plan_path=args.plan,
                               attempts_root=args.attempts_root, output=args.output,
                               repo=repo, trial_ids=args.trial_id)
    print(json.dumps(dict(output=str(args.output), trials=len(records),
                          training_admission=False)))


if __name__ == "__main__":
    main()
