#!/usr/bin/env python3
"""Bounded, resumable XR2 recording and variable-length episode admission."""
import argparse
import fcntl
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from align_pico_motion import align
from label_pico_recordings import passed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/model1"))
from build_pico_bundle import EPISODE_QUOTA, episode_entry
from train_trick_modal import upload_pico
from trueskate_ai.model1.pico_clips import KIND, SPLITS, VERSION, read_labels, source_labels, validate_bundle


def save(path, value):
    temporary = path.with_suffix(".new")
    with temporary.open("w") as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def events(path):
    if not path.exists():
        return []
    # A killed collector can leave a partial final write. A started batch without
    # its final counter is refused below, including the unknown start-failure count.
    lines = path.read_bytes().splitlines(keepends=True)
    return [json.loads(line) for i, line in enumerate(lines)
            if line.endswith(b"\n") or i != len(lines) - 1]


def reconcile_interrupted(root, name, rows, args, state):
    """Recover only the last persisted start. Never issue a start from recovery."""
    from record_pico_kickflips import phone_session, http
    from xctest_attachment_paths import attachment_uuid
    batch = root / name
    intents = [row["name"] for row in rows if row["event"] == "start-intent"]
    failures = {row["name"] for row in rows if row["event"] == "start-failure"}
    attempts = {row["name"] for row in rows if row["event"] in ("segment", "start-intent")}
    if not intents and attempts:
        raise RuntimeError("legacy interrupted attempt has no persisted recorder intent")
    last = intents[-1] if intents else None
    receipt = next((r for r in rows if r["event"] == "start-confirmed" and r["name"] == last), {})
    with phone_session(batch, args.tunnel_python, args.phone_ip, lambda *a, **kw: None) as (ready, phone, _):
        def helper(script, *command):
            return json.loads(subprocess.check_output([args.tunnel_python, str(ROOT / "scripts/ops" / script),
                              "--rsd", ready["address"], str(ready["rsd_port"]), *command], timeout=320))
        active = http(phone + "/wda/video")["value"]
        identifier = receipt.get("uuid")
        if active is not None:
            if not last or not attachment_uuid(active["uuid"]) or identifier not in (None, active["uuid"]):
                raise RuntimeError("active recorder does not match interrupted attempt")
            identifier = active["uuid"]
        if last and not receipt:
            failures.add(last)
        saved = state.setdefault("interrupted", {}).setdefault(name, {})
        identifier = identifier or saved.get("uuid")
        if identifier:
            saved.update(attempt=last, uuid=identifier)
            save(root / "ledger.json", state)
        if active:
            http(phone + "/wda/video/stop", {})
        if http(phone + "/wda/video")["value"] is not None:
            raise RuntimeError("recorder still active after reconciliation")
        listing = helper("delete_phone_recordings.py")
        if identifier and identifier.upper() in listing["remaining_uuids"]:
            movie = batch / (last + ".mp4")
            # A killed pull can leave a partial file. Export anew to a temporary file.
            import tempfile
            with tempfile.TemporaryDirectory(dir=batch) as folder:
                copy = Path(folder) / "recording.mp4"
                result = helper("pull_phone_file.py", "--path", "Attachments/" + identifier, "--output", str(copy))
                if not copy.stat().st_size or copy.stat().st_size != result["bytes"]:
                    raise ValueError("incomplete recovered recording")
                if movie.exists() and movie.stat().st_size == copy.stat().st_size and movie.read_bytes() != copy.read_bytes():
                    raise ValueError("recovered bytes disagree with saved movie")
                copy.replace(movie)
            listing = helper("delete_phone_recordings.py", "--uuid", identifier, "--saved-file")
        if listing["remaining_uuids"]:
            raise RuntimeError("unresolved recorder attachments")
        if last and identifier:
            meta = batch / (last + ".json")
            movie = batch / (last + ".mp4")
            if not meta.is_file() or not movie.is_file():
                saved["outcome"] = "incomplete capture"
            elif not any(r["event"] == "segment" and r["name"] == last for r in rows):
                capture = json.loads(meta.read_text())
                if capture["recording"]["uuid"] != identifier or capture["player"]["status"] != "passed":
                    raise ValueError("saved recording metadata does not match recovered attempt")
                from trueskate_ai.collection.native_video import native_frames
                pts = [t for t, _ in native_frames(movie)]
                duration = pts[-1] - pts[0]
                if duration >= 50 and len(pts) >= .95 * 60 * duration:
                    saved["recovered_segment"] = last
            # The exact target is absent in a complete listing and the recorder is idle.
            if any(r["event"] in ("delete-failed", "leftover") and r.get("name") == last for r in rows):
                state.setdefault("repairs", {})[name + "/" + last] = dict(
                    batch=name, attempt=last, uuid=identifier, verified_absent=True)
        final = dict(segments=max(len(attempts), max((int(n.split("-")[-1]) for n in attempts), default=0)), start_failures=len(failures),
                     failed_sessions=sum(r["event"] == "session-stopped" for r in rows))
        saved["final"] = final
        save(root / "ledger.json", state)
        return final


def record_repair(root, state, batch, name, uuid, verification):
    """Commit only a verified repair for the exact captured attempt. Safe to repeat."""
    rows = events(root / batch / "events.jsonl")
    segment_rows = [r for r in rows if r.get("name") == name and r["event"] == "segment"
                    and r.get("recording", {}).get("uuid") == uuid]
    exports = [r["pull"]["bytes"] for r in segment_rows if r.get("pull")]
    exports += [r["bytes"] for r in rows if r["event"] == "recovered-export"
                and r.get("name") == name and r.get("uuid") == uuid]
    if len(segment_rows) != 1 or not exports or not any(r.get("name") == name and r["event"] in
                                     ("leftover", "delete-failed") for r in rows):
        raise ValueError("repair does not identify a failed cleanup for this capture")
    from xctest_attachment_paths import DIRECTORIES
    if (verification.get("locations") != list(DIRECTORIES) or
            verification.get("remaining_uuids") != [] or verification.get("after") != 0):
        raise ValueError("recorder attachment verification incomplete")
    movie = root / batch / (name + ".mp4")
    if set(exports) != {movie.stat().st_size} or movie.stat().st_size == 0:
        raise ValueError("export does not match the recorded byte count")
    entry = dict(batch=batch, attempt=name, uuid=uuid, movie_sha256=hashlib.sha256(movie.read_bytes()).hexdigest())
    key = batch + "/" + name
    repairs = state.setdefault("repairs", {})
    if key in repairs and repairs[key] != entry:
        raise ValueError("conflicting recorder repair")
    repairs[key] = entry
    save(root / "ledger.json", state)


def run(args):
    root = args.out
    bundle = root / "bundle"
    for name in ("frames", "labels"):
        (bundle / name).mkdir(parents=True, exist_ok=True)
    ledger = root / "ledger.json"
    state = json.loads(ledger.read_text()) if ledger.exists() else dict(
        deadline=time.time() + 8*3600, batches=[], recordings=[], processed={}, dense=True, dense_seen=False)
    save(ledger, state)
    if args.repair:
        batch, name, uuid = args.repair
        if batch not in state["batches"] or Path(name).name != name:
            raise ValueError("unknown repair attempt")
        from record_pico_kickflips import phone_session, http
        with phone_session(root, args.tunnel_python, args.phone_ip, lambda *a, **kw: None) as (ready, phone, _):
            if http(phone + "/wda/video")["value"] is not None:
                raise RuntimeError("recorder still active")
            raw = subprocess.check_output([args.tunnel_python, str(ROOT / "scripts/ops/delete_phone_recordings.py"),
                                           "--rsd", ready["address"], str(ready["rsd_port"])])
            record_repair(root, state, batch, name, uuid, json.loads(raw))
    remaining = EPISODE_QUOTA.copy()
    for entry in state["recordings"]:
        for _, length in entry["episodes"]:
            remaining[length] -= 1

    while any(remaining.values()):
        attempts = start_failures = passing = 0
        for name in state["batches"]:
            batch = root / name
            rows = events(batch / "events.jsonl")
            if rows and rows[-1]["event"] == "finished" and not any(r["event"] == "start-unresolved" for r in rows):
                final = rows[-1]
            else:
                final = state.get("interrupted", {}).get(name, {}).get("final")
                if not final:
                    if args.replay_only:
                        raise RuntimeError("interrupted collector needs live recorder reconciliation")
                    final = reconcile_interrupted(root, name, rows, args, state)
            attempts += final["segments"]
            start_failures += final["start_failures"]
            if any(row["event"] in ("leftover", "delete-failed") and
                   f"{name}/{row['name']}" not in state.get("repairs", {}) for row in rows):
                raise RuntimeError(f"Recorder cleanup requires recovery in {name}")
            if final["failed_sessions"] >= args.failed_sessions:
                raise RuntimeError(f"Collector exhausted session recovery in {name}")
            segments = set(passed(batch)) if (batch / "events.jsonl").exists() else set()
            recovered = state.get("interrupted", {}).get(name, {}).get("recovered_segment")
            if recovered:
                segments.add(batch / (recovered + ".json"))
            for segment in sorted(segments):
                passing += 1
                key = f"{name}/{segment.stem}"
                if key in state["processed"] or not any(remaining.values()):
                    continue
                proof = json.loads(segment.read_text()).get("park_evidence") or {}
                shot = segment.parent / (segment.stem + "-before.png")
                anchor = proof.get("session", {})
                anchor_path = segment.parent / Path(anchor.get("screenshot", "")).name
                if (proof.get("park") != "Workshop" or anchor.get("park") != "Workshop" or
                        not anchor_path.is_file() or hashlib.sha256(anchor_path.read_bytes()).hexdigest() != anchor.get("screenshot_sha256") or
                        not shot.is_file() or
                        hashlib.sha256(shot.read_bytes()).hexdigest() != proof.get("screenshot_sha256")):
                    state["processed"][key] = 0
                    state.setdefault("rejections", {})[key] = "unknown Workshop provenance"
                    save(ledger, state)
                    continue
                parent = root / "diagnostics" / name / segment.stem
                parent.mkdir(parents=True, exist_ok=True)
                diagnostics = Path(tempfile.mkdtemp(prefix="attempt-", dir=parent)) / "alignment"
                accepted = align(segment, diagnostics, -23.2e-6, "auto")
                entry = None
                if accepted:
                    label_root = root / "labels" / name
                    label_root.mkdir(parents=True, exist_ok=True)
                    label = label_root / f"{segment.stem}.labels.npz"
                    label.write_bytes((diagnostics / "labels.npz").read_bytes())
                    video = label_root / f"{segment.stem}.mp4"
                    if not video.exists():
                        video.symlink_to(segment.with_suffix(".mp4"))
                    report = {}
                    quotas = dict.fromkeys(remaining, 1) if name == state.get("smoke_batch") else remaining
                    entry = episode_entry(label, bundle, quotas, report=report)
                    save(diagnostics / "yield.json", report)
                if entry:
                    gestures = json.loads(segment.read_text())["gestures"]
                    _, video_times, _, _ = read_labels(label)
                    _, evidence = source_labels(label)
                    mapping = evidence["mapping"]
                    from trueskate_ai.collection.pico_trajectory import reconstruct
                    knots, _, _, _ = reconstruct(json.loads(segment.read_text()))
                    for gesture in gestures:
                        if not gesture.get("dense_waypoint"):
                            continue
                        down, up = knots[gesture["down_tick"]], knots[gesture["up_tick"]]
                        for region in mapping["regions"]:
                            if region["board_start_s"] <= down < up <= region["board_end_s"]:
                                start_s = down * (1 + mapping["drift"]) + region["offset_s"]
                                end_s = up * (1 + mapping["drift"]) + region["offset_s"]
                                if any(video_times[start] <= start_s < end_s <= video_times[start+length-1]
                                       for start, length in entry["episodes"]):
                                    state["dense_seen"] = True
                    state["recordings"].append(entry)
                    for _, length in entry["episodes"]:
                        remaining[length] -= 1
                state["processed"][key] = len(entry["episodes"]) if entry else 0
                save(ledger, state)
                print(json.dumps(dict(recording=key, accepted=state["processed"][key], remaining=remaining)),
                      flush=True)

        if args.replay_only:
            return
        smoke = state.get("smoke_batch")
        if smoke and not state.get("smoke_passed"):
            lengths = {length for entry in state["recordings"] if entry["recording"].startswith(smoke + "/")
                       for _, length in entry["episodes"]}
            if lengths != set(EPISODE_QUOTA):
                raise RuntimeError(f"single-recording smoke yielded {sorted(lengths)}; diagnose before another capture")
            save(bundle / "bundle.json", dict(kind=KIND, version=VERSION, image_width=128, image_height=288,
                                              stride=1, recordings=state["recordings"], remaining=remaining))
            validate_bundle(bundle)
            state["smoke_passed"] = True
            save(ledger, state)
        if not any(remaining.values()):
            break
        if passing >= 20 and state["dense"] and not state["dense_seen"]:
            state["dense"] = False
            save(ledger, state)
        elif passing >= 40 and any(remaining[k] == EPISODE_QUOTA[k] for k in remaining):
            raise RuntimeError(f"No admitted episodes at a required length after dense fallback: {remaining}")
        if args.repair and not state.get("repair_window_restored"):
            # Restore only the unused portion of the original eight-hour window.
            stopped = events(root / args.repair[0] / "events.jsonl")[-1]
            if stopped["event"] != "finished":
                raise ValueError("missing stop time for repaired campaign")
            remaining_seconds = max(0, min(8 * 3600, state["deadline"] - stopped["unix_s"]))
            state["repair_window_restored"] = dict(original_deadline=state["deadline"], unused_s=remaining_seconds)
            state["deadline"] = time.time() + remaining_seconds
            save(ledger, state)
        minutes = min(30, (state["deadline"] - time.time()) / 60)
        if attempts >= 440 or start_failures >= 3 or minutes < 2:
            raise RuntimeError(f"Collection limit reached with quota remaining: {remaining}")

        name = f"batch-{len(state['batches']):04d}"
        if not state.get("smoke_passed"):
            state["smoke_batch"] = name
        command = [sys.executable, str(ROOT / "scripts/ops/collect_pico_gestures.py"),
                   "--out", str(root / name), "--port", args.port, "--tunnel-python", args.tunnel_python,
                   "--minutes", str(minutes), "--max-attempts", str(min(20 if state.get("smoke_passed") else 1, 440-attempts)),
                   "--start-failure-budget", str(3-start_failures), "--seed", str(attempts), "--workshop-reference", str(args.workshop_reference),
                   "--max-sessions", str(args.failed_sessions), "--single-finger", "--isolated-cleanup",
                   "--pause-file", str(root / "PAUSE")]
        if state["dense"]:
            command.append("--dense-waypoints")
        if args.phone_ip:
            command.extend(("--phone-ip", args.phone_ip))
        state["batches"].append(name)
        save(ledger, state)
        result = subprocess.run(command, check=False)
        if result.returncode and not events(root / name / "events.jsonl"):
            raise RuntimeError(f"collector exited before initializing {name}, status {result.returncode}")

    if {entry["split"] for entry in state["recordings"]} != set(SPLITS):
        raise RuntimeError("Every split must contain admitted episodes")
    save(bundle / "bundle.json", dict(kind=KIND, version=VERSION, image_width=128, image_height=288,
                                     stride=1, recordings=state["recordings"], remaining=remaining))
    validate_bundle(bundle)
    print(json.dumps(dict(bundle=str(bundle), remaining=remaining)), flush=True)
    if args.train_run:
        from pico_campaign_training import ModalCampaign, handoff
        from train_trick_modal import check_campaign_disk
        check_campaign_disk(bundle)
        upload_path = root / "modal-upload.json"
        if not upload_path.exists():
            save(upload_path, upload_pico(bundle))
        upload = json.loads(upload_path.read_text())
        if upload["bundle_hash"] != hashlib.sha256((bundle / "bundle.json").read_bytes()).hexdigest():
            raise ValueError("uploaded bundle identity changed")
        client = ModalCampaign(root, args.train_run, upload["bundle_hash"])
        while not handoff(root, client, args.train_run, upload["bundle_hash"]):
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--port", required=True)
    parser.add_argument("--tunnel-python", required=True)
    parser.add_argument("--phone-ip")
    parser.add_argument("--workshop-reference", required=True, type=Path)
    parser.add_argument("--repair", nargs=3, metavar=("BATCH", "ATTEMPT", "UUID"))
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--train-run")
    parser.add_argument("--failed-sessions", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (Path.home() / ".trueskate-pico-collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
