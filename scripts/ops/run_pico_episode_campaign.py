#!/usr/bin/env python3
"""Bounded, resumable XR2 recording and variable-length episode admission."""
import argparse
import fcntl
import json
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
    return [json.loads(line) for line in path.read_text().splitlines()]


def run(args):
    root = args.out
    bundle = root / "bundle"
    for name in ("frames", "labels"):
        (bundle / name).mkdir(parents=True, exist_ok=True)
    ledger = root / "ledger.json"
    state = json.loads(ledger.read_text()) if ledger.exists() else dict(
        deadline=time.time() + 8*3600, batches=[], recordings=[], processed={}, dense=True, dense_seen=False)
    save(ledger, state)
    remaining = EPISODE_QUOTA.copy()
    for entry in state["recordings"]:
        for _, length in entry["episodes"]:
            remaining[length] -= 1

    while any(remaining.values()):
        attempts = start_failures = passing = 0
        for name in state["batches"]:
            batch = root / name
            rows = events(batch / "events.jsonl")
            if not rows or rows[-1]["event"] != "finished":
                raise RuntimeError(f"Interrupted collector {name}; verify recorder and counters before resuming")
            final = rows[-1]
            attempts += final["segments"]
            start_failures += final["start_failures"]
            if any(row["event"] in ("leftover", "delete-failed") for row in rows):
                raise RuntimeError(f"Recorder cleanup requires recovery in {name}")
            if final["failed_sessions"] >= args.failed_sessions:
                raise RuntimeError(f"Collector exhausted session recovery in {name}")
            for segment in passed(batch):
                passing += 1
                key = f"{name}/{segment.stem}"
                if key in state["processed"] or not any(remaining.values()):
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
                    entry = episode_entry(label, bundle, remaining)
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

        if not any(remaining.values()):
            break
        if passing >= 20 and state["dense"] and not state["dense_seen"]:
            state["dense"] = False
            save(ledger, state)
        elif passing >= 40 and any(remaining[k] == EPISODE_QUOTA[k] for k in remaining):
            raise RuntimeError(f"No admitted episodes at a required length after dense fallback: {remaining}")
        minutes = min(30, (state["deadline"] - time.time()) / 60)
        if attempts >= 440 or start_failures >= 3 or minutes < 2:
            raise RuntimeError(f"Collection limit reached with quota remaining: {remaining}")

        name = f"batch-{len(state['batches']):04d}"
        command = [sys.executable, str(ROOT / "scripts/ops/collect_pico_gestures.py"),
                   "--out", str(root / name), "--port", args.port, "--tunnel-python", args.tunnel_python,
                   "--minutes", str(minutes), "--max-attempts", str(min(20, 440-attempts)),
                   "--start-failure-budget", str(3-start_failures), "--seed", str(len(state["batches"])),
                   "--max-sessions", str(args.failed_sessions), "--single-finger", "--isolated-cleanup",
                   "--pause-file", str(root / "PAUSE")]
        if state["dense"]:
            command.append("--dense-waypoints")
        if args.phone_ip:
            command.extend(("--phone-ip", args.phone_ip))
        state["batches"].append(name)
        save(ledger, state)
        subprocess.run(command, check=False)

    if {entry["split"] for entry in state["recordings"]} != set(SPLITS):
        raise RuntimeError("Every split must contain admitted episodes")
    save(bundle / "bundle.json", dict(kind=KIND, version=VERSION, image_width=128, image_height=288,
                                     stride=1, recordings=state["recordings"], remaining=remaining))
    validate_bundle(bundle)
    print(json.dumps(dict(bundle=str(bundle), remaining=remaining)), flush=True)
    if args.train_run:
        job = root / "modal-job.json"
        if job.exists():
            return
        upload_path = root / "modal-upload.json"
        if upload_path.exists():
            upload = json.loads(upload_path.read_text())
        else:
            upload = upload_pico(bundle)
            save(upload_path, upload)
        launch_intent = root / "modal-launch-intent.json"
        if launch_intent.exists():
            raise RuntimeError("Previous launch outcome unknown; reconcile Modal before retrying")
        save(launch_intent, dict(run=args.train_run, bundle_hash=upload["bundle_hash"]))
        subprocess.run([sys.executable, str(ROOT / "scripts/model1/train_trick_modal.py"), "train",
                        "--pico", "--bundle-hash", upload["bundle_hash"], "--run", args.train_run,
                        "--approved-budget-usd", "20", "--max-seconds", "43200", "--epochs", "60",
                        "--batch-size", "1", "--test-after", "--job-file", str(job)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--port", required=True)
    parser.add_argument("--tunnel-python", required=True)
    parser.add_argument("--phone-ip")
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
