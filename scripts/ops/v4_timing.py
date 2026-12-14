"""Attribute end-to-end elapsed time once, keeping overlapped subtask timings separate."""

from __future__ import annotations

from collections import defaultdict
import json

from v4_eta import observation, when
from v4_runtime import read, regular, require


def events(path):
    return [
        json.loads(line) for line in regular(path).read_bytes().splitlines() if line
    ]


def spans(begin, end, entries, first):
    """Partition wall time. Preserve repeated attempts and the recovery intervals."""
    start, stop = when(begin), when(end)
    require(stop >= start, "decreasing wall clock")
    current = first
    parts = []
    totals = defaultdict(float)
    for stamp, label in sorted(entries, key=lambda r: when(r[0])) + [(end, "done")]:
        cursor = when(stamp)
        if cursor < start or cursor > stop or label == current:
            continue
        seconds = (cursor - start).total_seconds()
        if seconds:
            parts.append(dict(begin=start.isoformat(), phase=current, seconds=seconds))
            totals[current] += seconds
        start = cursor
        current = label
    require(
        abs(sum(totals.values()) - (stop - when(begin)).total_seconds()) < 1e-5,
        "missing elapsed work",
    )
    return parts, {k: round(v, 3) for k, v in totals.items()}


def timeline(root):
    record = read(root / "verified.json")
    row = observation(record)
    moves = []
    failed = []
    stops = []
    for e in events(root / "runner.jsonl"):
        if e["event"] in ("phase", "resuming", "blocked"):
            name = {"resuming": "recovery", "blocked": "interrupted"}.get(
                e["event"], e["phase"]
            )
            moves.append((e["utc"], name))
        if e["event"] == "blocked":
            stops.append(e)
        if e["event"] == "joined-worker" and e["returncode"] != 0:
            failed.append(e)
    # Keep an interrupted transaction out of the next device
    # session. Its wall time and the pause both belong in the cycle total.
    stopped_calibrations = []
    stopped_recordings = []
    last_stop = when(row["started"])
    for prefix in ("calibration", "calibration-02", "guard-01", "guard-02"):
        if not (root / (prefix + ".json")).exists():
            continue
        receipt = read(root / (prefix + ".json"))
        recorded = prefix.startswith("guard-")
        group = stopped_recordings if recorded else stopped_calibrations
        prior = events(root / (prefix + "-controller.jsonl"))
        start = next(e["utc"] for e in prior if e["phase"] == "collect")
        finish = next(e["utc"] for e in prior if e["phase"] == "verify-stop")
        require(
            receipt["attempts"] == 1
            and receipt["recording_starts"] == int(recorded)
            and (not prefix.endswith("-02") or group)
            and last_stop <= when(start) < when(finish) <= when(row["released"]),
            "unproven stopped calibration or recording",
        )
        intervals, charged = spans(
            start,
            finish,
            [
                (e["utc"], e["phase"])
                for e in events(root / (prefix + "-transaction.jsonl"))
            ],
            "pre-install",
        )
        last_stop = when(finish)
        group.append(dict(receipt, partitions=intervals, phase_seconds=charged))
        for e in prior:
            moves.append(
                (
                    e["utc"],
                    "interrupted capture" if e["phase"] == "collect" else e["phase"],
                )
            )
    controller = events(root / "controller.jsonl")
    if (root / "setup.jsonl").exists():
        require(
            read(root / "setup-preserved.json")["physical_attempts"] == 0,
            "setup was not empty",
        )
        controller = events(root / "setup.jsonl") + controller
    # The last row is written once more when returning from the GUI.
    for e in controller:
        moves.append((e["utc"], e["phase"]))
    moves.append((record["collector"]["collector_released_at"], "storage preparation"))
    copies = {}
    failures = []
    for e in events(root / "storage-events.jsonl"):
        phase = e["phase"]
        if phase == "failed":
            failures.append(e)
        if phase in ("copying", "verified"):
            copies.setdefault(e["recording"], []).append(
                dict(utc=e["utc"], phase=phase)
            )
        label = {
            "started": "storage setup",
            "recordings": "recording copies",
            "sample-and-bundle": "sample and bundle",
            "failed": "storage recovery",
            "released": "storage transition",
            "inventory": "cleanup checks",
            "preflight": "reclamation",
        }.get(phase)
        if phase == "started" and e["action"] == "verify":
            label = "fresh inventory"
        if label:
            moves.append((e["utc"], label))
    parts, totals = spans(row["started"], row["released"], moves, "prepare")
    transaction = events(root / "transaction.jsonl")
    close = next(e["utc"] for e in controller if e["phase"] == "close")
    session = next(e["utc"] for e in controller if e["phase"] == "collect")
    physical, details = spans(
        session,
        close,
        [(e["utc"], e["phase"]) for e in transaction]
        + [
            (e["utc"], e["phase"])
            for e in controller
            if e["phase"] in ("verify-stop", "settle")
        ],
        "pre-install",
    )
    sample = read(root / "sample-restore.json")
    capture = read(root / "ledger.json")
    attempts = []
    for rid in record["collector"]["handoff"]["reserved_ids"]:
        path = root / "takes" / (rid + ".json")
        item = read(path) if path.is_file() else {}
        steps = sorted(item.get("events", []), key=lambda e: e["host_s"])
        if not steps and rid not in capture["recordings"]:
            continue
        began = next((r["host_s"] for r in steps if r["event"] == "start-intent"), None)
        started = next(
            (r["host_s"] for r in steps if r["event"] == "start-confirmed"), None
        )
        stopped = next(
            (r["host_s"] for r in steps if r["event"] == "display-observer-closed"),
            None,
        )
        wall = (steps[-1]["host_s"] - steps[0]["host_s"]) if steps else None
        intervals = [
            dict(
                event=a["event"],
                until=b["event"],
                seconds=round(b["host_s"] - a["host_s"], 6),
            )
            for a, b in zip(steps, steps[1:], strict=False)
        ]
        attempts.append(
            dict(
                id=rid,
                disposition=capture["recordings"].get(rid),
                events=len(steps),
                attempted=began is not None,
                confirmed=started is not None,
                observer_seconds=wall,
                confirmed_to_close_seconds=stopped - started
                if started is not None and stopped is not None
                else None,
                intervals=intervals,
                measured=item.get("measured", {}),
            )
        )
    return dict(
        **row,
        partitions=parts,
        phase_seconds=totals,
        failed_workers=failed,
        blocked=stops,
        failed_storage_attempts=failures,
        copy_events=copies,
        device_spans_until_pack=physical,
        device_seconds_until_pack=details,
        attempts=attempts,
        stopped_calibrations=stopped_calibrations,
        stopped_recordings=stopped_recordings,
        nested_sample_timing={
            k: sample[k]
            for k in (
                "restore_seconds",
                "publish_and_admission_seconds",
                "sample_timings",
            )
            if k in sample
        },
        accuracy=read(root / "accuracy.json"),
    )
