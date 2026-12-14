"""Attribute end-to-end elapsed time once, keeping overlapped subtask timings separate."""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import pairwise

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
            parts.append(
                {"begin": start.isoformat(), "phase": current, "seconds": seconds}
            )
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
                {"utc": e["utc"], "phase": phase}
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
            {
                "event": a["event"],
                "until": b["event"],
                "seconds": round(b["host_s"] - a["host_s"], 6),
            }
            for a, b in pairwise(steps)
        ]
        attempts.append(
            {
                "id": rid,
                "disposition": capture["recordings"].get(rid),
                "events": len(steps),
                "attempted": began is not None,
                "confirmed": started is not None,
                "observer_seconds": wall,
                "confirmed_to_close_seconds": stopped - started
                if started is not None and stopped is not None
                else None,
                "intervals": intervals,
                "measured": item.get("measured", {}),
            }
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


def campaign_performance(spec, folders):
    """Score the launch estimate from the pre-launch history at the last storage release.

    Keep a short closure and its true yield together. No subsequent cycle, live
    progress, calendar gap before launch or simulated sample can enter the estimate.
    """
    from build_v4_tranche import TARGET
    from v4_eta import forecast, pace, pricing_history, score
    from v4_projection import accuracy, launch_estimate, projection

    require(len(folders) == len(spec["cycles"]) > 0, "need every independent handback")
    initial = read(folders[0] / "started.json")
    require(
        initial["run"] == spec["run"] and initial["commit"] == spec["commit"],
        "different launch",
    )
    started, deadline = initial["started"], initial["deadline"]
    limits = [x["limit"] for x in spec["cycles"]]
    history = list(map(observation, spec["prior"]))
    launch = launch_estimate(spec, history, started, deadline)
    require(initial.get("launch", launch) == launch, "original launch estimate changed")
    estimate, quota = launch["archive"], launch["ceiling"]
    previous = when(started)
    reserved = {
        r for failure in spec.get("failures", []) for r in failure["reserved_ids"]
    }
    reserved.update(
        r for row in spec["prior"] for r in row["collector"]["handoff"]["reserved_ids"]
    )
    released = []
    phases = defaultdict(float)
    for folder, cycle in zip(folders, spec["cycles"], strict=True):
        item = read(folder / "verified.json")
        row = observation(item)
        gate = read(folder / "independent-cloud-verification.json")
        spent = item["collector"]["handoff"]["reserved_ids"]
        require(
            read(folder / "started.json") == initial
            and row["tranche"] == cycle["tranche"]
            and row["clips"] <= cycle["limit"]
            and when(row["started"]) >= previous
            and not reserved.intersection(spent)
            and gate["bundle_index_sha256"] == item["storage"]["bundle_index_sha256"],
            "wrong timing, overlapping IDs or unverified Drive archive",
        )
        reserved.update(spent)
        timings = timeline(folder)
        require(timings == read(folder / "timing.json"), "timing record changed")
        early = read(folder / "projection.json")
        priced = pricing_history(history, spec)
        planned = projection(
            priced,
            [cycle["limit"]],
            now=row["started"],
            deadline=deadline,
            fixed_storage=spec.get("fixed_storage", False),
        )
        prepared = forecast(
            priced,
            [cycle["limit"]],
            total=TARGET,
            now=row["started"],
            deadline=deadline,
        )
        actual = score(prepared, row)
        actual.update(
            closure=accuracy(planned, row), reconstructed=early["reconstructed"]
        )
        require(
            early["estimate"] == planned
            and read(folder / "estimate.json") == prepared
            and timings["accuracy"] == actual,
            "forecast changed after launch",
        )
        phases["launch and transitions"] += (
            when(row["started"]) - previous
        ).total_seconds()
        for span in timings["partitions"]:
            phases[span["phase"]] += span["seconds"]
        previous = when(row["released"])
        released.append(
            {
                "tranche": row["tranche"],
                "clips": row["clips"],
                "recordings": row["recordings"],
                "trainable": row["trainable"],
                "reserved": row["reserved"],
                "recording_intents": sum(a["attempted"] for a in timings["attempts"]),
                "recordings_started": sum(a["confirmed"] for a in timings["attempts"]),
                "interrupted_recordings": len(timings["stopped_recordings"]),
                "interrupted_calibrations": len(timings["stopped_calibrations"]),
                "blocked": len(timings["blocked"]),
                "failed_storage_attempts": len(timings["failed_storage_attempts"]),
                "seconds": row["seconds"],
                "storage_seconds": row["storage_seconds"],
                "score": actual,
            }
        )
        history.append(row)
    seconds = (previous - when(started)).total_seconds()
    require(abs(sum(phases.values()) - seconds) < 1e-4, "incomplete campaign wall time")
    clips = sum(x["clips"] for x in released)
    return {
        "launch": launch,
        "launch_recorded_by_runner": "launch" in initial,
        "cycles": released,
        "released": previous.isoformat(),
        "seconds": seconds,
        "verified": clips,
        "pace": pace(clips, seconds),
        "shortfall": sum(limits) - clips,
        "trainable": sum(x["trainable"] for x in released),
        "before_deadline": previous <= when(deadline),
        "clips_per_hour": round(clips * 3600 / seconds, 2),
        "phase_seconds": {k: round(v, 3) for k, v in phases.items()},
        "closure": accuracy(estimate, {"seconds": seconds, "clips": clips}),
        "quota_difference_seconds": round(seconds - quota["seconds"], 2),
    }


def closed_history(pool, rig_evidence):
    """Summarize the laptop's last reconciled state without contacting the rig."""
    from build_v4_tranche import TARGET
    from v4_eta import effective, recent_outcomes
    from v4_exclusions import exclusions, from_pool
    from v4_names import TRANCHES
    from v4_prepare import previous
    from v4_projection import calendar, replay
    from v4_schedule import history

    suffix = "-storage-handback.json"
    tags = {p.name.removesuffix(suffix) for p in pool.glob("round4*" + suffix)}
    count = len(tags)
    require(
        0 < count < len(TRANCHES) and tags == set(TRANCHES[:count]),
        "incomplete or nonconsecutive archive receipts",
    )
    records = previous(pool, TRANCHES[count])
    _, reserved = history(records, rig_evidence)
    failures = from_pool(pool)
    excluded = exclusions(failures, reserved)
    rows = list(map(observation, records))
    require(
        all(when(a["released"]) <= when(b["started"]) for a, b in pairwise(rows)),
        "release history is out of order",
    )
    through = max([rows[-1]["released"], *(f["blocked"] for f in failures)], key=when)
    outcomes = recent_outcomes(rows, failures)
    check = replay(records, pool, TARGET) if count > 1 else None
    return {
        "as_of": through,
        "last_archive": rows[-1]["tranche"],
        "verified": outcomes["total"]["clips"],
        "remaining": max(0, TARGET - outcomes["total"]["clips"]),
        "recordings": sum(r["recordings"] for r in rows),
        "withheld_reservations": len(excluded),
        "outcomes": outcomes,
        "service": effective(rows, failures, None, through, total=TARGET),
        "calendar": calendar(rows, through),
        "backtest": (
            None if check is None else {
                k: v for k, v in check.items()
                if k not in ("comparisons", "observations", "calendar")
            }
        ),
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=closed_history.__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--rig-evidence", type=Path, required=True,
                        help="Expected rig path in the receipts, checked as text only")
    args = parser.parse_args()
    print(json.dumps(closed_history(args.pool, args.rig_evidence), indent=2))
