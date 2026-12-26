"""Historical service scenarios for partial closures and their observed accuracy.

A ceiling is not a promise. Price the remaining clip target separately from
the time to the next releases, which can contain fewer clips than requested.
"""

from __future__ import annotations

import json
import random
from datetime import timedelta
from functools import lru_cache
from itertools import product
from math import ceil
from statistics import median

from v4_eta import WINDOW, forecast, observation, pricing_history, when
from v4_runtime import read, regular, require


def quantiles(values):
    ordered = sorted(values)
    return (
        ordered[ceil(0.1 * len(ordered)) - 1],
        median(ordered),
        ordered[ceil(0.9 * len(ordered)) - 1],
    )


def _capped_seconds(seconds, clips, limit, fixed):
    """Keep any fixed archive interval paired with its own collector time."""
    if limit >= clips:
        return seconds
    return fixed + (seconds - fixed) * (limit / clips)


@lru_cache(maxsize=32)
def paths(history, limits, storage=(), closed_clips=None, *, fixed=()):
    """Pair yield and elapsed cost. Scale down only if a smaller limit binds."""
    charges = fixed or (0,) * len(history)
    choices = []
    for n in limits:
        choices.append(
            tuple(
                (_capped_seconds(s, c, n, archive), min(n, c))
                for (s, c), archive in zip(history, charges, strict=True)
            )
        )
    if storage:
        choices[0] = tuple((seconds, closed_clips) for seconds in storage)
    if len(history) ** len(limits) <= 8192:
        return tuple(product(*choices))
    rng = random.Random(438)
    return tuple(tuple(rng.choice(batch) for batch in choices) for _ in range(4096))


def projection(
    observed,
    limits,
    *,
    now,
    opened=None,
    deadline=None,
    stopped=0,
    blocked=False,
    closed_clips=None,
    fixed_storage=False,
):
    """Use observed cycle variation, including repairs, uploads and serial cleanup.

    An open incident suspends any ETA. A recognized delay in the current cycle
    consumes the wall budget, never brings the remaining work closer to done.
    """
    if blocked or not limits:
        return None
    recent = observed[-WINDOW:]
    sample = tuple((row["seconds"], row["clips"]) for row in recent)
    require(
        sample
        and all(s > 0 and c > 0 for s, c in sample)
        and all(n > 0 for n in limits),
        "invalid service observations",
    )
    at = when(now)
    elapsed = 0 if not opened else (at - when(opened)).total_seconds()
    require(0 <= stopped <= elapsed, "invalid stopped interval")
    age = elapsed - stopped
    fixed = ()
    if fixed_storage:
        # Older handbacks may lack a separate storage clock. In that case
        # retain the original proportional estimate for that observation.
        fixed = tuple(row.get("storage_seconds") or 0 for row in recent)
        require(
            all(0 <= s <= r["seconds"] for s, r in zip(fixed, recent, strict=True)),
            "invalid observed archive duration",
        )
    storage = ()
    if closed_clips is not None:
        require(0 < closed_clips <= limits[0], "wrong partial closure")
        # After collector release the forecast only needs measured archive
        # intervals. Keep the whole interval even for a small handback.
        storage = tuple(
            r["storage_seconds"] for r in recent if r.get("storage_seconds")
        )
        require(storage, "no prior observed archive durations")
    combinations = paths(sample, tuple(limits), storage, closed_clips, fixed=fixed)
    basis = "since collector release" if storage else "since cycle start"
    # Discard first-cycle durations already contradicted by elapsed service.
    valid = [p for p in combinations if p[0][0] > age]
    if not valid:
        return {
            "basis": basis,
            "observations": len(storage or sample),
            "scenarios": 0,
            "over_observed_range": True,
            "service_seconds": round(age, 2),
            "stopped_seconds": round(stopped, 2),
            "finish_at": None,
            "seconds": None,
            "clips": None,
        }
    totals = [sum(s for s, _ in path) - age for path in valid]
    counts = [sum(c for _, c in path) for path in valid]
    bands = quantiles(totals)
    return {
        "basis": basis,
        "observations": len(storage or sample),
        "scenarios": len(valid),
        "over_observed_range": False,
        "service_seconds": round(age, 2),
        "stopped_seconds": round(stopped, 2),
        "seconds": [round(t, 2) for t in bands],
        "clips": list(quantiles(counts)),
        "finish_at": [(at + timedelta(seconds=t)).isoformat() for t in bands],
        "exceeding_deadline": sum(
            t > (when(deadline) - at).total_seconds() for t in totals
        )
        if deadline
        else None,
    }


def launch_estimate(spec, history, started, deadline):
    """Price only the original history before the first booking, once per launch."""
    from build_v4_tranche import TARGET

    history = pricing_history(history, spec)
    limits = [cycle["limit"] for cycle in spec["cycles"]]
    return {
        "run": spec["run"],
        "started": started,
        "deadline": deadline,
        "archive": projection(
            history,
            limits,
            now=started,
            deadline=deadline,
            fixed_storage=bool(spec.get("fixed_storage", False)),
        ),
        "ceiling": forecast(
            history, limits, total=TARGET, now=started, deadline=deadline
        )["campaign"],
    }


def pauses(path, tranche, opened, now):
    """Count each incident's overlap with this clock, including across handback."""
    if not opened or not path.exists():
        return 0
    first, end = when(opened), when(now)
    active = None
    stopped = timedelta()
    for raw in regular(path).read_bytes().splitlines():
        row = json.loads(raw)
        if row["tranche"] != tranche or row["event"] not in ("blocked", "resuming"):
            continue
        stamp = when(row["utc"])
        if stamp > end:
            continue
        if row["event"] == "blocked" and active is None:
            active = stamp
        elif row["event"] == "resuming" and active is not None:
            require(stamp >= active, "reversed recovery clock")
            if stamp > first:
                stopped += stamp - max(first, active)
            active = None
    if active is not None:
        stopped += end - max(first, active)
    return stopped.total_seconds()


def accuracy(plan, row):
    if not plan or not plan["seconds"]:
        return None
    low, point, high = plan["seconds"]
    return {
        "seconds": plan["seconds"],
        "actual_seconds": row["seconds"],
        "within": low <= row["seconds"] <= high,
        "absolute_error_seconds": round(abs(point - row["seconds"]), 2),
        "clips": plan["clips"],
        "actual_clips": row["clips"],
    }


def live(rows, limits, cycle, opened, now, deadline, incident, *, fixed_storage=False):
    events = cycle.directory.parent / "events.jsonl"
    stopped = pauses(events, cycle.slug, opened, now)
    # The long-run rate model is a quota scenario. Do not subtract downtime
    # from the work left to do. The handback clock can use the actual yield.
    offset = (when(opened) + timedelta(seconds=stopped)).isoformat() if opened else None
    handback = cycle.directory / "collector-result.json"
    closed = None
    if (
        opened
        and not incident
        and handback.is_file()
        and any(r.get("storage_seconds") for r in rows[-WINDOW:])
    ):
        result = read(handback)
        if result.get("collector_released_at"):
            from v4_handback import closed_result

            closed = closed_result(result)["progress"]["clips"]
            opened = result["collector_released_at"]
            stopped = pauses(events, cycle.slug, opened, now)
    return offset, projection(
        rows,
        limits,
        now=now,
        opened=opened,
        deadline=deadline,
        blocked=incident,
        stopped=stopped,
        closed_clips=closed,
        fixed_storage=fixed_storage,
    )


def calendar(observed, now):
    """Also expose gaps when a series of bounded campaigns is not continuous."""
    elapsed = (when(now) - when(observed[0]["started"])).total_seconds()
    service = sum(r["seconds"] for r in observed)
    if elapsed < service - 0.01:
        return None
    return {
        "hours": round(elapsed / 3600, 3),
        "released_per_hour": round(
            sum(r["clips"] for r in observed) * 3600 / elapsed, 2
        ),
        "hours_outside_closed_cycles": round((elapsed - service) / 3600, 3),
    }


def replay(records, pool, total):
    """Use only earlier verified completions to estimate each subsequent tranche."""
    observed = []
    comparisons = []
    for record in records:
        row = observation(record)
        if observed:
            tag = row["tranche"].split("-")[0]
            start = read(pool / (tag + "-started.json"))
            cap = start["target"]
            fixed_storage = start.get("fixed_storage", False)
            require(
                start["token"] == row["started"]
                and row["clips"] <= cap
                and type(fixed_storage) is bool
                and start.get("exclude_h_pause", True) is True,
                "unbound original target",
            )
            history = pricing_history(observed, start)
            guess = projection(
                history, [cap], now=row["started"], fixed_storage=fixed_storage
            )
            rate = forecast(history, [cap], total=total, now=row["started"])[
                "campaign"
            ]
            lo, _, hi = rate["rate_scenarios_hours"]
            dur = row["seconds"]
            comparisons.append(
                {
                    "tranche": row["tranche"],
                    "prior": len(observed),
                    "limit": cap,
                    "full_expected_seconds": rate["seconds"],
                    "full_within": lo <= dur / 3600 <= hi,
                    "full_absolute_error_seconds": round(abs(rate["seconds"] - dur), 2),
                    "closure": accuracy(guess, row),
                }
            )
        observed.append(row)
    require(comparisons, "need two completed cycles to test a forecast")
    return {
        "observations": observed,
        "calendar": calendar(observed, observed[-1]["released"]),
        "comparisons": comparisons,
        "cycles": len(comparisons),
        "within_rate": sum(c["full_within"] for c in comparisons),
        "within_closure": sum(c["closure"]["within"] for c in comparisons),
        "rate_median_absolute_error_h": round(
            median(c["full_absolute_error_seconds"] for c in comparisons) / 3600, 3
        ),
        "closure_median_absolute_error_h": round(
            median(c["closure"]["absolute_error_seconds"] for c in comparisons) / 3600,
            3,
        ),
    }
