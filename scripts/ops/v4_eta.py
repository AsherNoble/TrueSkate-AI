"""Estimate end-to-end V4 service time from released cycles, including failed work."""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from functools import lru_cache

from v4_handback import check_release
from v4_runtime import require

WINDOW = 8
GOAL_PER_HOUR = 147


def pace(verified, seconds):
    """Compare actual released work with a fixed rate, independent of the date."""
    require(
        type(verified) is int and verified >= 0 and 0 < seconds < float("inf"),
        "invalid archived work or service time",
    )
    budget = verified * 3600 / GOAL_PER_HOUR
    return {
        "goal_per_hour": GOAL_PER_HOUR,
        "verified": verified,
        "budget_seconds": round(budget, 3),
        "over_budget_seconds": round(seconds - budget, 3),
        "at_goal": seconds <= budget,
    }


def when(value):
    instant = datetime.fromisoformat(value)
    require(instant.tzinfo is not None, "expected an absolute clock")
    return instant


def observation(record):
    h = check_release(record["collector"], record["storage"], record["tranche"])
    clips = h["progress"]["clips"]
    trainable = sum(r["trainable_clips"] for r in h["admitted"])
    end = record["storage"]["released_at"]
    seconds = (when(end) - when(record["started"])).total_seconds()
    require(seconds > 0 and 0 < trainable <= clips, "invalid completed work")
    closed = record["collector"].get("collector_released_at")
    storage = None if not closed else (when(end) - when(closed)).total_seconds()
    require(storage is None or 0 < storage <= seconds, "inconsistent service times")
    return {
        "storage_seconds": storage,
        "tranche": record["tranche"],
        "started": record["started"],
        "released": end,
        "seconds": seconds,
        "clips": clips,
        "trainable": trainable,
        "recordings": len(h["recording_ids"]),
        "reserved": len(h["reserved_ids"]),
        "clips_per_hour": round(clips * 3600 / seconds, 2),
    }


def ratio(rows):
    return sum(seconds for seconds, clips in rows) / sum(
        clips for seconds, clips in rows
    )


@lru_cache(maxsize=32)
def rates(rows):
    """Pair whole cycle durations with their yield, including outliers and retries."""
    rng = random.Random(438)
    estimates = sorted(ratio(rng.choices(rows, k=len(rows))) for _ in range(1000))
    return ratio(rows), estimates[100], estimates[500], estimates[899]


def forecast(observed, limits, *, total, now, opened=None, deadline=None, blocked=None):
    """Price the full clip ceiling from verified releases.

    The caller advances the open-cycle start by declared stops. Historical costs
    retain their waits. The separate service rate charges actual elapsed time.
    """
    require(
        observed and all(n > 0 for n in limits),
        "need completed service times and positive limits",
    )
    instant = when(now)
    rows = tuple((row["seconds"], row["clips"]) for row in observed[-WINDOW:])
    all_rates = rates(rows)
    average = all_rates[0]
    elapsed = 0 if opened is None else (instant - when(opened)).total_seconds()
    require(elapsed >= 0 and (not elapsed or limits), "invalid active interval")
    done = sum(row["clips"] for row in observed)
    target = sum(limits)
    data = {
        "as_of": now,
        "verified": done,
        "trainable": sum(row["trainable"] for row in observed),
        "windows": len(rows),
        "observed_hours": round(sum(t for t, _ in rows) / 3600, 3),
        "clips_per_hour": round(3600 / average, 2),
        "campaign_remaining_ceiling": target,
        "remaining_to_target": max(0, total - done),
        "open_seconds": round(elapsed, 2),
        "deadline": deadline,
        "blocked": blocked,
        "campaign": None,
        "target": None,
    }
    if blocked:
        return data

    data["over_initial_estimate"] = bool(limits and limits[0] * average <= elapsed)
    first_limit = 0
    first_rates = all_rates
    if opened is not None and limits:
        # Condition only the active cycle on still being unfinished. Apply
        # the same support to the point estimate and every rate scenario.
        first_limit = limits[0]
        supported = tuple(
            (duration, clips)
            for duration, clips in rows
            if first_limit * duration / clips > elapsed
        )
        data["supporting_releases"] = len(supported)
        data["over_observed_range"] = not supported
        if not supported:
            if deadline:
                data["at_risk"] = None
            return data
        first_rates = rates(supported)

    def remaining(count):
        current = min(first_limit, count)
        mid, *estimates = [
            max(0, current * first + (count - current) * later - elapsed)
            for first, later in zip(first_rates, all_rates, strict=True)
        ]
        return {
            "seconds": round(mid, 1),
            "finish_at": (instant + timedelta(seconds=mid)).isoformat(),
            "rate_scenarios_hours": [round(n / 3600, 3) for n in estimates],
        }

    data["campaign"] = remaining(target) if target else None
    data["target"] = remaining(total - done) if total > done else None
    if deadline and target:
        data["at_risk"] = when(data["campaign"]["finish_at"]) > when(deadline)
    return data


def score(prediction, actual):
    """Preserve the prediction made before collection, even on a short closure."""
    seconds = actual["seconds"]
    expected = prediction["campaign"]["seconds"]
    return {
        "tranche": actual["tranche"],
        "expected_seconds": expected,
        "actual_seconds": seconds,
        "difference_seconds": round(seconds - expected, 3),
        "expected_ceiling": prediction["campaign_remaining_ceiling"],
        "verified": actual["clips"],
        "full_quota": actual["clips"] >= prediction["campaign_remaining_ceiling"],
        "error_fraction": round(abs(seconds - expected) / seconds, 4),
    }


@lru_cache(maxsize=32)
def service_samples(history):
    """Resample whole attempts. A failed campaign costs time and produces zero."""
    rng = random.Random(438)
    totals = []
    for _ in range(1000):
        sample = rng.choices(history, k=len(history))
        totals.append((sum(t for t, _ in sample), sum(n for _, n in sample)))
    return tuple(totals)


def service_range(history, open_seconds, remaining):
    """An open cycle contributes its actual cost once to every scenario.

    Do not discard all-failure samples or pretend they have a finite finish.
    Unbounded percentiles are null in the serialized report.
    """
    values = []
    no_yield = 0
    for spent, clips in service_samples(history):
        if clips == 0:
            no_yield += 1
            values.append(None if remaining else 0)
        else:
            values.append((spent + open_seconds) * remaining / clips / 3600)
    values.sort(key=lambda x: (x is None, x))
    return {
        "attempts": len(history),
        "samples": len(values),
        "no_release": no_yield,
        "remaining_hours": [
            round(values[i], 2) if values[i] is not None else None
            for i in (99, 499, 899)
        ],
    }


def recent_outcomes(observed, failures):
    """Show what the release-only forecast leaves out. Descriptive, never a forecast.

    Each attempt is charged from its start to storage release or terminal block.
    An attempt without that end is unresolved and contributes nothing.
    """
    history = []
    for rows, end in ((observed, "released"), (failures, "blocked")):
        for row in rows or ():
            if not row.get(end):
                continue
            require(
                row["clips"] > 0 if end == "released" else row["clips"] == 0,
                "outcome disagrees with yield",
            )
            history.append((when(row["started"]), when(row[end]), row["clips"]))
    history.sort()
    last = None
    for first, stop, _ in history:
        require(
            first < stop and (last is None or last <= first),
            "overlapping or invalid attempt",
        )
        last = stop

    def summary(attempts):
        costs = [((stop - first).total_seconds(), n) for first, stop, n in attempts]
        seconds = sum(t for t, _ in costs)
        clips = sum(n for _, n in costs)
        return {
            "attempts": len(costs),
            "released": sum(n > 0 for _, n in costs),
            "failed": sum(n == 0 for _, n in costs),
            "clips": clips,
            "seconds": round(seconds, 2),
            "failed_seconds": round(sum(t for t, n in costs if n == 0), 2),
            "clips_per_hour": round(clips * 3600 / seconds, 2) if costs else None,
        }

    streak = 0
    for _, _, clips in reversed(history):
        if clips:
            break
        streak += 1
    return {
        "window": WINDOW,
        "total": summary(history),
        "recent": summary(history[-WINDOW:]),
        "zero_yield_streak": streak,
    }


def _operator_pause(row):
    """Exclude only the reviewed gap from H02 release to H03 start."""
    if (
        row.get("tranche") == "round4h-20261213"
        and when(row["started"]) == when("2026-12-13T05:09:07.998822Z")
        and when(row["released"]) == when("2026-12-14T02:51:29.684183Z")
    ):
        return when("2026-12-14T01:23:24.609718Z") - when("2026-12-13T05:57:49.999810Z")
    return timedelta()


def service_observations(observed):
    """Copy releases for current estimates. Keep historical scoring on raw clocks."""
    rows = [dict(row) for row in observed]
    for row in rows:
        pause = _operator_pause(row)
        if pause:
            elapsed = when(row["released"]) - when(row["started"]) - pause
            row["seconds"] = elapsed.total_seconds()
            row["clips_per_hour"] = round(row["clips"] * 3600 / row["seconds"], 2)
    return rows


def pricing_history(observed, spec):
    """Keep each launch and its replay on the same service clock."""
    return service_observations(observed) if spec.get("exclude_h_pause") else observed


def effective(observed, failures, started, now, *, total, blocked=False):
    """All launched work, including archived zero-yield attempts and an open cycle.

    Count a pending cycle once, with no credit until archive handback. Time
    between different campaigns stays in the separate calendar rate.
    """
    if failures is None:
        return None
    end = when(now)
    spans = [(when(r["started"]), when(r["released"])) for r in observed]
    stops = [(when(r["started"]), when(r["blocked"])) for r in failures]
    combined = sorted(spans + stops + ([(when(started), end)] if started else []))
    last = None
    unadjusted = 0.0
    for first, stop in combined:
        require(
            (last is None or last <= first) and first <= stop <= end,
            "overlapping or invalid service clock",
        )
        unadjusted += (stop - first).total_seconds()
        last = stop
    # Check the full spans above, even inside a pause. Charge the same cost
    # to each release in the point estimate and every resampled history.
    excluded = timedelta()
    releases = []
    for (a, b), row in zip(spans, observed, strict=True):
        pause = _operator_pause(row)
        excluded += pause
        releases.append((a, (b - a - pause).total_seconds(), row["clips"]))
    service = unadjusted - excluded.total_seconds()
    count = sum(r["clips"] for r in observed)
    require(service > 0 and count > 0, "missing released history")
    history = tuple(
        (duration, clips)
        for _, duration, clips in sorted(
            releases + [(a, (b - a).total_seconds(), 0) for a, b in stops]
        )
    )
    open_seconds = (end - when(started)).total_seconds() if started else 0
    remaining = max(0, total - count)
    return {
        "pace": pace(count, service),
        "remaining_hours_at_goal": round(remaining / GOAL_PER_HOUR, 2),
        "variability": None
        if blocked
        else service_range(history, open_seconds, remaining),
        "failed_attempts": len(stops),
        "failed_seconds": round(
            sum((stop - first).total_seconds() for first, stop in stops), 2
        ),
        "unadjusted_service_hours": round(unadjusted / 3600, 3),
        "excluded_pause_seconds": excluded.total_seconds(),
        "service_hours": round(service / 3600, 3),
        "released_per_hour": round(count * 3600 / service, 2),
        "remaining_hours_at_rate": None
        if blocked
        else round(remaining * service / count / 3600, 2),
    }
