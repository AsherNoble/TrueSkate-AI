"""Idle WDA comparison for an already verified, exclusively leased diagnostic build.

The owner checks signing, device identity and idle state before and after this
sample. Call on the main thread. No launch, session, activation or input here.
"""
import json
import math
import time
from urllib.request import Request

from v4_foreground_check import MAX_SPAN, POLL_COUNT, bounded
from v4_runtime import require
from v4_service_check import GAME
from wda_foreground import PATH, PLAYBACK_POLL_S, V4PollTiming


def _distinct(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate identity response field")
    return result


def _read(timing, origin, short):
    """Return just a game match and phone durations. Never retain app metadata."""
    if short:
        # Same fresh socket, headers, single peek and no redirects as the A read.
        req = Request(origin + "/wda/activeAppIdentity", headers={"Content-Type": "application/json"})
        with timing._opener.open(req, timeout=PLAYBACK_POLL_S) as reply:
            body = reply.read()
            timing._mark(2)
        result = json.loads(body, object_pairs_hook=_distinct)
    else:
        # A is always first. The normal client validates this exact direct origin.
        result = timing.request(origin + PATH, timeout=PLAYBACK_POLL_S)
    require(result["sessionId"] is None, "foreign WDA session")
    value = result["value"]
    if value["bundleId"] != GAME:
        return False, None
    if not short:
        return True, None
    require(
        set(value) == {"schema_version", "bundleId", "resolve_s", "bundle_id_s"}
        and type(value["schema_version"]) is int and value["schema_version"] == 1,
        "unknown foreground timing schema",
    )
    durations = [value["resolve_s"], value["bundle_id_s"]]
    require(
        all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in durations),
        "invalid phone timing",
    )
    return True, durations


def compare(url, guard, *, request_limit=POLL_COUNT):
    """Alternate info, identity, identity, info. Stop on the first failure."""
    require(type(request_limit) is int and 0 < request_limit <= POLL_COUNT, "invalid request budget")
    timing = V4PollTiming()
    started = time.monotonic()
    stop = "sample-limit"
    methods, phone_times = [], []
    for index in range(request_limit):
        guard()
        if time.monotonic() - started + .5 + PLAYBACK_POLL_S >= MAX_SPAN:
            stop = "time-limit"
            break
        time.sleep(.5)
        guard()
        begin = time.monotonic()
        if begin - started + PLAYBACK_POLL_S >= MAX_SPAN:
            stop = "time-limit"
            break
        short = index % 4 in (1, 2)
        methods.append("identity" if short else "foreground")
        phone_times.append(None)
        timing.begin(begin)
        try:
            with bounded(PLAYBACK_POLL_S):
                game, durations = _read(timing, url, short)
                end = time.monotonic()
        except Exception as exc:
            stop = ("timeout" if isinstance(getattr(exc, "reason", exc), TimeoutError)
                    else "read-failed")
            break
        elapsed = end - begin
        timing.received(end)
        if elapsed >= PLAYBACK_POLL_S:
            stop = "timeout"
            break
        if not game:
            stop = "foreground-changed-or-unexpected"
            break
        if not math.isfinite(elapsed) or elapsed < 0 or (durations and sum(durations) > elapsed):
            stop = "invalid-timing"
            break
        phone_times[-1] = durations
        timing.complete(elapsed)
    return dict(
        timing.stats(), methods=methods, identity_phone_s=phone_times,
        elapsed_s=round(time.monotonic() - started, 6), stop=stop,
        game=timing.completed > 0 and timing.completed == timing.polls,
        request_limit=request_limit, complete=timing.completed == request_limit,
    )
