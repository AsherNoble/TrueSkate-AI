"""Optional motion guard for the separately authorized WDA identity comparison.

The collector supplies its verified XR2 origin, current session and ordinary
playback deadline. It still checks the exact game and latches every stop.
"""
from ipaddress import IPv4Address
import json
import math
import time
from urllib.parse import urlsplit
from urllib.request import HTTPHandler, ProxyHandler, Request, build_opener
from uuid import UUID

from wda_foreground import PATH, PLAYBACK_POLL_S, V4PollTiming

IDENTITY_PATH = "/wda/activeAppIdentity"


def _distinct(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate foreground field")
    return result


def _parse(body, session, elapsed):
    result = json.loads(body.decode("utf-8"), object_pairs_hook=_distinct)
    if (not isinstance(result, dict) or set(result) != {"value", "sessionId"}
            or result["sessionId"] != session):
        raise ValueError("unverified foreground session")
    value = result["value"]
    if (not isinstance(value, dict)
            or set(value) != {"bundleId", "schema_version", "resolve_s", "bundle_id_s"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or not isinstance(value["bundleId"], str) or not value["bundleId"].strip()):
        raise ValueError("invalid foreground identity")
    durations = [value["resolve_s"], value["bundle_id_s"]]
    if (not math.isfinite(elapsed) or elapsed < 0
            or any(type(t) not in (int, float) or not 0 <= t <= elapsed for t in durations)
            or sum(durations) > elapsed):
        raise ValueError("invalid foreground timing")
    return value["bundleId"], durations


class IdentityTiming(V4PollTiming):
    """One fresh identity GET for each armed poll. No retry or route fallback."""

    def __init__(self, deadline, session):
        if (deadline is None or not isinstance(session, str) or len(session) != 36
                or str(UUID(session)) != session.lower() or UUID(session).int == 0):
            raise ValueError("expected a playback deadline and owned WDA session")
        super().__init__(deadline)
        self._session = session
        self._origin = None
        self._issued = 0
        self._phone_times = [None] * len(self._times)
        # Retain the original handler's socket peek, NoReplyTimeout, deadline
        # check after connect and rejection of redirects. Never use a proxy.
        handler, = (h for h in self._opener.handlers if isinstance(h, HTTPHandler))
        self._opener = build_opener(ProxyHandler({}), handler)

    def request(self, url, *, timeout):
        origin = f"http://{IPv4Address(urlsplit(url).hostname)}:8100"
        if (url != origin + PATH or timeout != PLAYBACK_POLL_S
                or self._origin not in (None, origin) or self.polls != self._issued + 1):
            raise ValueError("invalid foreground request")
        self._origin = origin
        self._issued = self.polls
        req = Request(origin + IDENTITY_PATH, headers={"Content-Type": "application/json"})
        start = time.monotonic()
        with self._opener.open(req, timeout=timeout) as reply:
            body = reply.read()
            self._mark(2)
        app, durations = _parse(body, self._session, time.monotonic() - start)
        if self.polls <= len(self._phone_times):
            self._phone_times[self.polls - 1] = durations
        return {"value": {"bundleId": app}}

    def stats(self, *, include_times=True):
        result = super().stats(include_times=include_times)
        if include_times:
            result["identity_phone_s"] = self._phone_times[:self.polls]
        return result
