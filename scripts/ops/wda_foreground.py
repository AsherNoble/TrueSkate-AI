"""One playback's read-only foreground polls. No commands or retries."""
from http.client import HTTPConnection
import json
import time
from urllib.parse import urlsplit
from urllib.request import HTTPHandler, Request, build_opener

PATH = "/wda/activeAppInfo"
PLAYBACK_POLL_S = 2


class PollTiming:
    """Only the guard thread writes. Publish once, after playback and thread exit."""

    def __init__(self, *, retain_times=True):
        self.polls = 0
        self.completed = 0
        self.max_ms = 0
        # Preallocate at most 180 s / 0.5 s of requests, including incomplete reads.
        self._times = [[None, None] for _ in range(360)] if retain_times else None

    def begin(self, start):
        self.polls += 1
        if self._times is not None and self.polls <= len(self._times):
            self._times[self.polls - 1][0] = start

    def received(self, end):
        if self._times is not None and self.polls <= len(self._times):
            self._times[self.polls - 1][1] = end

    def complete(self, elapsed):
        self.completed += 1
        self.max_ms = max(self.max_ms, round(1000 * elapsed))

    def stats(self, *, include_times=True):
        result = dict(polls=self.polls, completed=self.completed, max_completed_ms=self.max_ms)
        if include_times and self._times is not None:
            result.update(poll_host_monotonic_s=self._times[:self.polls],
                          omitted_poll_times=max(0, self.polls - len(self._times)))
        return result


class V4PollTiming(PollTiming):
    """Time ordinary urllib GETs without sharing a socket or installing a global opener."""

    def __init__(self):
        super().__init__()
        self._http_steps = [[None, None, None] for _ in self._times]
        mark = self._mark

        class Connection(HTTPConnection):
            def connect(self):
                super().connect()
                mark(0)

        class Handler(HTTPHandler):
            def http_open(self, req):
                # do_open keeps urllib's headers, per-operation timeout and Connection: close.
                reply = self.do_open(Connection, req)
                mark(1)
                # Refuse redirects here, before urllib can issue another request.
                if reply.status != 200:
                    reply.close()
                    raise ValueError("unexpected foreground response")
                return reply

        self._opener = build_opener(Handler)

    def _mark(self, stage):
        # These timestamps are diagnostic only. The guard times and adjudicates
        # the whole response independently, including JSON decoding.
        try:
            if 0 < self.polls <= len(self._http_steps):
                self._http_steps[self.polls - 1][stage] = time.monotonic()
        except Exception:
            pass

    def request(self, url, *, timeout):
        parts = urlsplit(url)
        if (timeout != PLAYBACK_POLL_S or parts.scheme != "http" or not parts.hostname
                or not parts.port or parts.username is not None or parts.password is not None
                or url != "http://" + parts.netloc + PATH):
            raise ValueError("invalid foreground request")
        req = Request(url, headers={"Content-Type": "application/json"})
        with self._opener.open(req, timeout=timeout) as reply:
            body = reply.read()
            self._mark(2)
            return json.loads(body)

    def stats(self, *, include_times=True):
        result = super().stats(include_times=include_times)
        if include_times:
            result["poll_http_host_monotonic_s"] = self._http_steps[:self.polls]
        return result


class ForegroundReader(PollTiming):
    """Reuse the connection only. Every poll obtains a new WDA response."""

    def __init__(self, phone, *, retain_times=False):
        parts = urlsplit(phone)
        if (parts.scheme != "http" or not parts.hostname or not parts.port or
                parts.username is not None or parts.password is not None or
                phone != "http://" + parts.netloc):
            raise ValueError("expected a direct WDA origin")
        super().__init__(retain_times=retain_times is True)
        self._endpoint = phone + PATH
        self._connection = HTTPConnection(parts.hostname, parts.port, timeout=PLAYBACK_POLL_S)
        self._closed = False
        self._failed = False
        self.connections = 0

    def read(self, url, *, timeout):
        """One GET. Refuse stale sockets, redirects and late or invalid replies."""
        if self._closed or self._failed or url != self._endpoint or timeout != PLAYBACK_POLL_S:
            raise ValueError("invalid foreground request")
        self._failed = True
        start = time.monotonic()
        self.begin(start)
        conn = self._connection
        if conn.sock is None:
            self.connections += 1
        conn.request("GET", PATH, headers={
            "Content-Type": "application/json",
            "Cache-Control": "no-store, no-cache",
        })
        with conn.getresponse() as reply:
            if reply.status != 200:
                raise ValueError("unexpected foreground response")
            data = json.loads(reply.read())
        end = time.monotonic()
        elapsed = end - start
        self.received(end)
        if elapsed > timeout:
            raise TimeoutError("foreground response exceeded poll budget")
        if not isinstance(data["value"]["bundleId"], str):
            raise ValueError("invalid foreground reply")
        self.complete(elapsed)
        self._failed = False
        return data

    def close(self):
        self._closed = True
        self._connection.close()

    def stats(self):
        return dict(super().stats(include_times=self._closed), connections=self.connections)
