"""One playback's read-only WDA foreground connection. No commands or retries."""
from http.client import HTTPConnection
import json
import time
from urllib.parse import urlsplit

PATH = "/wda/activeAppInfo"


class ForegroundReader:
    """Reuse the connection only. Every poll obtains a new WDA response."""

    def __init__(self, phone, *, retain_times=False):
        parts = urlsplit(phone)
        if (parts.scheme != "http" or not parts.hostname or not parts.port or
                parts.username is not None or parts.password is not None or
                phone != "http://" + parts.netloc):
            raise ValueError("expected a direct WDA origin")
        self._endpoint = phone + PATH
        self._connection = HTTPConnection(parts.hostname, parts.port, timeout=2)
        self._closed = False
        self._failed = False
        self.polls = 0
        self.connections = 0
        self.completed = 0
        self.max_ms = 0
        # No allocations for timing rows during playback. Use only the existing
        # monotonic readings and keep at most 180 s / 0.5 s of requests.
        self._times = [[None, None] for _ in range(360)] if retain_times is True else None

    def read(self, url, *, timeout):
        """One GET. Refuse stale sockets, redirects and late or invalid replies."""
        if self._closed or self._failed or url != self._endpoint or timeout != 2:
            raise ValueError("invalid foreground request")
        self._failed = True
        self.polls += 1
        row = None
        if self._times is not None and self.polls <= len(self._times):
            row = self._times[self.polls - 1]
        start = time.monotonic()
        if row is not None:
            row[0] = start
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
        if row is not None:
            row[1] = end
        if elapsed > timeout:
            raise TimeoutError("foreground response exceeded poll budget")
        if not isinstance(data["value"]["bundleId"], str):
            raise ValueError("invalid foreground reply")
        self.completed += 1
        self.max_ms = max(self.max_ms, round(1000 * elapsed))
        self._failed = False
        return data

    def close(self):
        self._closed = True
        self._connection.close()

    def stats(self):
        result = dict(polls=self.polls, connections=self.connections, completed=self.completed,
                      max_completed_ms=self.max_ms)
        if self._closed and self._times is not None:
            # A request that failed before the second clock read has no end.
            result.update(poll_host_monotonic_s=self._times[:self.polls],
                          omitted_poll_times=max(0, self.polls - len(self._times)))
        return result
