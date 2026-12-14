"""One playback's read-only foreground polls. No commands or retries."""
from http.client import HTTPConnection
import json
import socket
from socket import MSG_PEEK
import struct
import sys
import threading
import time
from urllib.parse import urlsplit
from urllib.request import HTTPHandler, Request, build_opener

PATH = "/wda/activeAppInfo"
PLAYBACK_POLL_S = 2


class PlaybackDeadline:
    """One sleeping watchdog per V4 playback. Never block the serial loop on HTTP."""

    def __init__(self, done, unsafe, clock=time.monotonic):
        self._done, self._unsafe, self._clock = done, unsafe, clock
        self._changed = threading.Condition()
        self._until = self._reason = None
        self._expired = self._sealed = False
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def start(self):
        self._thread.start()

    def begin(self, start):
        with self._changed:
            if self._done.is_set() or self._expired:
                raise RuntimeError("foreground guard retired")
            self._until = start + PLAYBACK_POLL_S
            self._changed.notify()

    def _expire_if_due(self):
        if self._until is not None and self._clock() >= self._until:
            self._until = None
            self._expired = True
            self._unsafe.set()

    def _watch(self):
        with self._changed:
            while not self._done.is_set() and not self._reason:
                self._expire_if_due()
                if self._expired:
                    return
                self._changed.wait(None if self._until is None else self._until - self._clock())

    def check_connected(self):
        # A connection may have taken the whole budget, or the player disarmed.
        with self._changed:
            self._expire_if_due()
            if self._until is None:
                raise RuntimeError("foreground guard retired before GET")

    def finish(self, reason):
        """A late reader can explain a latched stop but never undo or repeat it."""
        with self._changed:
            if self._sealed or (self._done.is_set() and not self._expired):
                return True
            # If the guard owns the lock at expiry the watchdog cannot wake
            # first. Charge that boundary before clearing the deadline.
            self._expire_if_due()
            self._until = None
            self._reason = reason
            self._changed.notify()
            if reason and not self._expired:
                self._unsafe.set()
            return self._expired or bool(reason)

    def stop(self):
        # Retire under the same lock as expiry before switching to the helper.
        with self._changed:
            self._expire_if_due()
            self._until = None
            self._done.set()
            self._changed.notify()

    def result(self, reader_joined):
        with self._changed:
            if not self._done.is_set():
                raise RuntimeError("foreground guard still active")
            if not self._sealed and self._expired and (not reader_joined or not self._reason):
                self._reason = "guard-read-failed"
            self._sealed = True
        # stop() has already retired the deadline under the same lock. Waiting
        # for the sleeping thread to exit is cleanup only, never a safety gate.
        self._thread.join(timeout=.25)
        return self._reason


class NoReplyTimeout(TimeoutError):
    """Only a connect timeout or a socket timeout before the first response byte."""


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


def _tcp_counters(sock):
    """One local snapshot of this fresh connection, without reading or sending any data.

    Send buffer bytes (including in-flight), unacked segments, TX retransmitted
    bytes, RX bytes, TX retransmitted packets. Never substitute one unit for another.
    Missing socket options and short structures are handled by the caller.
    """
    if sys.platform == "darwin":
        # <netinet/tcp.h> tcp_connection_info, through tcpi_txretransmitpackets.
        raw = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_CONNECTION_INFO, 112)
        fields = struct.unpack("=4B13I7Q", raw)
        return [fields[11], None, fields[19], fields[21], fields[23]]
    if sys.platform == "linux":
        # <linux/tcp.h> tcp_info prefix through tcpi_bytes_retrans. On older
        # kernels the prefix may be shorter. Do not reinterpret a partial row.
        raw = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 216)
        unacked, packets, received, retransmitted = struct.unpack("=24xI72xI24xQ72xQ", raw)
        return [None, unacked, retransmitted, received, packets]
    return None


class V4PollTiming(PollTiming):
    """Time ordinary urllib GETs without sharing a socket or installing a global opener."""

    def __init__(self, deadline=None):
        super().__init__()
        self._deadline = deadline
        self._http_steps = [[None, None, None] for _ in self._times]
        self._socket_steps = [[None, None] for _ in self._times]
        self._counters = [None] * len(self._times)
        mark = self._mark
        socket_step = self._socket_step

        class Connection(HTTPConnection):
            def connect(self):
                try:
                    super().connect()
                except TimeoutError as exc:
                    raise NoReplyTimeout from exc
                mark(0)
                if deadline is not None:
                    deadline.check_connected()

            def getresponse(self):
                # readline() can time out after silently consuming partial headers.
                # Peek once on this socket without consuming bytes or sending a GET.
                socket_step(0)  # urllib has finished sending the request
                seen = False
                try:
                    if not self.sock.recv(1, MSG_PEEK):
                        raise ValueError("empty foreground response")
                    seen = True
                except TimeoutError as exc:
                    raise NoReplyTimeout from exc
                finally:
                    socket_step(1 if seen else None, self.sock)
                return super().getresponse()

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

    def begin(self, start):
        if self._deadline is not None:
            self._deadline.begin(start)
        super().begin(start)

    def _mark(self, stage):
        # These timestamps are diagnostic only. The guard times and adjudicates
        # the whole response independently, including JSON decoding.
        try:
            if 0 < self.polls <= len(self._http_steps):
                self._http_steps[self.polls - 1][stage] = time.monotonic()
        except Exception:
            pass

    def _socket_step(self, stage, sock=None):
        # No extra read, timer, retry, or file activity. Keep even a partial
        # first byte distinct from a proven silent timeout. Diagnostics never
        # classify the reply or affect the independent playback deadline.
        try:
            i = self.polls - 1
            if not 0 <= i < len(self._socket_steps):
                return
            if stage is not None:
                self._socket_steps[i][stage] = time.monotonic()
            if sock is not None:
                self._counters[i] = _tcp_counters(sock)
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
            result["poll_socket_host_monotonic_s"] = self._socket_steps[:self.polls]
            result["poll_tcp_counters"] = self._counters[:self.polls]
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
