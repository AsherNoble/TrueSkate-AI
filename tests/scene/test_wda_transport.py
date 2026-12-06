from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time

import pytest

from trueskate_ai.policy.scene.wda_transport import direct_submit


@pytest.fixture
def wda_server():
    state = {"mode": "content-length", "requests": [], "disconnect": threading.Event()}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def _body(self):
            size = int(self.headers["Content-Length"])
            body = self.rfile.read(size)
            state["requests"].append({
                "method": self.command,
                "path": self.path,
                "headers": dict(self.headers.items()),
                "body": body,
            })

        def _fixed_response(self, status, body, *, headers=()):
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _observe_disconnect(self):
            try:
                self.connection.settimeout(1.)
                if self.rfile.read(1) == b"":
                    state["disconnect"].set()
            except (OSError, socket.timeout):
                state["disconnect"].set()

        def do_POST(self):
            self._body()
            mode = state["mode"]
            if mode == "content-length":
                self._fixed_response(200, b'{"value":{"ok":true}}')
            elif mode == "http-error":
                self._fixed_response(503, b'{"error":"unavailable"}')
            elif mode == "invalid-json":
                self._fixed_response(200, b"not-json")
            elif mode == "non-object-json":
                self._fixed_response(200, b"[1,2,3]")
            elif mode == "chunked":
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in (b'{"value":', b'"chunked"}'):
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\nX-Test: trailer\r\n\r\n")
                self.wfile.flush()
            elif mode == "eof":
                self.send_response(200)
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b'{"value":"eof"}')
                self.wfile.flush()
            elif mode == "delayed-headers":
                time.sleep(.4)
                try:
                    self._fixed_response(200, b'{"value":true}')
                except OSError:
                    pass
                self._observe_disconnect()
            elif mode == "drip-body":
                body = b'{"value":true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for byte in body:
                        self.wfile.write(bytes((byte,)))
                        self.wfile.flush()
                        time.sleep(.04)
                except OSError:
                    pass
                self._observe_disconnect()
            else:
                raise AssertionError(f"unknown test mode: {mode}")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state["base"] = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1.)


def test_direct_submit_sends_one_exact_wda_post_and_reads_content_length(wda_server):
    payload = {"actions": [{"type": "pointer", "id": "finger-1", "points": [[.25, .75, 10]]}]}

    response = direct_submit(wda_server["base"], payload, timeout=1.)

    assert response == {"value": {"ok": True}}
    assert len(wda_server["requests"]) == 1
    request = wda_server["requests"][0]
    assert request["method"] == "POST"
    assert request["path"] == "/wda/perform_trick_gestures"
    assert json.loads(request["body"]) == payload
    assert request["headers"]["Content-Type"] == "application/json"
    assert request["headers"]["Connection"] == "close"
    assert int(request["headers"]["Content-Length"]) == len(request["body"])


@pytest.mark.parametrize(("mode", "expected"), [
    ("chunked", {"value": "chunked"}),
    ("eof", {"value": "eof"}),
])
def test_direct_submit_reads_chunked_and_eof_delimited_responses(wda_server, mode, expected):
    wda_server["mode"] = mode

    assert direct_submit(wda_server["base"], {"gesture": 1}, timeout=1.) == expected
    assert len(wda_server["requests"]) == 1


@pytest.mark.parametrize(("mode", "match"), [
    ("http-error", "HTTP 503"),
    ("invalid-json", "valid UTF-8 JSON"),
    ("non-object-json", "must be an object"),
])
def test_direct_submit_rejects_http_and_json_errors(wda_server, mode, match):
    wda_server["mode"] = mode

    with pytest.raises(RuntimeError, match=match):
        direct_submit(wda_server["base"], {"gesture": 1}, timeout=1.)
    assert len(wda_server["requests"]) == 1


@pytest.mark.parametrize("mode", ["delayed-headers", "drip-body"])
def test_direct_submit_total_timeout_covers_response_and_closes_connection(wda_server, mode):
    wda_server["mode"] = mode
    started = time.perf_counter()

    with pytest.raises(TimeoutError, match="total timeout"):
        direct_submit(wda_server["base"], {"gesture": 1}, timeout=.15)

    elapsed = time.perf_counter() - started
    assert .10 <= elapsed < .35
    assert len(wda_server["requests"]) == 1
    assert wda_server["disconnect"].wait(timeout=1.)


@pytest.mark.parametrize("base", [
    "https://127.0.0.1:8100",
    "http://localhost:8100",
    "http://127.0.0.2:8100",
    "http://127.0.0.1:8100/path",
])
def test_direct_submit_only_accepts_loopback_http_root(base):
    with pytest.raises(ValueError, match="http://127.0.0.1"):
        direct_submit(base, {}, timeout=1.)


def test_session_status_get_is_bounded_and_uses_no_body():
    from trueskate_ai.policy.scene.wda_transport import direct_get
    from http.server import BaseHTTPRequestHandler
    class GetHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            state.append((self.command,self.path))
            body=b'{"value":true}'
            self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def log_message(self,*a):pass
    state=[];server=ThreadingHTTPServer(('127.0.0.1',0),GetHandler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        base=f'http://127.0.0.1:{server.server_address[1]}'
        assert direct_get(base,'/wda/activeAppInfo',1)=={'value':True}
        assert state==[('GET','/wda/activeAppInfo')]
        with pytest.raises(ValueError):direct_get(base,'/status\r\nInjected: x',1)
    finally:server.shutdown();server.server_close();thread.join(timeout=1)
