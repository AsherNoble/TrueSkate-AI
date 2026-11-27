"""Single-request loopback HTTP transport for live WDA gestures."""
import asyncio
import json
import math
from urllib.parse import urlsplit


_PATH = "/wda/perform_trick_gestures"
_HEADER_LIMIT = 64 * 1024
_RESPONSE_LIMIT = 1024 * 1024
_READ_CHUNK = 64 * 1024


def _loopback_endpoint(base):
    try:
        url = urlsplit(base)
        port = url.port
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("WDA base must be an http://127.0.0.1:<port> URL") from exc
    if (url.scheme != "http" or url.hostname != "127.0.0.1" or port is None or
            url.username is not None or url.password is not None or
            url.path not in ("", "/") or url.query or url.fragment):
        raise ValueError("WDA base must be an http://127.0.0.1:<port> URL")
    return port


async def _line(reader, label):
    try:
        value = await reader.readline()
    except (asyncio.LimitOverrunError, ValueError) as exc:
        raise RuntimeError(f"WDA response {label} line exceeds the header limit") from exc
    if not value.endswith(b"\r\n"):
        raise RuntimeError(f"incomplete WDA response {label} line")
    return value[:-2]


async def _headers(reader, *, label):
    values = {}
    size = 0
    while True:
        line = await _line(reader, label)
        size += len(line) + 2
        if size > _HEADER_LIMIT:
            raise RuntimeError(f"WDA response {label} headers exceed the limit")
        if not line:
            return values
        if line[:1] in (b" ", b"\t") or b":" not in line:
            raise RuntimeError(f"malformed WDA response {label} header")
        name, value = line.split(b":", 1)
        try:
            key = name.decode("ascii").strip().lower()
            text = value.decode("iso-8859-1").strip()
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"malformed WDA response {label} header encoding") from exc
        if not key:
            raise RuntimeError(f"malformed WDA response {label} header")
        values.setdefault(key, []).append(text)


async def _chunked_body(reader):
    body = bytearray()
    trailer_size = 0
    while True:
        line = await _line(reader, "chunk-size")
        size_token = line.split(b";", 1)[0].strip()
        try:
            if not size_token or any(byte not in b"0123456789abcdefABCDEF" for byte in size_token):
                raise ValueError("invalid chunk size")
            size = int(size_token, 16)
        except ValueError as exc:
            raise RuntimeError("malformed WDA chunked response") from exc
        if size == 0:
            while True:
                trailer = await _line(reader, "trailer")
                trailer_size += len(trailer) + 2
                if trailer_size > _HEADER_LIMIT:
                    raise RuntimeError("WDA response trailers exceed the limit")
                if not trailer:
                    return bytes(body)
                if trailer[:1] in (b" ", b"\t") or b":" not in trailer:
                    raise RuntimeError("malformed WDA response trailer")
        if len(body) + size > _RESPONSE_LIMIT:
            raise RuntimeError("WDA response body exceeds the 1 MiB limit")
        try:
            chunk = await reader.readexactly(size)
            ending = await reader.readexactly(2)
        except asyncio.IncompleteReadError as exc:
            raise RuntimeError("incomplete WDA chunked response") from exc
        if ending != b"\r\n":
            raise RuntimeError("malformed WDA chunk terminator")
        body.extend(chunk)


async def _response(reader):
    status_line = await _line(reader, "status")
    try:
        version, status_text, _reason = status_line.decode("iso-8859-1").split(" ", 2)
        status = int(status_text)
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError("malformed WDA HTTP status line") from exc
    if version not in ("HTTP/1.0", "HTTP/1.1") or not 100 <= status <= 599:
        raise RuntimeError("unsupported WDA HTTP status line")

    headers = await _headers(reader, label="response")
    transfer_values = headers.get("transfer-encoding", [])
    transfer_tokens = [token.strip().lower() for value in transfer_values for token in value.split(",")]
    if transfer_tokens:
        if transfer_tokens != ["chunked"]:
            raise RuntimeError("unsupported WDA response transfer encoding")
        body = await _chunked_body(reader)
    else:
        lengths = [part.strip() for value in headers.get("content-length", []) for part in value.split(",")]
        if lengths:
            if (any(not value.isdecimal() for value in lengths) or
                    len(set(lengths)) != 1):
                raise RuntimeError("invalid WDA response Content-Length")
            size = int(lengths[0])
            if size > _RESPONSE_LIMIT:
                raise RuntimeError("WDA response body exceeds the 1 MiB limit")
            try:
                body = await reader.readexactly(size)
            except asyncio.IncompleteReadError as exc:
                raise RuntimeError("incomplete WDA response body") from exc
        else:
            body = bytearray()
            while True:
                chunk = await reader.read(min(_READ_CHUNK, _RESPONSE_LIMIT + 1 - len(body)))
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > _RESPONSE_LIMIT:
                    raise RuntimeError("WDA response body exceeds the 1 MiB limit")
            body = bytes(body)
    return status, body


async def _exchange(port, body, method="POST", path=_PATH):
    writer = None
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=_HEADER_LIMIT)
        request = (f"{method} {path} HTTP/1.1\r\n"
                   f"Host: 127.0.0.1:{port}\r\n"
                   "Content-Type: application/json\r\n"
                   f"Content-Length: {len(body)}\r\n"
                   "Connection: close\r\n\r\n").encode("ascii") + body
        writer.write(request)
        await writer.drain()
        return await _response(reader)
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass


def _json_request(base, body, timeout, *, method="POST", path=_PATH):
    """One bounded loopback HTTP exchange; no retries."""
    port = _loopback_endpoint(base)
    if isinstance(timeout, bool):
        raise ValueError("positive finite total timeout required")
    try:
        timeout = float(timeout)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("positive finite total timeout required") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("positive finite total timeout required")
    try:
        status, response_body = asyncio.run(asyncio.wait_for(_exchange(port, body, method, path), timeout=timeout))
    except asyncio.TimeoutError as exc:
        raise TimeoutError(f"direct WDA request exceeded total timeout of {timeout:g}s") from exc
    if not 200 <= status < 300:
        raise RuntimeError(f"direct WDA request failed with HTTP {status}")
    try:
        response = json.loads(response_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("direct WDA response was not valid UTF-8 JSON") from exc
    if not isinstance(response, dict):
        raise RuntimeError("direct WDA response JSON must be an object")
    return response


def direct_submit(base, payload, timeout):
    """Send one WDA gesture POST with one total connect/write/read deadline."""
    return _json_request(base,json.dumps(payload).encode('utf-8'),timeout)


def direct_get(base,path,timeout=.5):
    """Bound session status checks so they cannot consume calibration reserves."""
    if not isinstance(path,str) or not path.startswith('/') or not path.isascii() or any(ord(c)<=32 for c in path) or len(path)>512:
        raise ValueError('safe absolute HTTP path required')
    return _json_request(base,b'',timeout,method='GET',path=path)
