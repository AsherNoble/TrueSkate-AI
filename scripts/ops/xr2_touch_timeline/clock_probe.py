"""Record timestamp exchanges with the foreground touch helper, on the rig Mac's clock."""
import argparse
import json
import math
import secrets
import socket
import time
from pathlib import Path


def sample(sock, run_id, token, seq):
    nonce = secrets.token_hex(12)
    request = dict(v=1, run=run_id, token=token, seq=seq, nonce=nonce)
    payload = json.dumps(request, separators=(",", ":")).encode("ascii")
    t1 = time.monotonic_ns() / 1e9
    try:
        sock.send(payload)
    except ConnectionRefusedError:
        return dict(seq=seq, host_send_s=t1, timeout=True, error="listener-not-ready")
    deadline = t1 + .3
    while (wait := deadline - time.monotonic()) > 0:
        sock.settimeout(wait)
        try:
            data = sock.recv(2048)
            t4 = time.monotonic_ns() / 1e9
        except ConnectionRefusedError:
            return dict(seq=seq, host_send_s=t1, timeout=True, error="listener-not-ready")
        except socket.timeout:
            break
        try:
            reply = json.loads(data)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(reply, dict) or any(reply.get(k) != request[k] for k in ("v","run","seq","nonce")):
            continue
        t2, t3 = reply.get("t2_uptime_s"), reply.get("t3_uptime_s")
        if not all(type(t) in (float,int) and math.isfinite(t) for t in (t2,t3)):
            continue
        if not 0 <= t2 <= t3 or t3 - t2 > t4 - t1:
            continue
        return dict(seq=seq, host_send_s=t1, phone_receive_s=t2, phone_send_s=t3,
                    host_receive_s=t4, holdout=(seq % 5 == 2))
    return dict(seq=seq, host_send_s=t1, timeout=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=39817)
    parser.add_argument("--run", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=40)
    args = parser.parse_args()
    if not 0 < args.seconds <= 90:
        parser.error("expected a bounded probe of up to 90 seconds")
    token = args.token_file.read_text().strip()
    family, kind, proto, _, address = socket.getaddrinfo(args.host, args.port, type=socket.SOCK_DGRAM)[0]
    with socket.socket(family,kind,proto) as sock, args.out.open("x",buffering=1) as out:
        sock.connect(address)
        stop = time.monotonic() + args.seconds
        seq = valid = 0
        while time.monotonic() < stop:
            started = time.monotonic()
            result = sample(sock,args.run,token,seq)
            out.write(json.dumps(result) + "\n")
            valid += not result.get("timeout",False)
            seq += 1
            time.sleep(max(0, min(started+.12, stop) - time.monotonic()))
    print(json.dumps(dict(sent=seq,valid=valid)))
    if valid == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
