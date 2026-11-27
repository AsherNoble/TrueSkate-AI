#!/usr/bin/env python3
"""Keep XR2's WDA up over Wi-Fi for the XR control dashboard, with no Pico collection.

The root tunnel helper stops after 900 s, and WDA's runner stops with it, so a new
session (tunnel, runner, True Skate in the foreground) replaces the old one every
--session-minutes until --hours pass or the --stop file appears. The dashboard loses the
phone for ~20 s at each handover. No touches are sent.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_pico_kickflips import phone_session  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tunnel-python', required=True)
    parser.add_argument('--phone-ip')
    parser.add_argument('--hours', type=float, default=12)
    parser.add_argument('--session-minutes', type=float, default=13)
    parser.add_argument('--stop', type=Path, help='stop when this file exists')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / 'events.jsonl').open('a')

    def event(kind, **fields):
        log.write(json.dumps(dict(t=time.time(), event=kind, **fields)) + '\n')
        log.flush()

    end, failures = time.monotonic() + args.hours * 3600, 0
    while time.monotonic() < end and not (args.stop and args.stop.exists()):
        try:
            with phone_session(args.out, args.tunnel_python, args.phone_ip, event):
                failures = 0
                until = time.monotonic() + args.session_minutes * 60
                while time.monotonic() < min(until, end) and not (args.stop and args.stop.exists()):
                    time.sleep(5)
        except Exception as exc:
            failures += 1
            event('session-failed', error=str(exc)[:300], failures=failures)
            if failures >= 5:
                event('giving-up')
                return 1
            time.sleep(30)
    event('finished')
    return 0


if __name__ == '__main__':
    sys.exit(main())
