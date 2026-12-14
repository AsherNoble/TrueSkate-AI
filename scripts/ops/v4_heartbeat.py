"""Authenticated one-way V4 heartbeat and terminal incident reports.

The endpoint cannot issue commands. The runner persists the proposed sequence
before transmission. Reconciliation observes the remote sequence and run ID.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import ssl
import time
from pathlib import Path
from urllib import error, request
from urllib.parse import urlsplit

from v4_runtime import read, regular, replace, require


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Watch:
    def __init__(self, config, folder, run, *, probe=False, local=False):
        cfg = read(config)
        require(
            regular(config).stat().st_mode & 0o077 == 0
            and config.stat().st_uid == os.getuid(),
            "insecure watch configuration",
        )
        base, self.key = cfg["endpoint"], cfg["key"]
        parts = urlsplit(base)
        if local:
            require(
                probe and base == "http://localhost:8957",
                "only local simulator probes allowed",
            )
        else:
            require(
                parts.scheme == "https"
                and not parts.query
                and not parts.fragment
                and not parts.path
                and re.fullmatch(
                    r"trueskate-v4-watch\.[a-z0-9-]+\.workers\.dev", parts.netloc
                ),
                "unexpected heartbeat service",
            )
        require(
            re.fullmatch("[a-f0-9]{64}", self.key)
            and re.fullmatch("[a-f0-9]{32}", run),
            "bad monitor key",
        )
        self.url = base + ("/probe" if probe else "/rig")
        self.phone = None
        self.config = config
        self.folder, self.run = folder, run
        self.state = folder / ("probe.json" if probe else "heartbeat.json")
        try:
            import certifi

            context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            context = ssl.create_default_context()
        self.client = request.build_opener(
            request.HTTPSHandler(context=context), NoRedirect()
        )

    def protect(self):
        from v4_phone import Phone

        require(self.url.endswith("/rig"), "no phone alerts on a probe")
        self.phone = Phone(
            self.config.with_name("phone.json"), self.client, self.folder, self.run
        )
        return self

    def call(self, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        req = request.Request(
            self.url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.key,
                "User-Agent": "V4-Heartbeat/1",
            },
        )
        try:
            with self.client.open(req, timeout=8) as response:
                require(
                    response.status == 200 and response.url == self.url,
                    "heartbeat refused",
                )
                data = json.loads(response.read(8192))
        except error.HTTPError as exc:
            raise RuntimeError(f"monitor refused update ({exc.code})") from None
        require(
            isinstance(data, dict) and type(data.get("closed")) is bool,
            "invalid monitor response",
        )
        return data

    def status(self):
        """GET only. No local receipts or live leases are needed on the laptop."""
        state = self.call()
        require(state.get("run") == self.run, "monitor has no matching run")
        now = time.time()
        result = {k: state[k] for k in ("closed", "cycle", "phase", "seq", "delivered")}
        result["age_seconds"] = round(now - state["lastSeen"] / 1000, 1)
        result["alarm_in_seconds"] = (
            round(state["next"] / 1000 - now, 1)
            if state.get("next") is not None
            else None
        )
        incident = state.get("incident")
        result["incident"] = (
            {k: incident[k] for k in ("reason", "sent", "attempts")}
            if incident
            else None
        )
        if self.phone is not None:
            result["phone_in_seconds"] = self.phone.pending()
        return result

    def reconcile_phone(self, current, remote, seq, confirmed):
        """Account for a kill between reserving the phone and notifying the Worker."""
        data = self.phone.state()
        if not data:
            require(
                not current and remote["closed"] and self.phone.pending() is None,
                "missing local phone reservation",
            )
            return seq, None
        previous = int(data["sequence"].rsplit("-", 1)[1])
        accepted = 0 if remote["closed"] else remote["seq"]
        if previous <= accepted:
            require(
                current.get("standby") == data["sequence"],
                "heartbeat and phone ownership differ",
            )
            return seq, confirmed
        # The phone POST may have completed before the next local heartbeat
        # was saved, or the saved heartbeat never reached the Worker.
        require(
            previous == seq
            or (
                current.get("event") in ("start", "resume")
                and current["standby"] == data["sequence"]
                and current["seq"] >= previous
            ),
            "unexpected unregistered phone sequence",
        )
        return max(seq, previous + 1), self.phone.interrupted_arm(data)

    def transmit(self, payload):
        try:
            ack = self.call(payload)
        except (OSError, RuntimeError, ValueError):
            if payload["event"] not in ("start", "resume", "finish"):
                raise
            ack = self.call()
        return self.acknowledge(payload, ack)

    def acknowledge(self, payload, ack):
        finished = payload["event"] == "finish"
        require(
            ack.get("run") == self.run == payload["run"]
            and type(ack.get("seq")) is int
            and ack.get("seq") == payload["seq"]
            and ack.get("cycle") == payload["cycle"]
            and ack.get("phase") == payload["phase"]
            and ack.get("closed") is finished,
            "stale heartbeat receipt",
        )
        if finished:
            require(
                "next" in ack
                and ack["next"] is None
                and "incident" in ack
                and ack["incident"] is None,
                "monitor did not close",
            )
            # Keep the independently scheduled alert until the exact finish
            # has been accepted. Cleanup can replay after a lost DELETE reply.
            if self.phone is not None:
                require(
                    (self.phone.state() or {}).get("sequence") == payload["standby"]
                    and self.phone.close() == payload["standby"]
                    and self.phone.pending() is None,
                    "unresolved phone closure",
                )
        replace(self.folder / (self.state.stem + "-ack.json"), ack)
        return ack

    def report(self, event, phase, cycle, code=""):
        current = read(self.state) if self.state.exists() else {}
        require(
            not current or current["run"] == self.run, "different local heartbeat owner"
        )
        seq = current.get("seq", 0) + 1
        confirmed = None
        if event == "finish":
            remote = self.call()
            require(
                current and remote.get("run") == self.run and phase == "done",
                "no matching active monitor",
            )
            if self.phone is not None:
                require(
                    current.get("standby")
                    and (self.phone.state() or {}).get("sequence") == current["standby"],
                    "different phone reservation at finish",
                )
            if remote["closed"] or current["event"] == "finish":
                require(
                    current["event"] == "finish"
                    and current["cycle"] == cycle
                    and current["phase"] == phase,
                    "no matching finish intent",
                )
                if remote["closed"]:
                    return self.acknowledge(current, remote)
                # A late first request can win the race with a retry. The
                # Worker accepts exact replays within its 90-second window.
                if abs(time.time_ns() // 1_000_000 - current["sent"]) <= 90_000:
                    return self.transmit(current)
        if event in ("start", "resume"):
            require(current.get("event") != "finish", "finish already requested")
            remote = self.call()
            if not remote["closed"]:
                require(self.run == remote["run"], "another run owns the monitor")
                event = "resume"
                seq = max(seq, remote["seq"] + 1)
                incident = remote.get("incident") or {}
                if (
                    incident.get("sent") is True
                    and type(remote.get("delivered")) is int
                    and remote["delivered"] > 0
                    and "next" in remote
                    and remote["next"] is None
                    and incident.get("id") == current.get("standby")
                ):
                    confirmed = incident.get("id")
            else:
                require(
                    event == "start" and remote.get("run") != self.run,
                    "watch already closed",
                )
        delivery = {}
        if self.phone is not None:
            if event in ("start", "resume"):
                from v4_eta import when

                seq, confirmed = self.reconcile_phone(current, remote, seq, confirmed)
                deadline = when(
                    read(self.folder / "started.json")["deadline"]
                ).timestamp()
                delivery["standby"] = self.phone.arm(
                    seq, deadline - time.time(), cycle, phase, confirmed=confirmed
                )
            elif event == "beat":
                delivery["standby"] = self.phone.refresh(cycle, phase)
            elif event == "blocked":
                try:
                    delivery["standby"] = self.phone.incident(cycle, phase, code)
                except Exception:
                    # The reserved fallback remains live if an immediate
                    # publish could not be acknowledged. Keep the same ID.
                    delivery["standby"] = current["standby"]
            elif event == "finish":
                delivery["standby"] = current["standby"]
            else:
                raise ValueError("unexpected watch event")
        payload = dict(
            run=self.run,
            event=event,
            phase=phase,
            seq=seq,
            cycle=cycle,
            code=code,
            sent=time.time_ns() // 1_000_000,
            **delivery,
        )
        replace(self.state, payload)
        return self.transmit(payload)


def probe(config, folder, local=False):
    """Exercise an independent nine-second alarm on the silent probe object only."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    monitor = Watch(config, folder, secrets.token_hex(16), local=local, probe=True)
    prior = monitor.call()
    if not prior["closed"]:
        # A crashed test can only own the silent, single-purpose probe.
        old = Watch(config, folder, prior["run"], local=local, probe=True)
        old.report("resume", "recover", "round4i")
        old.report("finish", "done", "round4i")
        old.state.rename(folder / "previous-probe.json")
    first = monitor.report("start", "prepare", "round4i")
    require(first["next"] and first["delivered"] == 0, "probe did not arm")
    try:
        until = time.monotonic() + 60
        while time.monotonic() < until:
            time.sleep(2)
            s = monitor.call()
            if s["delivered"]:
                break
        require(
            s["delivered"] == 1 and s["incident"]["reason"] == "missed",
            "missed alert did not fire",
        )
        for reason in ("capture", "drive"):
            s = monitor.report("blocked", "capture", "round4i", reason)
            require(s["delivered"] == 1 and s["next"] is None, "duplicate alert")
        s = monitor.report("resume", "recover", "round4i")
        require(s["incident"] is None and s["next"] is not None, "latch did not reset")
    finally:
        closed = monitor.report("finish", "done", "round4i")
        require(closed["closed"] and closed["next"] is None, "probe still armed")
    print("One missed heartbeat, no repeated alert, rearmed, then closed. Probe only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--probe-folder", type=Path)
    action.add_argument(
        "--status", metavar="RUN", help="Read the live monitor without a rig connection"
    )
    parser.add_argument(
        "--phone", action="store_true", help="Also read the scheduled phone notice"
    )
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    if args.status is not None:
        if args.local:
            parser.error("--local is for silent probes only")
        watch = Watch(args.config, args.config.parent, args.status)
        if args.phone:
            watch.protect()
        print(json.dumps(watch.status()))
    else:
        if args.phone:
            parser.error("--phone is for live status only")
        probe(args.config, args.probe_folder, args.local)
