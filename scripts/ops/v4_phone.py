"""Reserve one external ntfy outage alert, independently of the Worker and laptop.

A never-delivered reservation is moved forward under the same sequence ID.
On a real stop it becomes the incident. The Worker reconciles the same ID.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from urllib import error, request

from v4_runtime import Blocked, read, regular, replace, require

REASONS = {
    "scene": "XR2 could not verify the park or menu.",
    "wda": "XR2 WebDriverAgent did not launch. Check both app profiles and the phone connection.",
    "input": "A release, plan or qualification check failed.",
    "stop": "The fault cap or a safety check stopped collection.",
    "held": "The operator held the rig or a booking conflicted.",
    "stalled": "No recent progress from the worker.",
    "disk": "The rig needs more space above its protected floor.",
    "drive": "Upload or deep sample verification failed.",
    "restore": "Stock firmware and disarm are not confirmed. Keep the rig reserved.",
    "cleanup": "Reclamation or the storage handback failed.",
    "capture": "Collection stopped without a verified closure.",
    "interrupted": "A worker stopped before its receipts were complete.",
    "limit": "The campaign reached its time or attempt limit.",
    "monitor": "The independent monitor could not confirm the heartbeat.",
}
SCENE_REASONS = {
    "scene deck mismatch": "XR2 rejected the visible deck before motion. Review the saved scene against its board reference.",
    "scene return after calibration": "XR2 failed to return to the game after calibration. Check the foreground app and system prompts.",
}

DETAILS = {
    "scene": SCENE_REASONS,
    "capture": {
        "independent timing withheld": "No eligible clips. All schedules were spent and independent timing failed. Keep the movies for review.",
        "guard read timed out": "XR2 foreground check timed out during playback. Review the recording, cleanup and booking before continuing.",
        "Wi-Fi link to XR2 stayed slow": "The Wi-Fi link to XR2 stayed slow for up to 10 minutes before a take, so nothing was recorded. Check the rig's Wi-Fi signal and rejoin it if it roamed to a distant access point.",
    },
    "stop": {
        "foreground timeout at fault cap": "XR2 foreground check timed out during playback and reached the fault cap. Operator review required.",
    },
}


def notice(folder, run, code):
    """Never send an error string from a log to the notification provider."""
    fallback = REASONS[code]
    if code not in DETAILS:
        return fallback
    try:
        state = read(folder / "state.json")
        if (
            state["run"] == run
            and state["status"] == "blocked"
            and state["incident"] == code
        ):
            return DETAILS[code].get(state.get("incident_detail"), fallback)
    except (OSError, ValueError, KeyError, TypeError, Blocked):
        pass
    return fallback


ROOT = "https://ntfy.sh/"
MARGIN = 105


def duration(seconds, remaining):
    """Keep room for a terminal notification and other fleet incidents."""
    require(
        type(remaining) is int and remaining >= 4 and 0 < seconds <= 24 * 3600,
        "insufficient phone quota or time",
    )
    slots = max(1, remaining - 15)
    cadence = max(195, math.ceil(seconds / slots))
    require(cadence <= 420, "insufficient phone quota for campaign")
    return cadence + MARGIN


class Phone:
    def __init__(self, config, client, folder, run, *, clock=time.time):
        require(
            config.parent.resolve(strict=True) == config.parent
            and config.parent.stat().st_mode & 0o077 == 0
            and regular(config).stat().st_mode & 0o077 == 0
            and config.stat().st_uid == os.getuid(),
            "insecure phone configuration",
        )
        topic = read(config)["topic"]
        require(
            re.fullmatch("[a-zA-Z0-9_-]{1,64}", topic)
            and re.fullmatch("[a-f0-9]{32}", run),
            "wrong ntfy channel",
        )
        self.url = ROOT + topic
        self.path = folder / "phone-state.json"
        self.client, self.clock, self.run = client, clock, run

    def request(self, method, url, body=None, headers=None):
        make = request.Request(
            url,
            data=body,
            method=method,
            headers={"User-Agent": "TrueSkate-V4/1", **(headers or {})},
        )
        try:
            with self.client.open(make, timeout=7) as result:
                require(
                    result.status == 200 and result.url == url, "invalid ntfy response"
                )
                raw = result.read(1 << 20)
                require(len(raw) < 1 << 20, "oversized ntfy response")
                return [json.loads(row) for row in raw.splitlines() if row]
        except error.HTTPError as err:
            raise Blocked(
                "ntfy " + method + " refused (" + str(err.code) + ")"
            ) from None
        except Exception as err:
            raise Blocked(
                "ntfy " + method + " failed (" + type(err).__name__ + ")"
            ) from None

    def budget(self, seconds):
        (data,) = self.request("GET", ROOT + "v1/account")
        return duration(seconds, data["stats"]["messages_remaining"])

    def recent(self, *, scheduled=True, since=None):
        start = math.floor(self.clock()) - 1800 if since is None else since
        include = "&scheduled=1" if scheduled else ""
        return self.request(
            "GET", self.url + "/json?poll=1" + include + "&since=" + str(start)
        )

    def pending(self):
        """Check this run's future notices from a separate, read-only client."""
        rows = self.recent()
        now = self.clock()
        times = [
            row["time"]
            for row in rows
            if row.get("event") == "message"
            and re.fullmatch(
                r"v4-" + self.run[:16] + r"-[1-9][0-9]{0,8}",
                row.get("sequence_id") or "",
            )
            and row["time"] > now
        ]
        require(len(times) <= 1, "multiple pending notices for this run")
        return round(times[0] - now, 1) if times else None

    def cached(self, seq, *, scheduled=True, since=None):
        rows = [
            m
            for m in self.recent(scheduled=scheduled, since=since)
            if m.get("sequence_id") == seq and m.get("event") == "message"
        ]
        require(len(rows) <= 1, "multiple phone messages for one incident")
        return rows[0] if rows else None

    def state(self):
        if not os.path.lexists(self.path):
            return None
        data = read(self.path)
        require(
            data["run"] == self.run
            and data.get("status")
            in ("arming", "armed", "notifying", "sent", "expired", "closed")
            and re.fullmatch(
                "v4-" + self.run[:16] + "-[1-9][0-9]{0,8}", data["sequence"]
            ),
            "wrong phone state",
        )
        return data

    def save(self, data, status, **fields):
        output = dict(data, status=status, updated=self.clock(), **fields)
        replace(self.path, output)
        return output["sequence"]

    def post(self, data, text, title, due):
        seq = data["sequence"]
        headers = {
            "Title": title,
            "Priority": "high",
            "Tags": "warning",
            "X-Sequence-ID": seq,
        }
        if due:
            headers["X-Delay"] = str(due)
        body = (text + " [" + seq + "]").encode()
        try:
            (receipt,) = self.request("POST", self.url, body, headers)
        except Blocked:
            # The old fallback has the same sequence and may be seconds
            # from firing. Only a delivered row can confirm an immediate POST.
            receipt = self.cached(seq, scheduled=bool(due))
        require(
            receipt
            and receipt.get("event") == "message"
            and receipt.get("sequence_id") == seq
            and receipt.get("id")
            and (
                receipt["time"] == due if due else receipt["time"] <= self.clock() + 5
            ),
            "phone receipt unavailable",
        )
        return receipt

    def interrupted_arm(self, data):
        """Prove delivery if a new reservation expired before Worker registration."""
        require(
            data["run"] == self.run
            and data["status"] in ("arming", "armed", "expired"),
            "unexpected unregistered phone state",
        )
        # A kill after POST but before saving its receipt leaves due == 0.
        # The first possible delivery is one lifetime after the arming intent.
        now = self.clock()
        due = data["due"] or data["updated"] + data["lifetime"]
        if data["status"] != "expired" and due > now + 15:
            return None  # Refresh the same still-live reservation.
        # The Worker never saw this ID. Ask only for already delivered rows
        # from the reservation window, including a short clock-skew allowance.
        since = math.floor(max(now - 24 * 3600, min(data["updated"], due) - 90))
        row = self.cached(data["sequence"], scheduled=False, since=since)
        require(
            row
            and row.get("id")
            and row["id"] == data.get("message", row["id"])
            and type(row.get("time")) is int
            and since <= row["time"] <= self.clock(),
            "unregistered phone delivery unconfirmed",
        )
        return data["sequence"]

    def arm(self, seq, seconds, cycle, phase, *, confirmed=None):
        data = self.state()
        if data:
            delivered = data["sequence"] == confirmed
            if not delivered and data["status"] in ("arming", "armed"):
                return self.refresh(cycle, phase, first=True)
            require(
                seq > int(data["sequence"].rsplit("-", 1)[1]),
                "cannot reuse a phone sequence",
            )
            require(self.pending() is None, "phone reservation still pending")
            # Even a local "sent" may be a queued fallback under clock skew.
            # Exact Worker confirmation survives expiry of the delivered feed.
            if not delivered and data["status"] != "closed":
                row = self.cached(data["sequence"], scheduled=False)
                require(
                    row
                    and row.get("id")
                    and type(row.get("time")) is int
                    and 0 < row["time"] <= self.clock(),
                    "prior phone delivery unconfirmed",
                )
        lifetime = self.budget(seconds)
        data = {
            "run": self.run,
            "sequence": "v4-" + self.run[:16] + "-" + str(seq),
            "lifetime": lifetime,
            "due": 0,
        }
        self.save(data, "arming")
        return self.refresh(cycle, phase, first=True)

    def refresh(self, cycle, phase, *, first=False):
        data = self.state()
        require(
            data and data["status"] in ("arming", "armed"),
            "no active phone reservation",
        )
        seq = data["sequence"]
        if data["due"] - self.clock() > MARGIN and not first:
            return seq
        if data["due"] or first:
            row = self.cached(seq)
            if (row and row["time"] <= self.clock() + 15) or (
                not row and data["due"] and data["due"] <= self.clock() + 15
            ):
                self.save(
                    data, "expired", message=row["id"] if row else data.get("message")
                )
                raise Blocked("phone reservation expired")
            if row and row["time"] - self.clock() > MARGIN:
                return self.save(data, "armed", due=row["time"], message=row["id"])
        due = math.ceil(self.clock()) + data["lifetime"]
        title = "V4 heartbeat overdue"
        text = (
            "No current rig heartbeat. Last confirmed work was "
            + cycle.upper()
            + " during "
            + phase
            + ". Check the rig and its network."
        )
        receipt = self.post(data, text, title, due)
        return self.save(data, "armed", due=due, message=receipt["id"])

    def incident(self, cycle, phase, code):
        data = self.state()
        require(data and data["status"] != "closed", "no active incident reservation")
        seq = data["sequence"]
        if data["status"] in ("sent", "expired", "notifying"):
            return seq
        current = self.cached(seq)
        if (current and current["time"] <= self.clock() + 15) or (
            not current and data["due"] and data["due"] <= self.clock() + 15
        ):
            return self.save(
                data,
                "expired",
                message=current["id"] if current else data.get("message"),
            )
        require(code in REASONS, "unknown phone incident")
        title = (
            "V4 " + cycle.removeprefix("round4").upper() + " stopped during " + phase
        )
        self.save(data, "notifying", reason=code)
        receipt = self.post(data, notice(self.path.parent, self.run, code), title, None)
        return self.save(data, "sent", reason=code, message=receipt["id"])

    def close(self):
        data = self.state()
        require(data, "no phone state")
        seq = data["sequence"]
        if data["status"] == "closed":
            return seq
        message = self.cached(seq)
        if message and message["time"] > self.clock():
            require(message["id"] == data.get("message"), "unexpected pending alert")
            self.request("DELETE", self.url + "/" + seq)
            require(not self.cached(seq), "scheduled notification still pending")
        elif message:
            delivered = self.cached(seq, scheduled=False)
            require(
                delivered and delivered["id"] == message["id"],
                "due phone alert remains queued",
            )
        return self.save(data, "closed")
