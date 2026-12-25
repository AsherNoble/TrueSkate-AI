"""One detached V4 campaign. Only explicit run or resume may begin work."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[2]
if __name__ == "__main__" and sys.flags.isolated:
    os.environ["TRUESKATE_PARK_PROFILE"] = "round4"
    sys.path[:0] = [str(RELEASE / "scripts/ops"), str(RELEASE / "src")]
    sys.path.extend(
        str(Path.home() / p)
        for p in (
            "trueskate-evidence/M1-RECURSIVE-PILOT-20261129/inbound-load-and-pilot-01/deps",
            "trueskate-evidence/M1-SELECTORS-20261129/deps",
            "trueskate-ai-releases/pico-episodes-5f7d9feb/vendor",
        )
    )

from build_v4_tranche import TARGET
from v4_cycle import GIB, Cycle, sealed
from v4_eta import (
    effective,
    forecast,
    observation,
    pricing_history,
    recent_outcomes,
    score,
    when,
)
from v4_heartbeat import Watch
from v4_names import dated_name
from v4_projection import accuracy, calendar, launch_estimate, live, projection
from v4_release import campaign
from v4_runtime import (
    Blocked,
    Rig,
    append,
    encode,
    locked,
    read,
    regular,
    released,
    replace,
    require,
    sha,
    utc,
    write,
)

BEAT = 40
MAX_TRIES = 3
SETUP_RESERVE = 13 * GIB  # Same 8 GiB storage, 2 scratch and 3 for a take as Cycle.preflight.


def report_failure(phase, detail):
    if any(
        key in detail
        for key in (
            "held by",
            "hold on",
            "operator hold",
            "operator pause",
            "booking or changed",
        )
    ):
        return "held"
    if any(
        key in detail
        for key in ("disk", "scratch above", "No space", "insufficient room")
    ):
        return "disk"
    if "stock firmware" in detail or "physical exit" in detail:
        return "restore"
    if "fault cap" in detail or "safety check" in detail:
        return "stop"
    if "stalled" in detail:
        return "stalled"
    if (
        "time limit" in detail
        or "time too short" in detail
        or "attempt limit" in detail
    ):
        return "limit"
    if "monitor" in detail:
        return "monitor"
    if "WebDriverAgent" in detail:
        return "wda"
    if "scene" in detail or "heal" in detail or "menu" in detail:
        return "scene"
    return {
        "prepare": "input",
        "copy": "drive",
        "verify": "drive",
        "reclaim": "cleanup",
        "recover": "interrupted",
    }.get(phase, "capture")


def latest(cycle, action):
    """Progress signals are from the actual worker, never its own watchdog."""
    if action == "capture":
        path = cycle.desk / "status.json"
        data = read(path) if path.is_file() else {}
        stage = data.get("stage", "launch")
        phase = {"settle": "settle", "verify-stop": "settle", "close": "pack"}.get(
            stage, "capture"
        )
        txn = cycle.root / "batch-01/restore-transaction"
        files = [
            path,
            txn / "events.jsonl",
            cycle.capture / "campaign.json",
            cycle.root / "batch-01/wrapper.log",
            cycle.root / "batch-01/settlement/events.jsonl",
        ]
        for pattern in (
            "*/events.jsonl",
            "*/capture.json",
            "*/admission.json",
            "*/clock-evidence.json",
        ):
            files.extend(cycle.capture.glob(pattern))
        files.extend(txn.glob("tunnel-batch-*/capture-ahead/supervisor.json"))
        files.extend(cycle.root.glob("closed-*/pieces/*/bundle.json"))
        stall = 180 if stage == "launch" else 1200
    else:
        path = cycle.proof / "storage-status.json"
        data = read(path) if path.is_file() else {}
        stage = data.get("phase", "launch")
        phase = action
        if stage == "sample-and-bundle" and action == "copy":
            phase = "verify"
        if stage in ("inventory", "reclaimed", "preview") and action == "verify":
            phase = "reclaim"
        files = [
            path,
            cycle.proof / "sample-restore.json",
            cycle.proof / "queue/training-bundle-receipt.json",
        ]
        files.extend((cycle.proof / "queue/receipts").glob("*.json"))
        # Deep sample restore has an independent 1800 second wall-time limit.
        stall = 1900 if stage == "sample-and-bundle" else 1200
    newest = max((f.stat().st_mtime_ns for f in files if f.is_file()), default=0)
    return phase, stage, newest, stall


def retryable(cycle, since):
    status = cycle.proof / "storage-status.json"
    if not status.is_file():
        return False
    row = read(status)
    if not (
        row.get("phase") == "failed"
        and row.get("retryable") is True
        and when(row["utc"]) >= when(since)
    ):
        return False
    location = cycle.proof / row["lease"]
    require(
        location.parent == cycle.proof and location.resolve(strict=True) == location,
        "bad Drive attempt",
    )
    token = read(location / "rig-lease.json")["v4_token"]
    released(cycle.rig, location, "codex drive-" + cycle.slug, token)
    return True


class Runner:
    def __init__(self, rig, package, key, spec, watch):
        self.rig, self.package, self.key, self.spec, self.watch = (
            rig,
            package,
            key,
            spec,
            watch,
        )
        self.folder = rig.evidence / ("V4-RUN-" + spec["run"])
        self.records = list(spec["prior"])
        self.observed = list(map(observation, self.records))
        self.index = 0
        self.phase = "prepare"
        self.cycle = self.make_cycle(0)
        self.opened = None
        self.deadline = None
        self.last_beat = 0
        self.last_ok = 0
        self.incident = None
        self.incident_detail = None
        self.active = False

    def make_cycle(self, index):
        name = dated_name(self.spec["cycles"][index]["tranche"])
        return Cycle(self.rig, self.package, self.spec, index, self.folder / name)

    def log(self, event, **fields):
        row = dict(
            utc=utc(), event=event, phase=self.phase, tranche=self.cycle.slug, **fields
        )
        append(self.folder / "events.jsonl", row)
        print(json.dumps(row), flush=True)

    def outcomes(self, observed):
        # This is operator context only. A reporting failure must never
        # stop work or replace the incident that caused a blocked snapshot.
        try:
            return recent_outcomes(observed, self.spec.get("failures"))
        except Exception:
            return None

    def history(self, observed, opened, now, incident):
        data = {
            "calendar": calendar(observed, now),
            "outcomes": self.outcomes(observed),
        }
        if self.spec.get("failures"):
            data["service"] = effective(
                observed,
                self.spec["failures"],
                opened,
                now,
                total=TARGET,
                blocked=bool(incident),
            )
        return data

    def eta(self):
        limits = [c["limit"] for c in self.spec["cycles"][self.index :]]
        now = utc()
        priced = pricing_history(self.observed, self.spec)
        offset, closure = live(
            priced,
            limits,
            self.cycle,
            self.opened,
            now,
            self.deadline,
            self.incident,
            fixed_storage=self.spec.get("fixed_storage", False),
        )
        estimate = forecast(
            priced,
            limits,
            total=TARGET,
            now=now,
            opened=offset,
            deadline=self.deadline,
            blocked=self.incident,
        )
        estimate.update(
            closure=closure,
            **self.history(self.observed, self.opened, now, self.incident),
        )
        if closure is not None:
            estimate["fixed_storage"] = self.spec.get("fixed_storage", False)
        if self.opened:
            estimate["interrupted_seconds"] = round(
                (when(offset) - when(self.opened)).total_seconds(), 2
            )
            estimate["elapsed_seconds"] = round(
                (when(now) - when(self.opened)).total_seconds(), 2
            )
        return estimate

    def snapshot(self, status):
        try:
            estimate = self.eta()
        except Exception:
            if status != "blocked":
                raise
            # Preserve the stop even when its timing inputs are unavailable.
            estimate = dict(
                blocked=self.incident, campaign=None, target=None, outcomes=None
            )
        replace(
            self.folder / "state.json",
            {
                "run": self.spec["run"],
                "pid": os.getpid(),
                "phase": self.phase,
                "tranche": self.cycle.slug,
                "status": status,
                "utc": utc(),
                "completed": self.index,
                "incident": self.incident,
                "incident_detail": self.incident_detail,
                "eta": estimate,
                "observed": self.observed[-self.index :] if self.index else [],
            },
        )

    def status(self):
        """Read receipts only. Never replay a transition to repair a stale snapshot."""
        try:
            path = self.folder / "state.json"
            state = read(path) if os.path.lexists(path) else None
            if state is not None:
                require(
                    state["run"] == self.spec["run"]
                    and state["status"] in ("running", "blocked", "finished"),
                    "different owner or unknown campaign status",
                )
            terminal = self.folder / "finished.json"
            if not os.path.lexists(terminal):
                require(
                    state and state["status"] != "finished",
                    "missing snapshot or unproven completion",
                )
                return state
            return self.finished_status(read(terminal), state)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise Blocked("incomplete or invalid campaign status") from exc

    def finished_status(self, final, state):
        start = read(self.folder / "started.json")
        require(
            start["run"] == final["run"] == self.spec["run"]
            and start["key"] == final["key"] == self.key
            and start["commit"] == self.spec["commit"],
            "different terminal owner",
        )
        rows = []
        previous = when(start["started"])
        for i in range(len(self.spec["cycles"])):
            c = self.make_cycle(i)
            opened = read(c.directory / "start.json")
            verified = read(c.directory / "verified.json")
            require(
                opened["key"] == c.identity["campaign"] == self.key
                and opened["tranche"] == verified["tranche"] == c.slug
                and opened["utc"] == verified["started"]
                and previous <= when(opened["utc"])
                and verified["collector"] == read(c.directory / "collector-result.json")
                and verified["storage"] == read(c.proof / "storage-handback.json"),
                "inconsistent terminal cycle",
            )
            sealed(verified)
            row = observation(verified)
            require(row["clips"] <= c.item["limit"], "cycle exceeds its limit")
            rows.append(row)
            previous = when(row["released"])
        require(
            previous <= when(final["utc"]) <= when(utc())
            and encode(final) == encode(self.completion(rows, final["utc"])),
            "inconsistent terminal totals or time",
        )
        observed = [*map(observation, self.spec["prior"]), *rows]
        if state and state["status"] == "finished":
            require(
                state["phase"] == "done"
                and state["completed"] == len(rows)
                and state["tranche"] == rows[-1]["tranche"]
                and state["observed"] == rows
                and state["eta"]["verified"] == sum(r["clips"] for r in observed)
                and state["eta"]["trainable"] == sum(r["trainable"] for r in observed)
                and state["incident"] is None,
                "contradictory finished snapshot",
            )
            return state
        if state and state["status"] == "blocked":
            require(
                state["phase"] == "done" or when(state["utc"]) <= when(final["utc"]),
                "newer incident contradicts completion",
            )
        # finished.json is durable before the final log and snapshot. Rebuild
        # only the response, without claiming that this reader owns the run.
        now = final["utc"]
        eta = forecast(
            pricing_history(observed, self.spec),
            [],
            total=TARGET,
            now=now,
            deadline=start["deadline"],
        )
        eta.update(closure=None, **self.history(observed, None, now, None))
        return {
            "run": final["run"],
            "pid": None,
            "phase": "done",
            "tranche": rows[-1]["tranche"],
            "status": "finished",
            "utc": now,
            "completed": len(rows),
            "incident": None,
            "incident_detail": None,
            "eta": eta,
            "observed": rows,
            "recovered_from_receipts": True,
            "snapshot_incident": state.get("incident") if state else None,
        }

    def completion(self, rows, stamp):
        return {
            "run": self.spec["run"],
            "key": self.key,
            "completed": len(rows),
            "verified": sum(r["clips"] for r in rows),
            "trainable": sum(r["trainable"] for r in rows),
            "utc": stamp,
        }

    def report(self, event, code=""):
        """Recover a lost finish acknowledgment without opening another incident."""
        for attempt in range(3):
            try:
                # Watch reconciles a lost finish and any pending cancellation.
                self.watch.report(event, self.phase, self.cycle.name, code)
                self.last_beat = self.last_ok = time.monotonic()
                return
            except Exception as error:
                self.log(
                    "monitor-failure",
                    kind=type(error).__name__,
                    operation=event,
                    detail=str(error)[:160],
                )
                if attempt < 2:
                    time.sleep(2**attempt)
        raise Blocked("monitor could not confirm " + event)

    def tick(self, force=False, *, required=False):
        if self.incident:
            require(not required, "controller stopped")
            return
        now = time.monotonic()
        if not (force or required) and now - self.last_beat < BEAT:
            return
        self.last_beat = now
        try:
            self.watch.report("beat", self.phase, self.cycle.name)
            self.last_ok = time.monotonic()
        except Exception as error:
            # The reason separates an ntfy refusal from a lost connection.
            self.log("beat-failed", kind=type(error).__name__, detail=str(error)[:160])
            if required:
                raise Blocked("monitor could not confirm capture protection") from None
            if time.monotonic() - self.last_ok > 150:
                raise Blocked("monitor unreachable for over 150 seconds") from None
        self.snapshot("running")

    def step(self, phase, **detail):
        self.phase = phase
        self.log("phase", **detail)
        # Staging can outlive a previously confirmed phone reservation.
        # The grace interval is for work in progress, never a new dispatch.
        self.tick(force=True, required=phase == "capture")

    def fault(self, error):
        if self.incident:
            return
        self.incident = report_failure(self.phase, str(error))
        from v4_phone import DETAILS

        if str(error) in DETAILS.get(self.incident, {}):
            self.incident_detail = str(error)
        # A local I/O failure must not prevent the remote watchdog from expiring.
        try:
            self.log(
                "blocked",
                code=self.incident,
                kind=type(error).__name__,
                reason=str(error)[:300],
            )
            self.snapshot("blocked")
        finally:
            if self.active and self.phase != "done":
                self.report("blocked", self.incident)

    def allowed(self):
        require(not self.incident, "controller stopped")
        require(
            time.time() < when(self.deadline).timestamp(), "campaign time limit reached"
        )
        self.rig.holds(self.cycle.holds)
        require(
            sha(regular(self.package / "campaign.json")) == self.key, "campaign changed"
        )

    def child(self, command, action, log, *, env=None, supervise=None):
        self.allowed()
        if supervise:
            supervise()
        progress = None
        changed = time.monotonic()
        error = None
        with (
            log.open("xb") as out,
            subprocess.Popen(
                command,
                cwd=self.package,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                close_fds=True,
            ) as process,
        ):
            try:
                self.log("started-worker", action=action, pid=process.pid)
                while process.poll() is None:
                    self.allowed()
                    if supervise:
                        supervise()
                    phase, stage, newest, limit = latest(self.cycle, action)
                    if progress != (stage, newest):
                        if not progress or progress[0] != stage:
                            self.phase = phase
                            self.log("worker-progress", action=action, stage=stage)
                        changed = time.monotonic()
                        progress = (stage, newest)
                    require(
                        time.monotonic() - changed < limit,
                        "worker stalled in " + stage,
                    )
                    self.tick()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        continue
            except Exception as exc:
                # Stop all permits immediately. The subprocess context waits
                # for the worker's own restore path, even if fault reporting
                # fails or the first supervisor log could not be written.
                error = exc
                try:
                    self.fault(exc)
                except Exception as report_error:
                    exc.add_note("fault report failed: " + type(report_error).__name__)
        try:
            self.log("joined-worker", action=action, returncode=process.returncode)
        except Exception as log_error:
            if error is None:
                raise
            error.add_note("worker exit log failed: " + type(log_error).__name__)
        if error:
            raise error
        return process.returncode

    def collect(self):
        from v4_guard_stop import ForegroundStop, next_ids
        from v4_preflight import reconcile_setup

        for attempt in range(3):
            try:
                return self.collect_once()
            except ForegroundStop as stop:
                self.allowed()
                require(attempt < 2, "consecutive hardware fault cap")
                debits = next_ids(self.cycle, stop.rid)
                self.step(
                    "recover",
                    action="preserve verified foreground timeout",
                    recording=stop.rid,
                )
                reconcile_setup(self, apply=True, automatic=debits)
                self.allowed()
        raise Blocked("consecutive hardware fault cap")

    def collect_once(self):
        c = self.cycle
        if not os.path.lexists(c.directory / "dispatch.json"):
            self.step("prepare")
            base = c.stage(self.records)
            self.allowed()
            self.step("capture", target=base["target"], plans=len(base["plans"]))
            self.allowed()
            require(
                time.monotonic() - self.last_beat < BEAT,
                "stale monitor confirmation before capture",
            )
            lease, pin = c.acquire(base, when(self.deadline).timestamp())
            code = self.child(
                c.gui_command(),
                "capture",
                c.directory / "gui.log",
                supervise=lambda: c.supervise(lease, pin),
            )
            write(c.directory / "gui-exit.json", {"utc": utc(), "returncode": code})
        else:
            self.step("recover", action="reconcile collector")
            require(
                (c.desk / "result.json").is_file(),
                "no collector exit evidence, dispatch stays reserved",
            )
        result = c.collector_result()
        if os.path.lexists(c.directory / "gui-exit.json"):
            require(
                read(c.directory / "gui-exit.json")["returncode"] == 0,
                "GUI process failed",
            )
        self.log("collector-released", clips=result["handoff"]["progress"]["clips"])
        return result

    def storage(self, phase, key):
        c = self.cycle
        success = c.proof / (
            "storage-result.json" if phase == "copy" else "storage-handback.json"
        )
        action, env = c.storage_command(key, phase)
        if os.path.lexists(success):
            # Even on replay v4_reclaim revalidates the copy, sample and releases.
            self.log("existing-receipt", action=phase, digest=sha(regular(success)))
            return
        for num in range(1, MAX_TRIES + 1):
            stem = c.directory / (phase + "-" + str(num))
            intent = stem.with_suffix(".json")
            outcome = stem.with_suffix(".exit")
            if os.path.lexists(intent):
                require(read(intent)["key"] == key, "storage attempt changed")
                if os.path.lexists(outcome):
                    row = read(outcome)
                    require(
                        row["returncode"] and row["retryable"] is True,
                        "unresolved Drive failure",
                    )
                    continue
                # A restarted controller may only re-enter a stopped, released
                # archive. Reuse the same queue, indices and eviction intents.
                from v4_storage import check_interrupted

                check_interrupted(c, phase, intent)
                self.log("reconcile-interrupted", action=phase, attempt=num)
                continue
            self.allowed()
            self.rig.idle(c.holds)
            if num > 1:
                self.step("recover", action=phase, attempt=num)
                for _ in range((num - 1) * 5):
                    time.sleep(3)
                    self.allowed()
                    self.tick()
            self.step(phase, attempt=num)
            since = utc()
            write(intent, {"key": key, "attempt": num, "started": since})
            code = self.child(action, phase, stem.with_suffix(".log"), env=env)
            again = bool(code) and retryable(c, since)
            write(outcome, {"returncode": code, "ended": utc(), "retryable": again})
            if not code:
                regular(success)
                return
            require(again, "Drive verification or proof failed")
        raise Blocked("Drive attempt limit reached")

    def one(self):
        c = self.cycle
        result = self.collect()
        self.allowed()
        key = c.storage_plan(result)
        self.storage("copy", key)
        self.storage("verify", key)
        gate = c.handback(result, key)
        record = {
            "tranche": c.slug,
            "collector": result,
            "storage": gate,
            "started": self.opened,
        }
        write(c.directory / "verified.json", record)
        return record

    def accept(self, record, *, replay=False):
        c = self.cycle
        require(
            record["tranche"] == c.slug and record["started"] == self.opened,
            "unexpected cycle result",
        )
        row = observation(record)
        prediction = read(c.directory / "estimate.json")
        scorecard = score(prediction, row)
        initial = read(c.directory / "projection.json")
        scorecard.update(
            closure=accuracy(initial["estimate"], row),
            reconstructed=initial["reconstructed"],
        )
        write(c.directory / "accuracy.json", scorecard)
        self.records.append(record)
        self.observed.append(row)
        self.opened = None
        self.index += 1
        if not replay:
            self.log("verified", score=scorecard, trainable=row["trainable"])
            self.snapshot("running")

    def read_cycle_start(self):
        """Recover the original cost clock before checking or rearming a retry."""
        cycle = self.cycle
        start = cycle.directory / "start.json"
        estimate = cycle.directory / "estimate.json"
        if not os.path.lexists(start):
            # A new cycle or a guard audit mid-move can have no local start.
            require(
                self.opened is None
                and not any(
                    os.path.lexists(cycle.directory / name)
                    for name in (
                        "dispatch.json", "estimate.json", "projection.json",
                        "collector-result.json", "verified.json",
                    )
                ),
                "missing cycle start",
            )
            return
        row = read(start)
        campaign = read(self.folder / "started.json")
        require(
            row["key"] == self.key
            and row["tranche"] == cycle.slug
            and (self.opened is None or row["utc"] == self.opened)
            and when(campaign["started"]) <= when(row["utc"]) <= when(utc())
            and when(row["utc"]) < when(self.deadline)
            and (not os.path.lexists(estimate) or read(estimate)["as_of"] == row["utc"]),
            "cycle start changed",
        )
        self.opened = row["utc"]

    def reconcile_marker(self):
        from v4_guard_stop import ForegroundStop
        from v4_storage import reconcile_release

        marker = regular(self.rig.marker)
        cycles = [self.make_cycle(i) for i in range(len(self.spec["cycles"]))]
        owned = []
        for cycle in cycles:
            owner = cycle.desk / "owner"
            if owner.is_file() and regular(owner).samefile(marker):
                owned.append(cycle)
        if not owned:
            # A Drive worker must already have signed off on the board.
            # Never infer an exit from a free lock or a stale heartbeat.
            require(
                any(reconcile_release(cycle) for cycle in cycles),
                "unreconciled worker or another booking",
            )
            return
        require(len(owned) == 1, "ambiguous collection booking")
        current = owned[0]
        require(
            (current.directory / "dispatch.json").is_file()
            and (current.desk / "result.json").is_file()
            and not os.path.lexists(current.directory / "verified.json"),
            "no collector exit evidence, dispatch stays reserved",
        )
        try:
            current.collector_result()
        except ForegroundStop:
            # Check the preserved evidence again before any new capture.
            require(not os.path.lexists(self.rig.marker), "guard release missing")

    def reconcile(self):
        # An earlier cycle's release checks require an idle board.
        if os.path.lexists(self.rig.marker):
            self.reconcile_marker()
        while self.index < len(self.spec["cycles"]):
            self.cycle = c = self.make_cycle(self.index)
            self.read_cycle_start()
            path = c.directory / "verified.json"
            if not os.path.lexists(path):
                break
            # A stale progress file is never authority to advance.
            prior = read(path)
            result = read(c.directory / "collector-result.json")
            require(
                prior["collector"] == result and c.collector_result() == result,
                "changed completed collector",
            )
            key = c.storage_plan(result)
            require(c.handback(result, key) == prior["storage"], "changed completion")
            sealed(prior)
            self.accept(prior, replay=True)

    def resume_ready(self):
        # Do not re-arm a resolved monitor until a real retry is possible.
        from v4_guard_stop import ForegroundStop, active, next_ids, resume_preservation
        from v4_preflight import reconcile_setup

        c = self.cycle
        self.rig.idle(c.holds)
        resume_preservation(self)
        if os.path.lexists(c.directory / "dispatch.json"):
            require(
                (c.desk / "result.json").is_file(),
                "no collector exit evidence, dispatch stays reserved",
            )
            try:
                c.collector_result()
            except ForegroundStop as stop:
                reconcile_setup(self, apply=True, automatic=next_ids(c, stop.rid))
                active(c)
        for phase, success in [
            ("copy", "storage-result.json"),
            ("verify", "storage-handback.json"),
        ]:
            if os.path.lexists(c.proof / success):
                continue
            for n in range(1, MAX_TRIES + 1):
                path = c.directory / (phase + "-" + str(n))
                if not os.path.lexists(path.with_suffix(".json")):
                    break
                if os.path.lexists(path.with_suffix(".exit")):
                    row = read(path.with_suffix(".exit"))
                    require(
                        row["returncode"] and row["retryable"] is True,
                        "unresolved Drive failure",
                    )
                else:
                    from v4_storage import check_interrupted

                    check_interrupted(c, phase, path.with_suffix(".json"))
            else:
                raise Blocked("Drive attempt limit reached")

    def run(self, resume=False):
        require(
            not os.path.lexists(self.folder / "finished.json"),
            "finished campaign cannot restart",
        )
        if self.spec.get("previous_setup"):
            require(resume, "a preserved setup uses explicit resume")
            replacing = read(self.folder / "started.json")["key"] != self.key
            # A crash after the setup move can leave the new key without a
            # dispatch. Check both cases before the first booking or rearm.
            if replacing or not os.path.lexists(self.cycle.directory / "dispatch.json"):
                self.rig.free(SETUP_RESERVE)
            if replacing:
                from v4_preflight import reconcile_setup
                from v4_services import ready

                require(
                    ready(self.rig, read(self.folder / "started.json")["deadline"]),
                    "renew and verify XR2 services before resuming",
                )
                reconcile_setup(self, apply=True)
        if resume:
            start = read(self.folder / "started.json")
            require(
                start["key"] == self.key and start["run"] == self.spec["run"],
                "different resume packet",
            )
            self.deadline = start["deadline"]
            self.phase = "recover"
            self.reconcile()
        else:
            now = self.launch_time()
            if "identity" in self.spec:
                from v4_identity_play import installed

                installed(self.rig, self.spec)
            self.folder.mkdir(mode=0o700)
            self.deadline = (now + timedelta(hours=self.spec["hours"])).isoformat()
            write(
                self.folder / "started.json",
                {
                    "key": self.key,
                    "run": self.spec["run"],
                    "started": now.isoformat(),
                    "deadline": self.deadline,
                    "launch": launch_estimate(
                        self.spec, self.observed, now.isoformat(), self.deadline
                    ),
                    "commit": self.spec["commit"],
                },
            )
        try:
            if self.index < len(self.spec["cycles"]):
                if resume:
                    self.allowed()
                    self.resume_ready()
                    # Guard recovery can restore a missing start from the audit.
                    self.read_cycle_start()
                    self.log("resuming")
                self.report("start")
                self.active = True
                self.snapshot("running")
            while self.index < len(self.spec["cycles"]):
                self.cycle = c = self.make_cycle(self.index)
                self.allowed()
                c.directory.mkdir(mode=0o700, exist_ok=True)
                start = c.directory / "start.json"
                if not os.path.lexists(start):
                    write(start, {"utc": utc(), "tranche": c.slug, "key": self.key})
                self.read_cycle_start()
                priced = pricing_history(self.observed, self.spec)
                prediction = forecast(
                    priced,
                    [c.item["limit"]],
                    total=TARGET,
                    now=self.opened,
                    deadline=self.deadline,
                )
                write(c.directory / "estimate.json", prediction)
                write(
                    c.directory / "projection.json",
                    {
                        "reconstructed": bool(
                            self.spec.get("previous_setup") and self.index == 0
                        ),
                        "estimate": projection(
                            priced,
                            [c.item["limit"]],
                            now=self.opened,
                            deadline=self.deadline,
                            fixed_storage=self.spec.get("fixed_storage", False),
                        ),
                    },
                )
                self.accept(self.one())
            self.phase = "done"
            self.report("finish")
            self.active = False
            final = self.completion(self.observed[-self.index :], utc())
            write(self.folder / "finished.json", final)
            self.log("finished", verified=final["verified"])
            self.snapshot("finished")
            return final
        except BaseException as exc:
            self.fault(exc)
            raise

    def launch_time(self):
        now = datetime.now(UTC)
        require(
            when(self.spec["prepared"]) <= now < when(self.spec["launch_before"]),
            "outside campaign launch window",
        )
        return now

    def check(self):
        # A slow preflight can cross the cutoff. Do not report readiness
        # for a packet that the detached controller can no longer start.
        self.launch_time()
        result = self.readiness()
        self.launch_time()
        return dict(result, run=self.spec["run"], launch_before=self.spec["launch_before"])

    def readiness(self):
        from v4_services import ready

        if self.spec.get("previous_setup"):
            from v4_preflight import reconcile_setup

            available = self.rig.free(SETUP_RESERVE)
            for i in range(1, len(self.spec["cycles"])):
                self.make_cycle(i).free_paths(fresh=True)
            proof = reconcile_setup(self, apply=False)
            state = self.watch.call()
            require(
                state["run"] == self.spec["run"]
                and state["closed"] is False
                and state.get("incident"),
                "prior incident is missing or already closed",
            )
            delay = self.watch.phone.budget(
                when(proof["deadline"]).timestamp() - time.time()
            )
            return {
                "ready": ready(self.rig, proof["deadline"]),
                "free_gib": round(available / GIB, 2),
                "setup_only": not proof.get("withheld"),
                "withheld": proof.get("withheld"),
                "recording_starts": int(bool(proof.get("recorded"))),
                "prior_released": proof["released_at"],
                "deadline": proof["deadline"],
                "first": proof["cycle_start"],
                "physical_attempts": len(proof.get("earlier", []))
                + int(bool(proof.get("withheld"))),
                "files": len(proof["files"]),
                "alert_delay_seconds": delay,
                "eta": {"outcomes": self.outcomes(self.observed)},
            }
        for i in range(len(self.spec["cycles"])):
            cycle = self.make_cycle(i)
            cycle.free_paths(fresh=True)
            self.rig.idle(cycle.holds)
        require(not os.path.lexists(self.folder), "already launched")
        manifest, _, pins, reserved = self.cycle.preflight(self.records)
        alert_delay = self.watch.phone.budget(self.spec["hours"] * 3600)
        require(self.watch.call()["closed"], "monitor already in use")
        require(
            len(reserved) == self.spec["reserved_before"], "reservation history changed"
        )
        horizon = (datetime.now(UTC) + timedelta(hours=self.spec["hours"])).isoformat()
        self.deadline = horizon
        return {
            "ready": ready(self.rig, horizon),
            "alert_delay_seconds": alert_delay,
            "commit": self.spec["commit"],
            "cycles": self.spec["cycles"],
            "first": manifest["quotas"],
            "reserved": len(reserved),
            "plans": len(pins),
            "free_gib": round(self.rig.free() / 2**30, 2),
            "eta": self.eta(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--watch", type=Path, required=True)
    parser.add_argument("--service-folder")
    parser.add_argument(
        "action",
        choices=(
            "check",
            "run",
            "resume",
            "status",
            "install-services",
            "verify-services",
            "renew-test-profile",
        ),
    )
    args = parser.parse_args()
    rig = Rig()
    os.umask(0o077)
    require(
        sys.flags.isolated
        and __debug__
        and sys.dont_write_bytecode
        and args.package.parent == rig.releases
        and RELEASE == args.package / "release"
        and args.watch.is_relative_to(rig.releases),
        "use the isolated installed controller and monitor",
    )
    spec = campaign(args.package, args.key)
    folder = rig.evidence / ("V4-RUN-" + spec["run"])
    watch = (
        None
        if args.action == "status"
        else Watch(args.watch, folder, spec["run"]).protect()
    )
    runner = Runner(rig, args.package, args.key, spec, watch)
    if args.action in ("install-services", "verify-services", "renew-test-profile"):
        from v4_service_check import service

        require(args.service_folder, "missing XR2 builds")
        start = folder / "started.json"
        if start.is_file():
            initial = read(start)
            require(
                initial["run"] == spec["run"]
                and not (folder / "finished.json").exists()
                and read(folder / "state.json")["status"] == "blocked",
                "require a stopped campaign",
            )
            if spec.get("previous_setup") and initial["key"] != args.key:
                from v4_preflight import reconcile_setup

                reconcile_setup(runner, apply=False)
            deadline = initial["deadline"]
        else:
            deadline = (datetime.now(UTC) + timedelta(hours=spec["hours"])).isoformat()
        require(when(utc()) < when(deadline), "expired service window")
        holds = tuple(
            p for i in range(len(spec["cycles"])) for p in runner.make_cycle(i).holds
        )
        result = service(
            rig,
            args.service_folder,
            deadline,
            holds,
            replace_apps=args.action == "install-services",
            renew_test=args.action == "renew-test-profile",
        )
        print(json.dumps(result), flush=True)
        return
    if args.action == "status":
        print(json.dumps(runner.status()), flush=True)
        return
    with locked(rig.runtime / "tmp/v4-campaign.lock"):
        if args.action == "check":
            answer = runner.check()
        else:
            answer = runner.run(resume=args.action == "resume")
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
