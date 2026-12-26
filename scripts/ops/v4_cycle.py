"""Materialize one V4 closure and a separate Drive job from an immutable packet."""

from __future__ import annotations

import os
import subprocess
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from build_v4_tranche import RECIPES
from v4_device.context import IMAGE_SHA, PILOT, QUAL, STAGED, STOCK_SHA
from v4_exclusions import check_selection, exclusions, on_rig, validation
from v4_handback import check_release, check_settled, closed_result
from v4_names import dated_name
from v4_release import check_files, install
from v4_runtime import (
    Lease,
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
from v4_schedule import choose, history, materialize

IMAGE = "jitter-candidate/build/pico_stream.ino.bin"
GIB = 2**30


def sealed(record):
    h = check_release(record["collector"], record["storage"], record["tranche"])
    root = Path(h["capture"])
    handoff = Path(h["bundle_root"]).parent / "handoff.json"
    require(
        read(handoff) == h and regular(root / "PAUSE").is_file(),
        "prior closure moved or active",
    )
    check_settled(
        h,
        regular(Path(h["manifest"])).read_bytes(),
        regular(root / "campaign.json").read_bytes(),
    )
    return handoff


def quiet(root):
    """Run from the supervisor, which never has the capture path in its argv."""
    listing = subprocess.check_output(
        ["/bin/ps", "-axo", "pid=,command="], timeout=12, text=True
    )
    require(
        listing.strip()
        and not any(
            str(root) in line
            for line in listing.splitlines()
            if line.strip() and line.split()[0] != str(os.getpid())
        ),
        "collector or reader still present",
    )
    launched = root / "controller/gui-started.json"
    if os.path.lexists(launched):
        pid = read(launched)["pid"]
        require(type(pid) is int and pid > 1, "invalid GUI pid")
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        raise RuntimeError("GUI still running or pid reused")


def stop_reason(capture, status, book, *, error=None):
    """Report only fixed labels. Keep raw XR2 errors in the private evidence."""
    if status.get("operator_hold"):
        return "operator hold on the collector"
    if (
        status.get("stage") == "bind"
        and error == "RuntimeError('insufficient room for a complete take')"
    ):
        return "insufficient room for a complete take"
    if status.get("stage") == "verify-stop":
        from v4_device.withheld import ERROR, activation_error
        from v4_predispatch import RID
        from v4_timing import events

        txn = capture.parent / "batch-01/restore-transaction"
        batches = sorted(txn.glob("tunnel-batch-*"))
        link = batches[-1] / "link-check.json" if batches else None
        if link and link.is_file() and not (batches[-1] / "result.json").exists():
            if read(link).get("gave_up_after_s") is not None:
                return "Wi-Fi link to XR2 stayed slow"
        manifest = read(capture.parent / "manifest.json", book["manifest_sha256"])
        for row in reversed(manifest["recordings"]):
            rid = row["id"]
            require(RID.fullmatch(rid), "invalid stopped recording")
            path = capture / rid / "events.jsonl"
            if not path.is_file():
                continue
            rows = events(path)
            if rows and rows[-1]["event"] == "stopped":
                if any(
                    e.get("event") == "motion-guard-stopped"
                    and e.get("reason") == "guard-read-timeout"
                    for e in rows
                ):
                    from run_timed_pico_capture_ahead import consecutive_fault_cap

                    ledger = read(capture / "campaign.json")
                    if consecutive_fault_cap(capture, manifest["recordings"], ledger):
                        return "foreground timeout at fault cap"
                    return "guard read timed out"
                failure = rows[-1].get("error", "")
                if failure == ERROR or activation_error(failure):
                    return "scene return after calibration"
                if any(
                    e.get("event") == "dispatch-scene"
                    and e.get("verified") is False
                    and e.get("error")
                    == "visible deck differs from the supplied deck reference"
                    for e in rows
                ):
                    return "scene deck mismatch"
            break
        return "physical safety check requires inspection"
    progress = status.get("progress") or {}
    if progress.get("stop"):
        return "capture fault cap or safety check"
    if status.get("stage") == "settle" and progress.get("clips") == 0:
        ledger = read(capture / "campaign.json")
        records = ledger["recordings"]
        if (
            ledger["manifest_sha256"] == book["manifest_sha256"]
            and not ledger.get("pending_exports")
            and set(records) == set(book["plans"])
            and "withheld independent timing evidence" in records.values()
            and all(
                v
                in (
                    "withheld independent timing evidence",
                    "failed capture; recovered clean; permanently withheld",
                )
                for v in records.values()
            )
        ):
            return "independent timing withheld"
    return "collector stopped without closure at " + status["stage"]


def environment(rig):
    return {
        "HOME": str(rig.home),
        "PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "LC_ALL": "C",
        "TRUESKATE_PARK_PROFILE": "round4",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "2",
        "TRUESKATE_NATIVE_DECODE_THREADS": "2",
        "TRUESKATE_SWSCALE_THREADS": "2",
    }


# After the last take's cutoff a cycle still finishes and packs (7 min), copies
# to Drive (19-26 min) and verifies (1.5-3 min): run d4115eeb's last cycle needed
# 36 min and met the deadline mid-copy (2026-12-17). Its physical end leaves this.
CLOSE_RESERVE_S = 45 * 60
# Least recording window worth a cycle: one or two 155 s takes, one per tunnel.
MIN_PHYSICAL_S = 10 * 60


def start_reserve(plans):
    """Space to attempt the first three plans, as v4_capture_space.batch_room counts it.

    Two unproved movies can each hold a full 3 GiB take while the next one
    needs its own. Finished takes kept about 610 MiB each in V4e to V4g.
    """
    takes = min(3, plans)
    return (13 + 3 * (takes - 1)) * GIB + (takes - 1) * 640 * 2**20


class Cycle:
    def __init__(self, rig, package, spec, index, directory):
        self.rig, self.spec, self.package = rig, spec, package
        self.directory = directory
        self.index = index
        self.item = spec["cycles"][index]
        self.slug = self.item["tranche"]
        self.name = dated_name(self.slug)
        self.root = rig.evidence / ("M1-RECURSIVE-" + self.slug.upper())
        self.proof = rig.evidence / ("IDM-DRIVE-TRANCHE-" + self.slug.upper())
        self.control = package / ("storage-" + self.name)
        self.verifier = self.proof / ("verifier-" + spec["commit"][:10])
        self.desk = self.root / "controller"
        self.capture = self.root / "captures"
        self.selector = rig.evidence / QUAL
        self.python = rig.runtime / ".venv/bin/python"
        self.pilot = rig.evidence / PILOT / "inbound-load-and-pilot-01"
        self.gui = rig.runtime / "staging/gui_run/gui_run.app"
        self.holds = tuple(
            p / f
            for p in (
                package,
                directory.parent,
                directory,
                self.root,
                self.proof,
                self.control,
            )
            for f in ("STOP", "PAUSE")
        ) + (
            self.capture / "STOP",
            self.selector / "PAUSE",
            self.selector / "qualification/STOP",
            rig.runtime / "tmp/PAUSE-drive-bulk",
            rig.runtime / ("tmp/PAUSE-drive-" + self.name),
        )
        self.identity = {
            "run": spec["run"],
            "commit": spec["commit"],
            "tranche": self.slug,
            "campaign": sha(regular(package / "campaign.json")),
        }
        self.owner = "codex " + self.slug

    def own(self, folder):
        if not os.path.lexists(folder):
            folder.mkdir(mode=0o700)
            write(folder / "v4-owner.json", self.identity)
        require(
            folder.resolve(strict=True) == folder
            and read(folder / "v4-owner.json") == self.identity,
            "foreign cycle destination",
        )

    def free_paths(self, *, fresh):
        for root in (self.root, self.proof):
            pattern = root.name.rsplit("-", 1)[0] + "-*"
            for path in root.parent.glob(pattern):
                require(
                    not fresh
                    and path == root
                    and read(path / "v4-owner.json") == self.identity,
                    "tranche already allocated to another campaign or date",
                )

    def candidate(self, prior):
        sources, reserved = history(prior, self.rig.evidence)
        failures = self.spec.get("failures", [])
        on_rig(self.rig.evidence, failures)
        lost = exclusions(failures, reserved)
        reserved.update(lost)
        cell = validation(self.spec)[self.index]
        indexes = {r: self.package / "inputs" / (r + ".json") for r in RECIPES}
        manifest, files, pins = choose(
            self.root,
            sources,
            indexes,
            self.spec["parks"],
            self.spec["teachers"],
            self.item["limit"],
            cell=cell,
        )
        check_selection(manifest, cell, lost)
        require(
            self.index or self.spec["preview"] == manifest,
            "laptop and rig plans differ",
        )
        return manifest, files, pins, sorted(reserved)

    def preflight(self, prior):
        from v4_reclaim import durable_auth

        self.rig.idle(self.holds)
        self.free_paths(fresh=False)
        handoff = sealed(prior[-1])
        source = handoff.parent.parent / IMAGE
        require(
            sha(regular(source)) == IMAGE_SHA
            and sha(regular(self.pilot / "five-ms-candidate/deployed.bin"))
            == STOCK_SHA,
            "firmware input differs",
        )
        pin = self.spec["selector_qualification_sha256"]
        require(
            sha(regular(self.selector / "qualification/qualification.json")) == pin
            and read(self.selector / "review-complete.json")["reviewed_sha256"] == pin,
            "selector evidence or review changed",
        )
        for ref in self.spec["parks"].values():
            regular(Path(ref["park_reference"]))
            require(
                Path(ref["display_cadence_qualification"]).is_dir(),
                "cadence unavailable",
            )
        require(
            self.gui.is_dir()
            and self.python.is_file()
            and (self.pilot / "deps").is_dir()
            and (self.rig.evidence / "M1-SELECTORS-20261129/deps").is_dir()
            and os.access(self.rig.home / ".local/bin/rclone", os.X_OK),
            "runtime missing",
        )
        status = subprocess.run(
            ["/bin/launchctl", "print", "system/com.trueskate.remotexpc-tunnel"],
            timeout=10,
            capture_output=True,
            check=False,
        )
        require(
            status.returncode == 0 and b"state = running" in status.stdout,
            "root recording tunnel not running",
        )
        if self.spec["reclamation"] == "reclaim":
            durable_auth(self.rig.home)
        self.rig.free(13 * GIB)
        chosen = self.candidate(prior)
        self.rig.free(start_reserve(len(chosen[2])))
        return chosen

    def stage(self, prior):
        require(
            not os.path.lexists(self.directory / "dispatch.json"),
            "never re-dispatch a started cycle",
        )
        from v4_services import ready

        require(
            ready(self.rig, read(self.directory.parent / "started.json")["deadline"]),
            "WebDriverAgent and helper checks required through the campaign deadline",
        )
        manifest, files, pins, reserved = self.preflight(prior)
        if "identity" in self.spec:
            from v4_identity_play import installed

            installed(self.rig, self.spec)
        self.own(self.root)
        for folder in (
            self.desk,
            self.capture,
            self.root / "logs",
            (self.root / IMAGE).parent,
        ):
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            require(folder.resolve(strict=True) == folder, "aliased collector")
        archive = self.root / "release.tar.gz"
        require(
            write(archive, regular(self.package / "release.tar.gz").read_bytes())
            == self.spec["archive_sha256"]
            and install(archive, self.spec["archive_sha256"], self.root / "release")
            == self.spec["files"],
            "collector release changed",
        )
        require(
            not any(
                os.path.lexists(p)
                for p in (
                    self.capture / "campaign.json",
                    self.desk / "gui-started.json",
                    self.root / "batch-01",
                    self.desk / "result.json",
                )
            ),
            "unexpected physical history",
        )
        previous = prior[-1]
        handoff = sealed(previous)
        require(
            write(
                self.root / IMAGE, regular(handoff.parent.parent / IMAGE).read_bytes()
            )
            == IMAGE_SHA,
            "candidate changed",
        )
        write(self.root / "decode-threads", b"2\n")
        for name, item in [
            ("teachers", self.spec["teachers"]),
            ("park-inputs", self.spec["parks"]),
            ("previous-result", previous["collector"]),
            ("storage-handback", previous["storage"]),
        ]:
            write(self.desk / (name + ".json"), item)
        extra = {}
        from v4_guard_stop import active
        from v4_preflight import withheld_ids

        exported = active(self)
        if self.spec.get("rolling_pair"):
            extra["rolling_pair"] = True
            if self.index == 0 and not exported and self.spec.get("previous_setup"):
                extra["scene_retry"] = self.spec["previous_setup"]["scene_retry"]
        # Every V4 runner now serves the light foreground read.
        extra["identity_check"] = True
        if exported:
            extra["withheld"] = exported
        elif self.index == 0 and withheld_ids(self.spec):
            from v4_device.withheld import reference

            extra["withheld"] = reference(self)
        pause = write(self.capture / "PAUSE", (STAGED + "\n").encode())
        return dict(
            owner=self.owner,
            release_commit=self.spec["commit"],
            release_tar_sha256=self.spec["archive_sha256"],
            selector_root=str(self.selector),
            selector_qualification_sha256=self.spec["selector_qualification_sha256"],
            prior_handoff=str(handoff),
            prior_tranche=previous["tranche"],
            reserved_ids=reserved,
            manifest_sha256=materialize(self.root, manifest, files, pins),
            plans=pins,
            target=sum(q["clips"] for q in manifest["quotas"]),
            closure="closed-v" + self.name.removeprefix("round"),
            pause_sha256=pause,
            **extra,
        )

    def acquire(self, base, deadline):
        require(
            deadline - time.time() >= CLOSE_RESERVE_S + MIN_PHYSICAL_S,
            "campaign time too short for another capture",
        )
        lease = Lease(self.rig, self.desk, self.holds)
        # A separate allowance to return to stock and settle the finite work.
        row = lease.acquire(
            self.owner, "V4 bounded capture, settlement and closure", 240
        )
        try:
            end = min(time.time() + 120 * 60, deadline - CLOSE_RESERVE_S)
            if "withheld" in base:
                end = min(end, base["withheld"]["physical_deadline"])
                require(end - time.time() >= 600, "original physical window expired")
            booking = dict(
                base, token=row["v4_token"], until=row["until"], physical_deadline=end
            )
            pin = write(self.desk / "booking.json", booking)
            lease.guard()
            write(
                self.directory / "dispatch.json",
                {"booking": pin, "token": row["v4_token"], "utc": utc()},
            )
        except BaseException:
            lease.release("Controller stopped before invoking the GUI")
            raise
        return lease, pin

    def supervise(self, lease, pin):
        lease.guard()
        require(sha(regular(self.desk / "booking.json")) == pin, "changed booking")
        replace(
            self.desk / "supervision.json",
            {"time": time.time(), "token": lease.row["v4_token"], "booking": pin},
        )

    def gui_command(self):
        env = environment(self.rig)
        release = self.root / "release"
        paths = [
            release / "scripts/ops",
            release / "src",
            self.pilot / "deps",
            self.rig.evidence / "M1-SELECTORS-20261129/deps",
        ]
        env.update(
            PYTHONPATH=os.pathsep.join(map(str, paths)),
            TRUESKATE_STOCK_WITNESS_CACHE=str(
                self.rig.evidence / "M1-RECURSIVE-ROUND2-20261207/stock-witness-cache"
            ),
            TRUESKATE_LAZY_SCOPE_GRIDS="1",
            TRUESKATE_V4_EARLY_PHASE_CHECK="1",
            TRUESKATE_SPLIT_ROUND_MEMO="1",
            TRUESKATE_COMPACT_UNIQUE_CHECKS="1",
            TRUESKATE_ROUND_BINDING_MEMO=str(self.capture / ".round-binding-memo"),
            TRUESKATE_NATIVE_DECODE_CACHE=str(self.rig.runtime / "native-decode-cache"),
        )
        return list(
            map(
                str,
                [
                    "/usr/bin/open",
                    "-W",
                    "-n",
                    self.gui,
                    "--stdout",
                    self.root / "logs/controller.stdout",
                    "--stderr",
                    self.root / "logs/controller.stderr",
                    "--args",
                    "/usr/bin/env",
                    *(k + "=" + v for k, v in env.items()),
                    self.python,
                    "-Bu",
                    release / "scripts/ops/v4_device/collect.py",
                ],
            )
        )

    def collector_result(self):
        from supervise_recursive_bulk import restore_verified
        from v4_storage import check_closed

        event = read(self.directory / "dispatch.json")
        book = read(self.desk / "booking.json", event["booking"])
        require(
            book["token"] == event["token"]
            and book["owner"] == self.owner
            and book["release_commit"] == self.spec["commit"],
            "dispatch identity changed",
        )
        quiet(self.root)
        local = read(self.desk / "result.json")
        status = local["status"]
        batch = self.root / "batch-01"
        require(
            local["token"]
            == book["token"]
            == read(self.desk / "gui-started.json")["token"]
            and local["collector_release_commit"] == book["release_commit"]
            and local["safe_to_release"] is True
            and read(self.desk / "status.json") == status,
            "unproven physical exit",
        )
        regular(self.capture / "PAUSE")
        with ExitStack() as stack:
            for name in (
                "campaign.lock",
                "offline-label-worker.lock",
                "attachment-transition.lock",
            ):
                lock = self.capture / name
                if os.path.lexists(lock) or local["handoff"]:
                    stack.enter_context(locked(lock, existing=True))
            if status["stage"] in ("preflight", "bind", "heal"):
                require(
                    not any(
                        os.path.lexists(batch / x)
                        for x in ("wrapper.log", "restore-transaction")
                    )
                    and local["error"]
                    and not local["handoff"],
                    "unexpected physical attempt",
                )
            else:
                require(
                    restore_verified(
                        batch / "restore.json", batch / "restore-clock.json"
                    )
                    == status["restoration"],
                    "stock firmware or disarm unconfirmed",
                )
                worker = (
                    batch
                    / "restore-transaction/persistent-label-worker/worker-status.json"
                )
                if os.path.lexists(worker):
                    require(
                        read(worker)["status"] == "stopped",
                        "proof worker still running",
                    )
            if local["handoff"]:
                h = closed_result(local)
                require(
                    h["manifest_sha256"] == book["manifest_sha256"]
                    and local["reopened_loader_digest"] == h["bundle_digest"]
                    and h["progress"]["clips"] <= book["target"]
                    and set(h["reserved_ids"]) == set(book["plans"]),
                    "unverified collector closure",
                )
                check_closed(h)
            done = self.release_collector(book["token"])
        if status["stage"] == "heal" and not local.get("handoff"):
            from v4_preflight import WDA

            scene = self.root / "heals/before-batch/heal.json"
            if scene.is_file() and read(scene).get("error") == WDA:
                raise RuntimeError("WebDriverAgent failed before XR2 scene selection")
        if not local.get("handoff") or local.get("error"):
            from v4_guard_stop import ForegroundStop, candidate

            stopped = candidate(self, local)
            if stopped:
                raise ForegroundStop(stopped)
            raise RuntimeError(
                stop_reason(self.capture, status, book, error=local.get("error"))
            )
        result = dict(
            local, collector_evidence=str(self.desk), collector_released_at=done
        )
        write(self.directory / "collector-result.json", result)
        return result

    def release_collector(self, token):
        if os.path.lexists(self.desk / "released-marker"):
            return released(self.rig, self.desk, self.owner, token)
        lease = Lease(self.rig, self.desk, self.holds)
        lease.row = read(lease.record)
        require(
            lease.row["v4_token"] == token and lease.row["who"] == self.owner,
            "foreign collector",
        )
        lease.signature = regular(lease.owner_file).stat()
        return lease.release("Collector exited and physical safety checks passed")

    def storage_plan(self, result):
        h = closed_result(result)
        self.rig.idle(self.holds)
        self.own(self.proof)
        self.own(self.control)
        pins = {
            "collector": self.spec["commit"],
            "storage": self.spec["commit"],
            "park_profile": "round4",
            "collector_release_tar_sha256": self.spec["archive_sha256"],
            "collector_verifier_sha256": self.spec["files"],
        }
        identity = self.verifier / "STORAGE-RELEASE.json"
        archive = self.package / "release.tar.gz"
        if not os.path.lexists(identity):
            require(
                install(archive, self.spec["archive_sha256"], self.verifier)
                == self.spec["files"],
                "verifier changed",
            )
        pin = write(identity, pins)
        check_files(self.verifier, {**self.spec["files"], identity.name: pin})
        return write(
            self.control / "storage-plan.json",
            {
                "tranche": self.slug,
                "result_sha256": write(self.control / "collector-result.json", result),
                "release_sha256": pin,
                "recording_ids": h["recording_ids"],
                "sample": h["recording_ids"][0],
                "supervisor": {
                    "run": self.spec["run"],
                    "started_sha256": sha(
                        regular(self.directory.parent / "started.json")
                    ),
                },
            },
        )

    def storage_command(self, key, phase):
        require(phase in ("copy", "verify"), "unexpected Drive phase")
        mode = self.spec["reclamation"]
        command = "v4_storage.py" if phase == "copy" else "v4_reclaim.py"
        args = (
            ["copy"]
            if phase == "copy"
            else (
                ["--durable-auth-confirmed", "reclaim"]
                if mode == "reclaim"
                else ["retain"]
            )
        )
        env = dict(
            environment(self.rig),
            TRUESKATE_DRIVE_LAZY_SAMPLE="1",
            TRUESKATE_DRIVE_MEASURE_SAMPLE="1",
        )
        return list(
            map(
                str,
                [
                    self.python,
                    "-IBu",
                    self.verifier / "scripts/ops" / command,
                    "--control",
                    self.control,
                    "--plan-sha256",
                    key,
                    *args,
                ],
            )
        ), env

    def handback(self, result, key):
        receipt = read(self.proof / "storage-result.json")
        gate = read(self.proof / "storage-handback.json")
        h = check_release(result, gate, self.slug)
        owner = "codex drive-" + self.slug
        for row in (receipt, gate):
            require(
                Path(row["lease"]).name == row["lease"]
                and row["lease"] not in ("", ".", "..")
                and row["source_result_sha256"]
                == sha(regular(self.control / "collector-result.json"))
                and row["released_at"]
                == released(self.rig, self.proof / row["lease"], owner, row["token"]),
                "missing Drive release",
            )
        cloud = read(
            self.proof / gate["lease"] / "inventory.json", gate["cloud_sha256"]
        )
        require(
            receipt["recording_ids"] == h["recording_ids"]
            and gate["mode"] == self.spec["reclamation"]
            and gate["plan_sha256"] == key
            and gate["bundle_index_sha256"] == cloud["bundle_index_sha256"]
            and gate["trainable_clips"]
            == sum(r["trainable_clips"] for r in h["admitted"])
            and receipt["sample_restore"] == read(self.proof / "sample-restore.json")
            and (
                gate["mode"] == "retain"
                or gate["originals"]["files_absent"] == 2 * len(h["recording_ids"])
            ),
            "Drive handback incomplete",
        )
        require(
            datetime.fromisoformat(result["collector_released_at"])
            <= datetime.fromisoformat(receipt["released_at"])
            <= datetime.fromisoformat(gate["released_at"]),
            "inconsistent closure order",
        )
        return gate
