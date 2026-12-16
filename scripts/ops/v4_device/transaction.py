"""One recording per tunnel. Verify stock firmware even if collection is interrupted."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

from finalize_saved_batch import finish_saved
from fixed_scene_selector import qualified_profile
from round_batch_timing import DRAIN_S, SAFETY_S, batch_timing
from v4_capture_space import batch_room
from v4_runtime import append, require, utc, write
from xr2_timed_paths.run_comparison import connection

from v4_device.context import IMAGE_SHA, PILOT, QUAL, active_root, guard
from v4_device.link import linked, probe


def capture_env(book=None):
    """Use ordinary WDA polls. Only the pinned booking can enable an extra shot."""
    env = dict(os.environ)
    env["TRUESKATE_V4_GAME_RETURN"] = "1"
    env.pop("TRUESKATE_WDA_FOREGROUND_TAKE", None)
    env.pop("TRUESKATE_WDA_FOREGROUND_TIMING_TAKE", None)
    env.pop("TRUESKATE_V4_ROLLING_SHOT", None)
    env.pop("TRUESKATE_V4_IDENTITY_CHECK", None)
    if book is not None and "rolling_pair" in book:
        require(
            book["rolling_pair"] is True
            and book["target"] == 73 and 1 <= len(book["plans"]) <= 3,
            "invalid rolling screenshot booking",
        )
        env["TRUESKATE_V4_ROLLING_SHOT"] = "1"
    if book is not None and "identity_check" in book:
        # The promoted XR2 runner serves this route (v4_services.REVISION).
        require(book["identity_check"] is True, "invalid foreground identity booking")
        env["TRUESKATE_V4_IDENTITY_CHECK"] = "1"
    return env


def take_timing(recording_minutes, tunnel_seconds, finish_at, opened_at=None, *,
                now=time.time, clock=time.monotonic):
    """Timing for one take started now, or None when no whole take fits before
    the deadline any more. A wait for the link, or a reopened tunnel, can use
    the time fits_after left for a take. The tunnel's lifetime runs from its
    opening (opened_at, on clock), so time already spent in it, such as a slow
    link polled on the same tunnel, also comes off the batch."""
    batch_timing(recording_minutes, tunnel_seconds)  # an unsupported configuration still raises
    remaining = finish_at - now() - 180
    if opened_at is not None:
        remaining = min(remaining, tunnel_seconds - DRAIN_S - SAFETY_S - (clock() - opened_at))
    try:
        return batch_timing(recording_minutes, tunnel_seconds, remaining_seconds=remaining)
    except ValueError:
        return None


def main():
    from serial.tools import list_ports

    a = argparse.ArgumentParser()
    for k in ("manifest", "capture-root", "restore-receipt", "restore-clock"):
        a.add_argument("--" + k, type=Path, required=True)
    a.add_argument("--minutes", type=int, required=True)
    a.add_argument("--recording-minutes", type=int, choices=(3,), required=True)
    a.add_argument("--tunnel-seconds", type=int, choices=(1800,), required=True)
    a.add_argument("--owner", required=True)
    args = a.parse_args()
    root = active_root()
    book = guard(root)
    pilot = root.parent / PILOT
    A = pilot / "inbound-load-and-pilot-01"
    release = root / "release"
    owner = book["owner"]
    require(
        args.owner == owner
        and args.capture_root == root / "captures"
        and args.manifest == root / "manifest.json"
        and args.restore_receipt == root / "batch-01/restore.json"
        and args.restore_clock == root / "batch-01/restore-clock.json"
        and 10 <= args.minutes <= 360,
        "unreviewed physical wrapper",
    )
    api = run_path(str(pilot / "workshop-pilot-group-cadence.py"), run_name="api")
    if shutil.disk_usage(args.capture_root).free < 54 * 1024**3:
        raise RuntimeError("insufficient free disk before firmware transaction")
    ledger0 = json.loads((args.capture_root / "campaign.json").read_text())
    round_receiver = Path(ledger0["round_epoch"]["receiver"])
    require(
        ledger0["round_epoch"]["candidate_sha256"] == IMAGE_SHA
        and not ledger0.get("pending_exports")
        and not ledger0["recordings"]
        and not ledger0["capture_failures"]
        and not ledger0.get("physical_epoch")
        and ledger0["retry_clean_faults"] == 3,
        "require a clean bound campaign",
    )
    txn = args.restore_receipt.parent / (args.restore_receipt.stem + "-transaction")
    txn.mkdir()
    ports = [x.device for x in list_ports.comports() if (x.vid, x.pid) == (0x2E8A, 0xC)]
    require(len(ports) == 1, "expected one debug probe")
    uart = ports[0]
    api["probe"](uart, txn / "original-preflight.json")
    api["verify_original"](txn)
    if "withheld" in book:
        from v4_device.withheld import charge

        ledger0 = charge(root, book, txn, lambda: guard(root))
    tag = (
        root.name.lower()
        + "-"
        + args.restore_receipt.parent.name
        + "-"
        + args.restore_receipt.stem
    )

    def flash(mode):
        with (txn / (mode + ".log")).open("x") as sink:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("firmware.py")),
                    mode,
                    tag + "-" + mode,
                ],
                timeout=220,
                check=True,
                stdout=sink,
                stderr=subprocess.STDOUT,
            )

    old = json.loads((A / "third-capture-transaction/command.json").read_text())
    opt = lambda k: old[old.index(k) + 1]
    selector = root.parent / QUAL
    profile = selector / "release/config/xr2_fixed_selector_round4.json"
    qual = selector / "qualification/qualification.json"
    state = root / "selector-state.json"
    qualified_profile(profile, qual)
    receivers = [
        round_receiver,
        A / "five-ms-physical-01/receiver-moving",
        A / "neutral-repeat-physical-01/receiver-moving",
        A / "five-ms-speed35-physical-01/receiver-moving",
    ]
    connection_args = SimpleNamespace(
        phone_ip=opt("--phone-ip"),
        tunnel_python=opt("--tunnel-python"),
        runner=opt("--runner"),
        rsd=None,
        device_id_file="/usr/local/libexec/trueskate/xr2.udid",
    )

    def measure(phase, **kw):
        append(txn / "events.jsonl", dict(utc=utc(), phase=phase, **kw))

    try:
        guard(root)
        measure("install")
        flash("install")
        print(
            "installed",
            (txn / "install.log").read_text().strip().splitlines()[-1],
            flush=True,
        )
        measure("usb")
        phone = txn / "phone"
        phone.mkdir()
        (phone / "connection").mkdir()
        with connection(connection_args, phone / "connection") as ep:
            z = subprocess.run(
                [
                    connection_args.tunnel_python,
                    str(
                        pilot.parent
                        / "XR2-INVERSE-CORPUS-20261128/replaykit-sign-01/phone-stock-cadence-22b/named_usb.py"
                    ),
                    ep[0],
                    str(ep[1]),
                    str(phone / "named-usb.json"),
                ],
                timeout=25,
                capture_output=True,
                text=True,
                check=False,
            )
            print("phone named Pico accessory proof", z.returncode, flush=True)
            if z.returncode:
                raise RuntimeError("no named XR USB accessory")
        time.sleep(3)
        api["probe"](uart, txn / "timed-preflight.json")
        forward = [
            "--retry-clean-faults",
            str(ledger0["retry_clean_faults"]),
            "--clips-per-recording",
            "4",
            "--repeat-short-windows",
            "--selected-only",
            "--frame-transform",
            "pyav-area-rgb24-128x288-v1",
            "--selector-profile",
            str(profile),
            "--selector-qualification",
            str(qual),
            "--selector-state",
            str(state),
            "--rig-owner",
            owner,
            "--phone-ip",
            opt("--phone-ip"),
            "--port",
            uart,
            "--tunnel-python",
            opt("--tunnel-python"),
            "--runner",
            opt("--runner"),
            "--marker-helper",
            opt("--marker-helper"),
            "--display-cadence-cache",
            str(selector / "diagnostic-cache"),
            "--touch-anchors",
            "--advisory-menu-check",
            "--cleanup-python",
            opt("--cleanup-python"),
            "--attachment-directory",
            "tmp/Attachments",
            "--continuous-clips-per-recording",
            "12",
            "--fast-admitted-resume",
            "--continuous-overlap-stride",
            "adaptive",
            "--continuous-overlap-cap",
            "20",
            "--native-codec",
            "hevc",
            "--pending-cross-cell",
            "--defer-exhausted-cells",
            "--plan-preflight-cache",
            str(args.capture_root / ".plan-preflight-cache"),
        ]
        cmd = [
            sys.executable,
            "-u",
            str(release / "scripts/ops/run_timed_pico_capture_ahead.py"),
            "--manifest",
            str(args.manifest),
            "--out",
            str(args.capture_root),
            "--state-dir",
            str(txn / "capture-ahead"),
            "--minutes",
            str(args.minutes),
            "--max-new-captures",
            "360",
            "--max-invocations",
            "720",
            "--nice",
            "19",
            "--worker-threads",
            "2",
            "--worker-pack",
        ]
        for receiver in receivers:
            cmd.extend(["--receiver", str(receiver)])
        cmd.extend(["--", *forward])
        (txn / "command-base.json").write_text(json.dumps(cmd))
        finish_at = min(book["physical_deadline"], time.time() + args.minutes * 60)
        label_control = txn / "persistent-label-worker"
        label_control.mkdir()
        label_token = uuid.uuid4().hex
        label_cmd = [
            sys.executable,
            "-u",
            str(release / "scripts/ops/deferred_label_worker.py"),
            "--manifest",
            str(args.manifest),
            "--out",
            str(args.capture_root),
            "--state-dir",
            str(label_control),
            "--deadline-epoch-s",
            str(finish_at),
            "--worker-token",
            label_token,
            "--nice",
            "19",
            "--worker-pack",
            "--proof-backlog",
            "24",
        ]
        for receiver in receivers:
            label_cmd.extend(["--receiver", str(receiver)])
        env = dict(os.environ)
        for key in (
            "TRUESKATE_CAPTURE_AHEAD_WORKER_THREADS",
            "TRUESKATE_NATIVE_DECODE_THREADS",
            "TRUESKATE_SWSCALE_THREADS",
        ):
            env[key] = "2"
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[key] = "1"
        with (label_control / "process.log").open("x") as log:
            label_proc = subprocess.Popen(
                label_cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
        until = time.monotonic() + 20
        while True:
            status = label_control / "worker-status.json"
            if (
                status.exists()
                and json.loads(status.read_text()).get("worker_token") == label_token
            ):
                break
            if label_proc.poll() is not None or time.monotonic() > until:
                raise RuntimeError("persistent label worker failed to start")
            time.sleep(0.1)
        budget = min(180, len(book["plans"])) - len(ledger0["capture_failures"])
        late_deadline = None
        for batch in range(1, budget + 1):
            remaining = finish_at - time.time()
            if remaining < 180 or (args.capture_root / "PAUSE").exists():
                break
            guard(root)
            room = batch_room(args.capture_root)
            if room == 0:
                print(
                    "Disk guard: closing before the next batch to reserve the free-space floor and training bundle",
                    flush=True,
                )
                break
            try:
                batch_timing(
                    args.recording_minutes,
                    args.tunnel_seconds,
                    remaining_seconds=remaining - 180,
                )
            except ValueError:
                break  # no complete take fits before this callback's deadline
            measure("tunnel", batch=batch)
            batchdir = txn / f"tunnel-batch-{batch:03d}"
            batchdir.mkdir()

            def fits_after(pause):
                """A whole take still fits if we wait this long first."""
                try:
                    batch_timing(args.recording_minutes, args.tunnel_seconds,
                                 remaining_seconds=finish_at - time.time() - pause - 180)
                except ValueError:
                    return False
                return True

            opened = []

            def open_tunnel(opening, batchdir=batchdir):
                conn = batchdir / ("connection" if opening == 1 else f"connection-{opening}")
                conn.mkdir()
                opened.append(time.monotonic())  # before the tunnel starts: its lifetime runs from here
                return connection(connection_args, conn)

            with linked(
                open_tunnel,
                lambda endpoint: probe(connection_args.tunnel_python, endpoint),
                lambda row, batchdir=batchdir: (batchdir / "link-check.json").write_text(json.dumps(row)),
                fits_after,
            ) as endpoint:
                # A wait for the link counts against this cycle's own deadline.
                timing = take_timing(args.recording_minutes, args.tunnel_seconds, finish_at, opened[-1])
                if timing is None:
                    # Close as at the deadline before a batch: no capture command, no take.
                    (batchdir / "deadline.json").write_text(json.dumps(
                        {"reason": "no whole take fits after the link check", "utc": utc()}))
                    print("Deadline: no whole take fits after the link check", flush=True)
                    late_deadline = batchdir
                    break
                run = list(cmd)
                (batchdir / "timing.json").write_text(json.dumps(timing))
                for key, value in (
                    ("--state-dir", batchdir / "capture-ahead"),
                    ("--minutes", timing["minutes"]),
                    ("--max-new-captures", min(1, room, timing["max_takes"])),
                    ("--max-invocations", 24),
                ):
                    run[run.index(key) + 1] = str(value)
                run[run.index("--") : run.index("--")] = [
                    "--physical-cutoff-minutes",
                    str(timing["cutoff_minutes"]),
                    "--defer-native-export",
                    "--proof-backlog",
                    "24",
                    "--label-worker-control",
                    str(label_control),
                    "--label-worker-token",
                    label_token,
                    "--native-drain-seconds",
                    "180",
                    "--native-handoff",
                    "--native-capacity-wait",
                ]
                run.extend(["--rsd", str(endpoint[0]), str(endpoint[1])])
                # Native pull/decode worker threads per batch (label worker stays 2 threads, both nice 19):
                dt = (
                    (root / "decode-threads").read_text().strip()
                    if (root / "decode-threads").exists()
                    else "2"
                )
                if dt != "2":
                    raise RuntimeError("V4 requires two native decode threads")
                run[run.index("--worker-threads") + 1] = dt
                (batchdir / "decode-threads.txt").write_text(dt + "\n")
                (batchdir / "command.json").write_text(json.dumps(run))
                guard(root)
                measure("capture", batch=batch)
                with (batchdir / "callback.log").open("x") as log:
                    done = subprocess.run(
                        run,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=capture_env(book),
                        check=False,
                    )
                control = batchdir / "capture-ahead"
                worker = json.loads((control / "supervisor.json").read_text())
                ledger = json.loads((args.capture_root / "campaign.json").read_text())
                (batchdir / "result.json").write_text(
                    json.dumps(
                        {
                            "status": worker["status"],
                            "reason": worker.get("reason"),
                            "attempts": worker.get("attempts"),
                            "returncode": done.returncode,
                        }
                    )
                )
                print(
                    "Deferred native batch",
                    batch,
                    worker["status"],
                    worker.get("reason"),
                    "attempts",
                    worker.get("attempts"),
                    flush=True,
                )
                if done.returncode or worker["status"] == "blocked":
                    raise RuntimeError(
                        "deferred physical callback stopped; original will be restored"
                    )
                if (
                    worker["status"] != "complete"
                    and worker.get("attempts", 0) == 0
                    and not ledger.get("pending_exports")
                ):
                    raise RuntimeError("deferred batch made no physical progress")
            measure("native", batch=batch)
            finish_saved(
                args.capture_root,
                args.manifest,
                control / "native-export-config.json",
                txn / "command-base.json",
                owner,
                batchdir / "fresh-native-connection",
            )
            measure("finalized", batch=batch)
            if worker["status"] == "complete":
                break
        if late_deadline is not None:
            # Every tunnel-batch holds a capture result. This one ran no capture, so
            # it leaves that series (after its tunnel closed) and the cycle reads as
            # one that met its deadline before a batch; its link evidence stays.
            late_deadline.rename(txn / late_deadline.name.replace("tunnel-batch", "link-deadline"))
    finally:
        try:
            if "label_control" in locals():
                (label_control / "STOP").touch()
        finally:
            try:
                try:
                    measure("restore")
                finally:
                    # A telemetry error must never suppress the return to stock.
                    flash("restore")
                    api["probe"](uart, args.restore_clock)
                    write(args.restore_receipt, {"restored": True})
                    print("Original image verified and disarmed", flush=True)
                measure("join-label-worker")
            finally:
                if "label_proc" in locals() and label_proc.wait(timeout=600) != 0:
                    raise RuntimeError(
                        "label worker exited with an error during handoff"
                    )
        measure("restored")


if __name__ == "__main__":
    main()
