"""One bounded GUI-side V4 capture, paused settlement and closed training archive."""

import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

from close_v4_tranche import close
from collect_timed_pico_capture import file_hash, load, save
from fixed_scene_selector import LEASE, qualified_profile
from settle_v4_tranche import settle, verified_recovered_stop
from supervise_recursive_bulk import (
    campaign_progress,
    prequalified_input,
    restore_verified,
)
from trueskate_ai.collection.skateboards import PARKS, ROUND4_NEW_PARKS, quotas
from trueskate_ai.idm.timed_dataset import load_bundle
from v4_capture_space import batch_room
from v4_handback import check_release, check_settled
from v4_predispatch import REFUSAL, withhold
from v4_runtime import append, regular, require, utc, write
from xr2_timed_paths.frame_witness.cadence import qualify_diagnostic

from v4_device.context import STAGED, active_root
from v4_device.context import guard as supervised


def bind_env(qualification):
    """Skip RGB packing products only for short, already packed round smokes."""
    env = os.environ.copy()
    key = "TRUESKATE_NATIVE_DECODE_CACHE"
    if not env.get(key):
        return env
    # Without a writer the decoder stacks a second copy of the layouts.
    # Retain the usual bounded allocation for long or unknown inputs. This
    # hint never replaces recursive_round.bind's full qualification checks.
    try:
        summary = load(qualification)
        if summary["qualified"] is not True:
            return env
        for rel in (summary["stock_smoke"], *summary.get("additional_smokes", [])):
            pts = load(qualification.parent / rel / "native_pts.json")
            if not isinstance(pts, list) or not 2 <= len(pts) <= 3600:
                return env
    except (OSError, ValueError, KeyError, TypeError):
        return env
    del env[key]
    return env


def collect(root):
    controller = root / "controller"
    manifest = root / "manifest.json"
    capture = root / "captures"
    pause = capture / "PAUSE"
    run = root / "batch-01"
    book = load(controller / "booking.json")
    owner = book["owner"]
    profile_root = Path(book["selector_root"])
    expected = quotas(load(manifest)["quotas"])
    ops = root / "release/scripts/ops"
    status_path = controller / "status.json"
    transaction = run / "restore-transaction"

    def now():
        return datetime.now(UTC).isoformat()

    def guard(paused=True):
        if supervised(root, paused=paused) != book:
            raise RuntimeError("booking changed")

    def stage(result, name):
        result["status"].update(
            stage=name,
            utc=now(),
            free_gib=round(shutil.disk_usage(root).free / 2**30, 2),
        )
        save(status_path, result["status"])
        append(
            controller / "events.jsonl",
            {"utc": utc(), "phase": name, "free_gib": result["status"]["free_gib"]},
        )

    def logged(name, *args, env=None):
        with (run / name).open("x") as output:
            return subprocess.run(
                [sys.executable, "-u", *map(str, args)],
                stdout=output,
                stderr=subprocess.STDOUT,
                check=False,
                env=env,
            ).returncode

    def verify_inputs():
        guard()
        if regular(pause).read_text().strip() != STAGED:
            raise RuntimeError("staging pause changed")
        prior = load(Path(book["prior_handoff"]))
        gate = load(controller / "storage-handback.json")
        if prior != check_release(
            load(controller / "previous-result.json"), gate, book["prior_tranche"]
        ):
            raise ValueError("previous closed handoff or release differs")
        check_settled(
            prior,
            Path(prior["manifest"]).read_bytes(),
            (Path(prior["capture"]) / "campaign.json").read_bytes(),
        )
        rows = load(manifest)["recordings"]
        if not 0 < sum(expected.values()) == book["target"] <= 1500 or len(PARKS) != 10:
            raise ValueError("invalid finite tranche or park profile")
        if set(book["reserved_ids"]).intersection(r["id"] for r in rows):
            raise ValueError("a prior reservation was reused")
        if any(
            file_hash(Path(r["plan"])) != book["plans"][r["id"]]
            or not r["retain_recut_frames"]
            for r in rows
        ):
            raise ValueError("plan differs from prepared inputs")
        if file_hash(root / "release.tar.gz") != book["release_tar_sha256"]:
            raise ValueError("collector release archive changed")
        if shutil.disk_usage(root).free < 56 * 2**30:
            raise RuntimeError("free disk cannot cover recording and pack")
        qualified_profile(
            profile_root / "release/config/xr2_fixed_selector_round4.json",
            profile_root / "qualification/qualification.json",
        )
        inputs = load(controller / "park-inputs.json")
        if any(
            set(inputs[r["park"]])
            != {"park_reference", "display_cadence_qualification"}
            or any(r[k] != v for k, v in inputs[r["park"]].items())
            for r in rows
        ):
            raise ValueError("a manifested park lacks exact diagnostic identity")
        distinct = set()
        for park in dict.fromkeys(r["park"] for r in rows):
            paths = inputs[park]
            if park not in ROUND4_NEW_PARKS:
                # The established parks have the ordinary historical cadence gate in every physical preflight.
                continue
            _, evidence = prequalified_input(
                controller / "park-inputs.json",
                park,
                paths,
                Path(paths["park_reference"]),
                profile_root / "diagnostic-cache",
                qualify_diagnostic,
            )
            uid = evidence["qualification"]["recording_uuid"]
            if uid in distinct:
                raise ValueError("duplicate cadence recording identity")
            distinct.add(uid)
        if not (profile_root / "review-complete.json").is_file():
            raise ValueError("fixed selector visual review incomplete")
        if (
            file_hash(profile_root / "qualification/qualification.json")
            != book["selector_qualification_sha256"]
        ):
            raise ValueError("reviewed selector proof changed")
        return rows

    def main():
        result = {
            "token": book["token"],
            "status": {"status": "blocked", "progress": None, "restoration": None},
            "safe_to_release": True,
            "handoff": None,
            "pack_error": None,
            "error": None,
            "collector_release_commit": book["release_commit"],
        }
        try:
            write(
                controller / "gui-started.json",
                {"pid": os.getpid(), "token": book["token"], "utc": utc()},
            )
            stage(result, "preflight")
            rows = verify_inputs()
            run.mkdir(exist_ok=False)
            stage(result, "bind")
            qualification = (
                root.parent
                / "M1-RECURSIVE-ROUND2-20261207/qualification-06/summary.json"
            )
            if logged(
                "bind.log",
                ops / "recursive_round.py",
                "bind",
                "--manifest",
                manifest,
                "--run-root",
                capture,
                "--qualification",
                qualification,
                "--retry-clean-faults",
                "3",
                env=bind_env(qualification),
            ):
                raise RuntimeError("round binding failed")
            prior = campaign_progress(manifest, capture, expected)
            if (
                not prior["smoke"]
                or prior["recordings"] != 0
                or prior["stop"] is not None
            ):
                raise RuntimeError("round binding not ready")
            approvals = root / "release/config/deck-check-approvals.json"
            if approvals.is_file():
                # Agent deck approvals ship with the pinned release and apply to every cycle.
                shutil.copyfile(approvals, capture / approvals.name)
            guard()
            if regular(pause).read_text().strip() != STAGED:
                raise RuntimeError("operator changed the staging pause")
            if batch_room(capture) < 1:
                raise RuntimeError("insufficient room for a complete take")
            stage(result, "heal")
            require(
                file_hash(pause) == book["pause_sha256"], "unexpected staging pause"
            )
            pause.unlink()
            guard(False)
            if logged(
                "heal.log",
                Path(__file__).with_name("scene.py"),
                "before-batch",
                book.get("withheld", {}).get("id", rows[0]["id"]),
                manifest,
            ):
                raise RuntimeError("scene selection failed")
            guard(False)
            minutes = min(
                360, math.floor((book["physical_deadline"] - time.time()) / 60)
            )
            if minutes < 10 or pause.exists():
                raise RuntimeError("insufficient physical time or operator pause")
            stage(result, "collect")
            result["safe_to_release"] = False
            rc = logged(
                "wrapper.log",
                Path(__file__).with_name("transaction.py"),
                "--manifest",
                manifest,
                "--capture-root",
                capture,
                "--minutes",
                minutes,
                "--owner",
                owner,
                "--recording-minutes",
                "3",
                "--tunnel-seconds",
                "1800",
                "--restore-receipt",
                run / "restore.json",
                "--restore-clock",
                run / "restore-clock.json",
            )
            held = os.path.lexists(pause)
            if not held:
                pause.touch(exist_ok=False)
            result["status"]["wrapper_returncode"] = rc
            result["status"]["restoration"] = restore_verified(
                run / "restore.json", run / "restore-clock.json"
            )
            guard()
            label_worker = transaction / "persistent-label-worker/worker-status.json"
            if label_worker.exists() and load(label_worker).get("status") != "stopped":
                raise RuntimeError("offline proof worker did not stop cleanly")
            result["safe_to_release"] = True
            if held:
                result["status"]["operator_hold"] = True
                raise RuntimeError("collector control pause encountered")
            if rc:
                stage(result, "verify-stop")
                if REFUSAL in load(capture / "campaign.json")["recordings"].values():
                    result["never_dispatched"] = withhold(
                        manifest, capture, transaction, owner, guard
                    )
                else:
                    result["physical_stop"] = verified_recovered_stop(
                        manifest, capture, transaction, owner
                    )
            stage(result, "settle")
            settle(
                manifest,
                capture,
                transaction / "command-base.json",
                owner,
                run / "settlement",
            )
            progress = campaign_progress(manifest, capture, expected)
            result["status"]["progress"] = progress
            if progress["stop"] is not None or not progress["smoke"]:
                raise RuntimeError("campaign stop requires operator review")
            guard()
            if not progress["clips"]:
                raise RuntimeError("no admitted clips for handoff")
            stage(result, "close")
            destination = root / book["closure"]
            try:
                h = close(
                    manifest,
                    capture,
                    destination,
                    load(controller / "teachers.json"),
                    run / "restore.json",
                    run / "restore-clock.json",
                    owner,
                )
                ledger = load(capture / "campaign.json")
                if (
                    load(destination / "handoff.json") != h
                    or h["progress"] != progress
                    or ledger["pending_exports"]
                    or h["ledger_sha256"] != file_hash(capture / "campaign.json")
                    or h["manifest_sha256"] != book["manifest_sha256"]
                    or {r for r, v in ledger["recordings"].items() if v == "admitted"}
                    != set(h["recording_ids"])
                ):
                    raise ValueError("closed batch disagrees with settled admissions")
                guard()
                check_settled(
                    h, manifest.read_bytes(), (capture / "campaign.json").read_bytes()
                )
                reopened = load_bundle(destination / "bundle/bundle.json")[0]
                require(
                    reopened == h["bundle_digest"], "reopened bundle digest changed"
                )
                result["reopened_loader_digest"] = reopened
                result["handoff"] = h
            except Exception as exc:
                result["pack_error"] = repr(exc)
                raise
            result["status"]["status"] = "finished"
        except Exception as exc:
            result["error"] = repr(exc)
            traceback.print_exc()
        finally:
            if not os.path.lexists(pause):
                pause.touch(exist_ok=False)
            try:
                if (
                    not LEASE.samefile(controller / "owner")
                    or LEASE.read_text().strip() != owner
                ):
                    raise RuntimeError("collector no longer owns the physical lease")
            except (OSError, RuntimeError) as exc:
                result.update(safe_to_release=False, handoff=None, error=repr(exc))
                result["status"]["status"] = "blocked"
            stage(result, result["status"]["stage"])
            write(controller / "result.json", result)
        print(json.dumps(result["status"]), flush=True)
        return int(bool(result["error"]))

    return main()


if __name__ == "__main__":
    sys.exit(collect(active_root()))
