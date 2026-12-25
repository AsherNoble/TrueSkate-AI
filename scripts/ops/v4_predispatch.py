"""Close a known selector-only refusal without retrying, changing the ledger or admitting it.

Any recorder trace, unknown file, process holding a campaign lock, fault cap,
different failure or ambiguous physical state requires inspection.
"""

from __future__ import annotations

import os
import re
from contextlib import ExitStack

from v4_runtime import locked, read, regular, require, sha, sync_dir, write

REFUSAL = "incomplete preflight; preserve evidence and verify fresh selector state before retry"
MENU = "reset menu text not verified"
STOPPED = "unreconciled partial physical capture; no capture-ahead: "
RID = re.compile(r"recursive-(v[23]-)?3m155-[0-9]{5,6}")


def inventory(folder):
    require(
        folder.resolve(strict=True) == folder and folder.is_dir(),
        "unsafe preflight directory",
    )
    files = {}
    for p in sorted(folder.rglob("*")):
        require(not p.is_symlink(), "linked preflight evidence")
        if p == folder / "scene-selection":
            require(p.is_dir(), "missing selection folder")
            continue
        name = p.relative_to(folder).as_posix()
        require(
            name
            in ("clock-menu-preflight.bin", "clock-menu-preflight.json", "events.jsonl")
            or re.fullmatch(r"scene-selection/[a-z0-9-]+\.png", name),
            "unexpected preflight evidence",
        )
        require(
            regular(p).stat().st_nlink == 1 and 0 < p.stat().st_size < 8 * 2**20,
            "invalid preflight file",
        )
        files[name] = sha(p)
    require(
        {"clock-menu-preflight.bin", "clock-menu-preflight.json", "events.jsonl"}
        <= files.keys()
        and len(files) <= 60
        and sum(name.endswith("-session-marker-menu.png") for name in files) == 1,
        "no isolated menu failure",
    )
    events = (folder / "events.jsonl").read_bytes().splitlines()
    require(len(events) == 1, "activity before preflight refusal")
    event = read(folder / "events.jsonl", files["events.jsonl"])
    require(
        event["event"] == "stopped" and event.get("error") == MENU,
        "different preflight stop",
    )
    return files


def check_manifest(manifest, capture, state, rid):
    require(
        RID.fullmatch(rid)
        and state["recordings"].get(rid) == REFUSAL
        and state.get("retry_clean_faults") == 3
        and not state.get("physical_epoch")
        and rid not in state.get("capture_failures", {})
        and not any(r["id"] == rid for r in state["pending_exports"])
        and state["manifest_sha256"] == sha(regular(manifest))
        and sum(row["id"] == rid for row in read(manifest)["recordings"]) == 1
        and capture == manifest.parent / "captures",
        "not a withheld preflight",
    )
    regular(capture / "PAUSE")


def preserved(manifest, capture, state, rid):
    check_manifest(manifest, capture, state, rid)
    archive = capture.parent / "batch-01/never-dispatched"
    proof = read(archive / "evidence.json")
    before = read(archive / "ledger-before.json", proof["ledger_before"])
    check_manifest(manifest, capture, before, rid)
    require(
        not os.path.lexists(capture / rid)
        and proof["id"] == rid
        and proof["error"] == MENU
        and proof["retry"] is False
        and proof["dispatch"] is False
        and proof["disposition"] == REFUSAL
        and proof["source"] == str(capture / rid)
        and proof["preserved"] == str(archive / rid)
        and proof["sha256"] == inventory(archive / rid),
        "unproven preflight archive",
    )
    return proof


def withhold(manifest, capture, transaction, owner, guard):
    """Called only after the wrapper exits, verified stock restore and worker shutdown."""
    from fixed_scene_selector import LEASE
    from run_timed_pico_capture_ahead import consecutive_fault_cap, rows_for
    from supervise_recursive_bulk import restore_verified

    root = capture.parent
    guard()
    require(
        transaction == root / "batch-01/restore-transaction"
        and read(root / "selector-state.json")["ready"] is False
        and LEASE.read_text().strip() == owner,
        "unexpected transaction, selector or lease",
    )
    restore_verified(
        transaction.parent / "restore.json", transaction.parent / "restore-clock.json"
    )
    require(
        read(transaction / "persistent-label-worker/worker-status.json")["status"]
        == "stopped",
        "label worker is active",
    )
    with ExitStack() as stack:
        for name in (
            "campaign.lock",
            "offline-label-worker.lock",
            "attachment-transition.lock",
        ):
            stack.enter_context(locked(capture / name, existing=True))
        ledger = regular(capture / "campaign.json")
        pin = sha(ledger)
        state = read(ledger, pin)
        (rid,) = [k for k, value in state["recordings"].items() if value == REFUSAL]
        check_manifest(manifest, capture, state, rid)
        require(
            not consecutive_fault_cap(capture, rows_for(manifest), state),
            "capture fault cap",
        )
        last = max(transaction.glob("tunnel-batch-*"))
        result = read(last / "result.json")
        supervisor = read(last / "capture-ahead/supervisor.json")
        config = supervisor["config"]
        forward = config["forward"]
        require(
            result["returncode"] == 1
            and config["manifest_sha256"] == state["manifest_sha256"]
            and forward.count("--rig-owner") == 1
            and forward[forward.index("--rig-owner") + 1] == owner
            and all(
                r["status"] == "blocked"
                and r["reason"] == STOPPED + rid
                and r["attempts"] == 0
                for r in (result, supervisor)
            ),
            "ambiguous dispatch or unexpected exit",
        )
        source = capture / rid
        archive = transaction.parent / "never-dispatched"
        if not os.path.lexists(source):
            return preserved(manifest, capture, state, rid)
        files = inventory(source)
        proof = {
            "id": rid,
            "disposition": REFUSAL,
            "error": MENU,
            "source": str(source),
            "preserved": str(archive / rid),
            "sha256": files,
            "ledger_before": pin,
            "retry": False,
            "dispatch": False,
        }
        archive.mkdir(mode=0o700, exist_ok=True)
        require(
            archive.resolve(strict=True) == archive
            and not os.path.lexists(archive / rid)
            and archive.stat().st_dev == source.stat().st_dev,
            "unsafe preservation destination",
        )
        write(archive / "ledger-before.json", ledger.read_bytes())
        write(archive / "evidence.json", proof)
        guard()
        require(sha(ledger) == pin and files == inventory(source), "preflight changed")
        source.rename(archive / rid)
        sync_dir(capture)
        sync_dir(archive)
        return preserved(manifest, capture, read(ledger, pin), rid)
