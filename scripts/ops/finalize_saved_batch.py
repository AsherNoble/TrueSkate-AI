"""Finalize stopped native exports after their capture tunnel has closed."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

from collect_timed_pico_capture import file_hash, load
from deferred_label_worker import MAX_BACKLOG, PENDING, manifest_rows
from finalize_deferred_native import DEVICE_ID_FILE, finalize, verify_deferred_finalization
from fixed_scene_selector import LEASE
from xr2_timed_paths.run_comparison import connection


def _idle_pair(capture, rows, quotas, rid, view, raw, labels):
    """A single saved export at the start of a fresh park/board block.

    An older worker pack may be awaiting ledger registration. It must
    already be complete. No physical or proof work may be in progress.
    """
    state = view["state"]
    pending = view["pending"]
    index = next(i for i, row in enumerate(rows) if row["id"] == rid)
    stamp = labels.get("heartbeat_epoch_s")
    if (type(stamp) not in (int, float) or not 0 <= time.time() - stamp <= 15
            or type(labels.get("pid")) is not int or labels["pid"] <= 0):
        return False
    if (index + 1 >= len(rows) or pending[-1]["id"] != rid
            or state.get("physical_epoch") or state.get("preflight_retry_recoveries")
            or labels.get("active_id") or labels.get("active_action")
            or raw.get("previous_raw") is not None
            or raw.get("stopped_attachments") != [raw["recording_uuid"]]):
        return False

    def cell(row):
        return row["park"], row["skateboard"]

    key = cell(rows[index])
    quota = [q["clips"] for q in quotas if cell(q) == key]
    if (len(quota) != 1 or type(quota[0]) is not int
            or quota[0] < 2 * pending[-1]["reserved_clips"]
            or cell(rows[index + 1]) != key or any(cell(r) == key for r in rows[:index])):
        return False
    # No earlier unassigned spare may be chosen instead of the next row.
    earlier = {r["id"] for r in rows[:index]}
    if set(state["recordings"]) != earlier | {rid}:
        return False
    waiting = {r["id"] for r in pending[:-1]}
    if view["ready"] != waiting:
        return False
    expected = {rid}
    for name in earlier:
        status = state["recordings"][name]
        if status == "quota filled":
            continue
        folder = capture / name
        if (labels.get("processed", {}).get(name) != "admitted"
                or not (folder / "worker-registration.json").is_file()
                or load(folder / "worker-registration.json").get("status") != "admitted"
                or not (folder / "admission.json").is_file()
                or load(folder / "admission.json").get("status") != "admitted"
                or not (folder / "labels.json").is_file()
                or load(folder / "clock-evidence.json").get("status") != "passed"):
            return False
        if name in waiting:
            if status != PENDING:
                return False
        elif status != "admitted":
            return False
        expected.add(name)
    if (view["folders"] != expected or set(labels.get("processed", {})) != expected - {rid}
            or any(p.parent.name not in expected for artifact in
                   ("start-intent.json", "recording.json", "raw-acquisition.json", "capture.json", "admission.json")
                   for p in capture.glob("*/" + artifact))):
        return False
    return True


def next_batch_movie(capture, manifest, control, owner, *, remaining_seconds, room, first_single=False,
                     idle_single=False):
    """Identify one verified saved movie for the next normal native worker.

    By default both tunnels take two recordings. A caller can instead request
    one handoff after the first single recording of a fresh tranche, with no
    other work pending and no park or board change. The transfer must already
    be complete. The separate idle_single mode also accepts earlier clean,
    fully processed recordings in other park/board blocks.
    None means drain the saved movie before another batch. The
    caller also drains it if the next batch is cancelled.
    """
    from run_timed_pico_capture_ahead import (
        HANDOFF, attached_label_worker, native_transferred, rows_for, snapshot,
    )

    if (type(first_single) is not bool or type(idle_single) is not bool
            or (first_single and idle_single)):
        raise ValueError("choose a supported native handoff mode")
    attempts = 1 if first_single or idle_single else 2
    capture, manifest, control = map(Path, (capture, manifest, control))
    if LEASE.read_text().strip() != owner:
        raise ValueError("lost collector lease before native handoff")
    if ((capture / "PAUSE").exists() or room < 2
            or not math.isfinite(remaining_seconds) or remaining_seconds < 1800):
        return None
    report = load(control / "supervisor.json")
    config = report["config"]
    identity = file_hash(manifest)
    if config["manifest_sha256"] != identity:
        raise ValueError("capture manifest changed before handoff")
    if (report.get("status") != "stopped" or report.get("reason") != HANDOFF
            or report["attempts"] != attempts or config["max_new_captures"] != attempts
            or config.get("worker_threads") != 2 or config.get("proof_backlog") != MAX_BACKLOG
            or any(config.get(k) is not True for k in
                   ("defer_native_export", "native_handoff", "native_capacity_wait", "worker_pack"))):
        return None
    result = load(control.parent / "result.json")
    if result != dict(status="stopped", reason=HANDOFF, attempts=attempts, returncode=0):
        raise ValueError("physical callback did not return a clean handoff")
    with (control / "offline-worker.lock").open("rb") as worker:
        fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
    calls = report["invocations"]
    if not calls or any(c["status"] != "returned" or c["returncode"] != 0 for c in calls):
        raise ValueError("incomplete physical callback before native handoff")
    rows = rows_for(manifest)
    view = snapshot(manifest, capture, rows, require_pack=True, allow_deferred=True,
                    max_pending=MAX_BACKLOG, per_cell_order=True)
    pending = view["pending"]
    reserved = sum(r["reserved_clips"] for r in pending)
    target = sum(r["clips"] for r in load(manifest)["quotas"])
    if (view["faults"] or len(pending) > 2 or len(view["native_pending"]) != 1
            or view["clips"] + reserved >= target
            or not any(row["id"] not in view["state"]["recordings"] for row in rows)):
        return None
    rid, = view["native_pending"]
    if (calls[-1]["new_capture_ids"] != [rid] or rid not in {r["id"] for r in pending}
            or view["state"]["recordings"].get(rid) != PENDING):
        raise ValueError("native handoff is not the last named reservation")
    folder = capture / rid
    if not native_transferred(folder) or (folder / "cleanup.json").exists():
        raise ValueError("incomplete transfer or cleanup already started")
    raw = load(folder / "raw-acquisition.json")
    proof = load(folder / "export.json")
    options = load(control / "native-export-config.json")
    if (options["rig_owner"] != owner or raw["rig_owner"] != owner
            or raw["attachment_directory"] != options["attachment_directory"]
            or proof["bytes"] <= 0 or file_hash(folder / "native.mp4") != proof["sha256"]):
        raise ValueError("saved native identity, ownership or bytes changed")
    labels = Path(config["label_worker_control"])
    if (labels / "STOP").exists():
        return None
    label_status = attached_label_worker(labels, config["label_worker_token"], identity, MAX_BACKLOG)
    if idle_single:
        if (type(report["attempts"]) is not int or type(config["max_new_captures"]) is not int
                or len(calls) != 1 or not _idle_pair(capture, rows, load(manifest)["quotas"], rid, view,
                                                    raw, label_status)):
            return None
        if (file_hash(manifest) != identity or LEASE.read_text().strip() != owner
                or load(capture / "campaign.json") != view["state"]):
            raise ValueError("manifest, campaign or collector lease changed during handoff")
        if ((capture / "PAUSE").exists() or (capture / "STOP").exists() or (labels / "STOP").exists()):
            return None
    if first_single:
        # This can happen at most once. A resumed or partially settled tranche
        # with earlier captures, even clean ones, must drain in the usual way.
        if (type(report["attempts"]) is not int or type(config["max_new_captures"]) is not int
                or len(calls) != 1 or len(rows) < 2 or rows[0]["id"] != rid or view["folders"] != {rid}
                or view["state"]["recordings"] != {rid: PENDING} or len(pending) != 1
                or view["state"].get("physical_epoch") or view["state"].get("preflight_retry_recoveries")
                or label_status.get("active_id") or label_status.get("active_action")
                or label_status.get("processed") != {} or raw.get("previous_raw") is not None
                or raw.get("stopped_attachments") != [raw["recording_uuid"]]):
            return None
        if any(p.parent != folder for name in ("start-intent.json", "recording.json", "raw-acquisition.json",
                                                "capture.json", "admission.json")
               for p in capture.glob("*/" + name)):
            return None
        quotas = load(manifest)["quotas"]
        if (not quotas or any(rows[0][k] != rows[1][k] or rows[0][k] != quotas[0][k]
                              for k in ("park", "skateboard"))
                or quotas[0]["clips"] < 2 * reserved or (capture / "PAUSE").exists()
                or (capture / "STOP").exists() or (labels / "STOP").exists()):
            return None
        if file_hash(manifest) != identity or LEASE.read_text().strip() != owner:
            raise ValueError("manifest or collector lease changed during handoff")
    return rid


def finish_saved(capture, manifest, config_path, base_path, owner, session):
    capture, manifest = Path(capture).resolve(), Path(manifest).resolve()
    state = load(capture/"campaign.json")
    identity = file_hash(manifest)
    if state["manifest_sha256"] != identity or LEASE.read_text().strip() != owner:
        raise ValueError("native finalization requires the original manifest and collector lease")
    rows = manifest_rows(manifest)
    ids = [row["id"] for row in state.get("pending_exports", [])]
    if (len(ids)>MAX_BACKLOG or len(ids)!=len(set(ids)) or not set(ids)<=rows.keys()
            or any(state["recordings"].get(rid)!=PENDING for rid in ids)):
        raise ValueError("native finalization needs exact pending campaign reservations")
    folders = [capture/rid for rid in ids if not (capture/rid/"capture.json").exists()]
    if not folders:
        return
    if len(folders)>2 or any(not (folder/"raw-acquisition.json").is_file() for folder in folders):
        raise ValueError("expected at most two stopped native acquisitions")

    config, command = load(config_path), load(base_path)
    if (config["rig_owner"] != owner or Path(command[command.index("--out")+1]).resolve() != capture
            or Path(command[command.index("--manifest")+1]).resolve() != manifest
            or command[command.index("--rig-owner")+1] != owner
            or command[command.index("--phone-ip")+1] != config["phone_ip"]
            or command[command.index("--tunnel-python")+1] != config["tunnel_python"]):
        raise ValueError("native export configuration differs from its capture command")
    args = SimpleNamespace(rsd=None, phone_ip=config["phone_ip"], runner=command[command.index("--runner")+1],
                           tunnel_python=config["tunnel_python"], device_id_file=config.get("device_id_file") or DEVICE_ID_FILE)
    Path(session).mkdir(exist_ok=False)
    os.environ.update(TRUESKATE_NATIVE_DECODE_THREADS="2", TRUESKATE_SWSCALE_THREADS="2")
    with connection(args, session) as endpoint:
        fresh = dict(config, rsd=list(map(str,endpoint)))
        for folder in folders:
            if (LEASE.read_text().strip()!=owner or file_hash(manifest)!=identity
                    or load(folder/"raw-acquisition.json")["rig_owner"]!=owner):
                raise ValueError("native export ownership changed")
            finalize(folder, fresh)
            verify_deferred_finalization(folder)
            print("Finalized stopped recording", folder.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("capture","manifest","native-config","command-base","connection-dir"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--owner",required=True)
    a=parser.parse_args()
    finish_saved(a.capture,a.manifest,a.native_config,a.command_base,a.owner,a.connection_dir)
