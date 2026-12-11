"""Finalize stopped native exports after their capture tunnel has closed."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from collect_timed_pico_capture import file_hash, load
from deferred_label_worker import MAX_BACKLOG, PENDING, manifest_rows
from finalize_deferred_native import DEVICE_ID_FILE, finalize, verify_deferred_finalization
from fixed_scene_selector import LEASE
from xr2_timed_paths.run_comparison import connection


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
