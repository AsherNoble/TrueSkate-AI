"""Finish named exports from a paused V4 batch using its ordinary offline worker and admission callback."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from collect_timed_pico_capture import file_hash, load
from deferred_label_worker import MAX_BACKLOG, choose_work, finish_choice, manifest_rows
from fixed_scene_selector import LEASE
from run_timed_pico_capture_ahead import CONCURRENT_FAULT, CONTROLLED


def verified_recovered_stop(manifest, capture, transaction, owner):
    """Verify a cleanly withheld last take before settling its earlier exports offline."""
    if not (capture/"PAUSE").is_file() or LEASE.read_text().strip() != owner:
        raise ValueError("recovery requires the paused collector lease")
    return recovered_stop_evidence(manifest, capture, transaction, owner)


def recovered_stop_evidence(manifest, capture, transaction, owner):
    """Read-only proof check. Never acquires, releases or acts under a lease."""
    from recover_timed_capture_retry import failed_capture_evidence
    from run_timed_pico_capture_ahead import consecutive_fault_cap, rows_for, snapshot

    if not (capture/"PAUSE").is_file():
        raise ValueError("recheck requires a paused campaign")
    batches = sorted(transaction.glob("tunnel-batch-*"))
    if not batches:
        raise ValueError("no physical batch to reconcile")
    batch = batches[-1]
    result = load(batch/"result.json")
    supervisor = load(batch/"capture-ahead/supervisor.json")
    config = supervisor["config"]
    if (result.get("returncode") != 2 or config["manifest_sha256"] != file_hash(manifest)
            or not supervisor["invocations"]
            or any(r.get("status") != "blocked" or r.get("reason") != CONCURRENT_FAULT for r in (result, supervisor))):
        raise ValueError("unexpected physical stop requires inspection")
    last = supervisor["invocations"][-1]
    if (last["status"] != "returned" or last["returncode"] != 0 or len(last["new_capture_ids"]) != 1):
        raise ValueError("last physical callback did not identify one recovered take")
    rid, = last["new_capture_ids"]
    rows = rows_for(manifest)
    # Reject every unresolved capture and any movie still waiting for native finalization.
    view = snapshot(manifest, capture, rows, max_pending=MAX_BACKLOG)
    state = view["state"]
    if consecutive_fault_cap(capture, rows, state):
        raise ValueError("consecutive hardware fault cap requires operator review")
    disposition = "failed capture; recovered clean; permanently withheld"
    if (rid not in view["faults"] or state["recordings"].get(rid) != disposition
            or any(row["id"] == rid for row in view["pending"])):
        raise ValueError("stopped take is not permanently withheld")
    row, = [row for row in rows if row["id"] == rid]
    folder = capture/rid
    proof_path = folder/"retry-recovery/proof.json"
    proof = load(proof_path)
    if (proof.get("status") != "clean-failed-capture"
            or file_hash(proof_path) != state["capture_failures"][rid]["proof_sha256"]):
        raise ValueError("missing or changed clean capture recovery proof")
    forward = config["forward"]

    def option(name):
        if forward.count(name) != 1:
            raise ValueError("expected one capture option " + name)
        return forward[forward.index(name) + 1]

    if option("--rig-owner") != owner or int(option("--retry-clean-faults")) != state["retry_clean_faults"]:
        raise ValueError("capture owner or fault cap changed")
    identity = failed_capture_evidence(
        folder, row["park"], row["skateboard"], Path(option("--selector-profile")),
        Path(option("--selector-qualification")), rig_owner=owner,
        attachment_directory=option("--attachment-directory"))
    if any(proof[key] != value for key, value in identity.items()):
        raise ValueError("recovery proof differs from stopped recording")
    return dict(recording=rid, reason=CONCURRENT_FAULT, disposition=disposition, proof_sha256=file_hash(proof_path))


def _reject_unresolved_rows(manifest, capture):
    """Check *all* named folders before any worker, callback or empty-queue return.

    An independent worker can have a final negative clock proof while a later
    selector is still incomplete. Never settle the former past the latter.
    Existing owner, stop, proof, admission and closure checks are still required.
    """
    from run_timed_pico_capture_ahead import snapshot

    rows = list(manifest_rows(manifest).values())
    ledger = capture / "campaign.json"
    previous = file_hash(ledger)
    state = load(ledger)
    for row in rows:
        folder = capture / row["id"]
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError("invalid settlement recording directory")
    reserved = {r["id"] for r in state["pending_exports"]}
    if not reserved <= {r["id"] for r in rows} or any(
            not (capture / rid / "capture.json").is_file() for rid in reserved):
        raise ValueError("pending backlog contains an unknown or unfinished native recording")
    view = snapshot(manifest, capture, rows, max_pending=MAX_BACKLOG)
    if view["state"] != state:
        raise ValueError("campaign changed during settlement preflight")
    for rid, disposition in state["recordings"].items():
        if disposition == "quota filled" and rid not in view["folders"]:
            continue
        if (disposition.startswith("incomplete preflight") and rid not in view["folders"] and
                (capture.parent / "batch-01/never-dispatched/evidence.json").is_file()):
            from v4_predispatch import preserved
            preserved(manifest, capture, state, rid)
            continue
        if rid not in view["folders"] or disposition.startswith("incomplete preflight") or (
                disposition.startswith("incomplete selection") or disposition == "quota filled"):
            raise ValueError("unresolved settlement disposition")
    for rid, failure in state.get("capture_failures", {}).items():
        if (rid not in view["folders"] or rid in reserved or
                state["recordings"].get(rid) != "failed capture; recovered clean; permanently withheld"):
            raise ValueError("unresolved settlement fault")
        folder = capture / rid
        proof = folder / "retry-recovery" / "proof.json"
        if ((folder / "capture.json").exists() or proof.resolve() != proof or not proof.is_file()
                or failure.get("status") != "permanently withheld"
                or file_hash(proof) != failure.get("proof_sha256")
                or load(proof).get("status") != "clean-failed-capture"):
            raise ValueError("failed capture proof changed before settlement")
    if file_hash(ledger) != previous:
        raise ValueError("campaign changed during settlement preflight")


def settle(manifest, capture, command_file, owner, audit):
    from campaign_worker_registration import pack_reserved
    from finalize_deferred_native import verify_deferred_finalization
    from xr2_timed_paths.export_game_labels import publish

    manifest, capture = Path(manifest).resolve(), Path(capture).resolve()
    ledger = capture / "campaign.json"
    identity = file_hash(manifest)

    def guard():
        if not (capture/"PAUSE").exists() or LEASE.read_text().strip() != owner:
            raise ValueError("settlement requires a paused campaign and its collector lease")
        if file_hash(manifest) != identity or load(ledger)["manifest_sha256"] != identity:
            raise ValueError("campaign manifest or ledger identity changed")
        _reject_unresolved_rows(manifest, capture)

    guard()
    recheck_quotas = None
    if not load(ledger).get("pending_exports"):
        from supervise_recursive_bulk import CampaignQuotaReconciliation, campaign_progress
        from trueskate_ai.collection.skateboards import quotas
        recheck_quotas = quotas(load(manifest)["quotas"])
        try:
            campaign_progress(manifest,capture,recheck_quotas)
        except CampaignQuotaReconciliation:
            # An interrupted physical callback may have counted only the early
            # rows of a ledger that still retains all later admitted statuses.
            # Re-run its ordinary ordered admission below with recording paused.
            pass
        else:
            guard()
            return
    command = load(command_file)
    boundary = command.index("--")
    base, forwarded = command[:boundary], command[boundary+1:]
    if (Path(base[2]).name != "run_timed_pico_capture_ahead.py"
            or Path(base[base.index("--manifest")+1]).resolve() != manifest
            or Path(base[base.index("--out")+1]).resolve() != capture
            or forwarded[forwarded.index("--rig-owner")+1] != owner
            or any(arg.partition("=")[0] in CONTROLLED for arg in forwarded)):
        raise ValueError("capture command does not match the closing batch")
    receivers = [Path(base[i+1]) for i,arg in enumerate(base) if arg=="--receiver"]
    if not receivers or not all(p.is_dir() for p in receivers):
        raise ValueError("original calibrated receivers are unavailable")
    audit.mkdir(exist_ok=False)
    with ExitStack() as locks:
        for name in ("campaign.lock", "offline-label-worker.lock"):
            lock = locks.enter_context((capture/name).open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        reserved = [row["id"] for row in load(ledger)["pending_exports"]]
        rows = manifest_rows(manifest)
        if (len(reserved)>MAX_BACKLOG or not set(reserved)<=rows.keys() or
                any(not (capture/rid/"capture.json").is_file() for rid in reserved)):
            raise ValueError("pending backlog contains an unknown or unfinished native recording")
        (audit/"ledger-before.json").write_bytes(ledger.read_bytes())
        # Each completed native capture needs at most one publish and one pack.
        import cv2
        cv2.setNumThreads(2)
        os.environ.update(TRUESKATE_NATIVE_DECODE_THREADS="2", TRUESKATE_SWSCALE_THREADS="2")
        for _ in range(2*len(reserved)+1):
            guard()
            chosen = choose_work(manifest,capture,rows,identity,MAX_BACKLOG,pack_pending=True)
            if chosen is None:
                break
            print("Settling", chosen[0], chosen[-1], flush=True)
            finish_choice(manifest,capture,identity,chosen,receivers,publish_fn=publish,
                          pack_fn=pack_reserved,verify_final=verify_deferred_finalization)
        else:
            raise RuntimeError("bounded offline queue did not settle")
    # The callback takes the campaign lock itself. PAUSE stays present throughout.
    guard()
    program = Path(__file__).with_name("run_timed_pico_campaign.py")
    args = [sys.executable, "-u", str(program), "--manifest", str(manifest), "--out", str(capture),
            "--pending-exports", str(MAX_BACKLOG), "--max-captures", "1", "--minutes", "10",
            *forwarded, "--defer-native-export", "--pending-worker-pack", "--admission-only"]
    with (audit/"admission.log").open("x") as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    guard()
    if load(ledger).get("pending_exports"):
        raise RuntimeError("ordered admission left pending exports")
    if recheck_quotas is not None:
        campaign_progress(manifest,capture,recheck_quotas)
    guard()
    (audit/"ledger-after.json").write_bytes(ledger.read_bytes())
