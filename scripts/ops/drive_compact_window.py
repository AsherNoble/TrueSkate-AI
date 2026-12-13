"""Supervisor-only compact recovery during reviewed exclusive storage windows.

Each digest binds a private reviewed ID list, protected IDs, closure and bundle
hashes, both historical board records and the exact target loader module.
There is no generic override of the retention CLI's exclusive booking check.
"""
import copy
from contextlib import ExitStack
import fcntl
import inspect
import os
from pathlib import Path
import stat

import drive_retention as retention
import drive_retention_evict as eviction
import drive_retention_stage as staging
import drive_tranche_queue as queue
import drive_tranche_verify as verify
from trueskate_ai.data import drive_archive as archive


WINDOW = "round4e-20261213"
SCOPES = {
    "round4a-20261211": "5760c017f301c35a5f1c386b7008daa465f9a65efb4e1c773218bd4db7b5cf97",
    "round4b-20261212": "2101c71f87761bfa96c64d50f63c8bd0931a5ebb2a4860a03cdc0846cd232c43",
    "round4c-20261212": "56fab5f6407e88ea2b0e8fac5927661f1d49fff6ca906aa1194f00ee8b1a1e83",
    "round4d-20261212": "a8ef3dc653acdc61e6fbaf99a88621703e635bdb5fb0ed625e2b90c19452008c",
}


# No owner or review can carry forward from the earlier A–D recovery.
G_WINDOW = "round4g-20261213"
G_RESULT = "54c4c9c94c6eeabcca3929b2e1525a3188d979d52009a0330b7a0e5cb1c42daf"
G_SCOPES = {
    "round4e-20261213": "2f868b6deeb8f7e8f7df0ac11aec782829b3b1639390b75420295760bf54bbe0",
    "round4f-20261213": "ea7a8dec645cd95227cd9d4248d423fe2d66cf081fdad257c03d00e674d781b0",
}


def _window(owner, result_sha256):
    if owner == "codex drive-" + WINDOW:
        return WINDOW, SCOPES
    if owner == "codex drive-" + G_WINDOW and result_sha256 == G_RESULT:
        return G_WINDOW, G_SCOPES
    raise ValueError("unreviewed compact storage window or result")


def _scope(review, pins, scopes):
    name = review["tranche"]
    loader = eviction.regular(Path(inspect.getfile(retention.load_bundle)))
    fingerprint = archive.identity(dict(review=review, board=pins, loader=archive.digest(loader)))
    if (name not in scopes or scopes[name] != fingerprint or not review["inactive_compact_ids"]
            or review["inactive_withheld_ids"] or review["dependencies_cleared"] is not True):
        raise ValueError("not the agreed compact-only review, board and loader")
    return loader


def _closed_window(directory, result, expected, window):
    # The supervisor stages the collector handback checker with each target release.
    from v4_handback import closed_result, check_settled

    if archive.digest(eviction.regular(result)) != expected:
        raise ValueError("window result differs from independent copy")
    post = eviction.read(result)
    closure = closed_result(post)
    handoff = queue.read_handoff(directory)
    _, manifest, ledger = queue.closed_is_current(handoff)
    check_settled(closure, manifest.read_bytes(), ledger.read_bytes())
    if (handoff["tranche"] != window or post["status"].get("stage") != "close"
            or not post.get("collector_released_at")
            or closure["bundle_digest"] != handoff["bundle"]["digest"]
            or closure["bundle_root"] != handoff["bundle"]["root"]
            or closure["manifest"] != str(manifest) or closure["capture"] != str(ledger.parent)
            or eviction.read(Path(closure["bundle_root"]).parent / "handoff.json") != closure
            or not queue.progress(directory, handoff)["complete"]):
        raise ValueError("require verified window closure and publication")
    stop = post.get("physical_stop")
    if stop is not None:
        rid = queue.segment(stop["recording"])
        state = eviction.read(ledger)
        failure = state["capture_failures"][rid]
        proof = eviction.regular(ledger.parent / rid / "retry-recovery/proof.json")
        if (stop["disposition"] != retention.FAULT or state["recordings"][rid] != retention.FAULT
                or failure["status"] != "permanently withheld"
                or stop.get("proof_sha256") != failure["proof_sha256"]
                or archive.digest(proof) != failure["proof_sha256"]
                or eviction.read(proof).get("status") != "clean-failed-capture"):
            raise ValueError("unresolved collector stop")


def step(directory, review_path, scratch, store, *, owner, seconds, result_path, result_sha256,
         board_pins, check_live, action="prove", proof_sha256=None, approved_plan=None,
         durable_auth_confirmed=False, previous_stage=None, download_bytes=None,
         measure_reads=False, paired_reads=False):
    """One bounded step under an independently supervised, already verified handoff.

    check_live(tranche, ids) must return True only while the active sample proof,
    independent listings, process/reader checks and target clearance are current.
    A single apply step processes at most one reviewed frame pair.
    Optional paired reads overlap only independent archive metadata checks.
    Timings go to the supervisor result, outside the immutable plan.
    """
    window, scopes = _window(owner, result_sha256)
    if (not 0 < seconds <= 1800 or not callable(check_live)
            or action not in ("prove", "download", "finish", "plan", "apply")):
        raise ValueError("require bounded storage supervisor")
    if action == "apply" and (durable_auth_confirmed is not True or not archive._digest_ok(approved_plan)):
        raise ValueError("require durable access and approved live plan")
    if (measure_reads or paired_reads) and action not in ("plan", "apply"):
        raise ValueError("metadata read options require a plan or apply step")
    home = Path.home()
    evidence = home / "trueskate-evidence"
    private = home / "trueskate-ai-releases"
    active = evidence / ("IDM-DRIVE-TRANCHE-" + window.upper()) / "queue"
    review = eviction.read(review_path)
    pins = tuple(board_pins)
    loader = _scope(review, pins, scopes)
    name = review["tranche"]
    ids = tuple(review["inactive_compact_ids"])
    capture = evidence / ("M1-RECURSIVE-" + name.upper()) / "captures"
    pause = home / "trueskate-ai-runtime/tmp" / ("PAUSE-drive-" + name.split("-")[0])
    info = scratch.lstat()
    if (directory != evidence / ("IDM-DRIVE-TRANCHE-" + name.upper()) / "queue"
            or directory.resolve(strict=True) != directory or scratch.resolve(strict=True) != scratch
            or not scratch.is_relative_to(private) or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid() or info.st_mode & 0o077
            or not review_path.is_relative_to(private)):
        raise ValueError("unexpected compact queue, review or scratch")
    watched = [loader, result_path, review_path, directory / "handoff.json",
               directory / "training-bundle.index", capture / "PAUSE", capture / "campaign.json"]
    signatures = {p: archive.signature(eviction.regular(p)) for p in watched}
    locks = []
    with ExitStack() as stack:
        lease = stack.enter_context(verify._evidence_lease(
            active, scratch, result_path, owner, seconds, pins))
        for path in (active, directory):
            eviction.regular(path / ".lock", missing=True)
            stack.enter_context(queue.queue_lock(path))
        for file in ("campaign.lock", "offline-label-worker.lock"):
            path = eviction.regular(capture / file)
            stream = stack.enter_context(path.open("rb"))
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            locks.append((path, stream))

        def guard():
            lease()
            store.guard()
            if os.path.lexists(pause) or check_live(name, ids) is not True:
                raise RuntimeError("hold or lost storage supervisor clearance")
            if any(archive.signature(eviction.regular(p)) != sig for p, sig in signatures.items()):
                raise RuntimeError("pinned compact input changed")
            for path, stream in locks:
                if not os.path.samestat(eviction.regular(path).stat(), os.fstat(stream.fileno())):
                    raise RuntimeError("target campaign lock replaced")
            retention.require_space(scratch, 0)

        guard()
        current = queue.read_handoff(active)
        for path in (evidence / current["ledger"], evidence / current["manifest"],
                     Path(current["bundle"]["root"]).parent / "handoff.json",
                     active / "training-bundle.index", active / "training-bundle-receipt.json"):
            signatures[path] = archive.signature(eviction.regular(path))
        _closed_window(active, result_path, result_sha256, window)
        handoff = queue.read_handoff(directory)
        if (handoff["tranche"] != name or handoff["root"] != str(evidence)
                or handoff["remote_root"] != archive.DEFAULT_REMOTE
                or sorted(handoff["bundle"]["recording_ids"]) != list(ids)
                or eviction.read(review_path) != review):
            raise ValueError("compact target differs from reviewed identities")
        _, _, ledger, *_ = retention.checked_scope(directory, handoff, review)
        if ledger.get("pending_exports") != [] or ledger.get("physical_epoch"):
            raise ValueError("unsettled target ledger")
        guard()
        guarded = copy.copy(store)
        guarded.guard = guard
        if action in ("plan", "apply"):
            result = eviction._run(directory, review_path, proof_sha256, guarded, limit=1,
                                   apply=action == "apply", approved_plan=approved_plan,
                                   measure_reads=measure_reads, paired_reads=paired_reads)
        elif action == "prove":
            result = retention.prove(directory, review_path, scratch, guarded)
        else:
            stage = staging.Stage(directory, review_path, scratch, review["bundle_index_sha256"], previous_stage)
            if action == "download":
                result = stage.download(guarded, download_bytes)
            else:
                if not previous_stage:
                    raise ValueError("require independent completed stage digest")
                stage.local(guarded, check_bytes=False)
                result = retention.prove(directory, review_path, scratch, guarded, staged=stage)
        guard()
        _closed_window(active, result_path, result_sha256, window)
        return result
