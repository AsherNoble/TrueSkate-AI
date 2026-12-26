"""Reserve failed opening blocks outside the consecutive archive history."""

from __future__ import annotations

import re
from datetime import timedelta

from v4_eta import when
from v4_names import dated_name
from v4_predispatch import RID
from v4_runtime import read, regular, require

# Each cell has two previously verified full takes. Never override the
# normal deficit-based choice unless an explicit small validation is requested.
PAIR = (("SLS 2025 Paris", 2), ("SLS 2016 Newark", 2))
PROVENANCE = {"validation_after", "spent_plans", "remaining_plans", "mode"}


def opening(row):
    """An ordinary deck rejection, the only kind that can start a validation."""
    return row["reason"] == "deck-rejected" and not PROVENANCE.intersection(row)


def closed_rejection(item):
    """A rejected validation deck names its parent and every plan it consumed."""
    plans = item.get("spent_plans")
    parent = item.get("validation_after")
    return (
        PROVENANCE.intersection(item) == PROVENANCE - {"remaining_plans"}
        and isinstance(parent, str)
        and re.fullmatch("[a-f0-9]{32}", parent)
        and item["mode"] in ("retain", "reclaim")
        and isinstance(plans, dict)
        and set(plans) == set(item["reserved_ids"])
        and all(
            isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin)
            for pin in plans.values()
        )
    )


def within(parent, row):
    """Whether a run fits the scope and original cutoff of its parent."""
    return (
        dated_name(parent["tranche"]) == dated_name(row["tranche"])
        and when(parent["blocked"])
        <= when(row["started"])
        < when(row["deadline"])
        <= when(parent["deadline"])
        and when(row["deadline"]) <= when(row["started"]) + timedelta(hours=8)
    )


def rolling_stop(row):
    """An exhausted pilot spends all three plans and never creates a parent."""
    plans = row.get("spent_plans")
    index = row.get("rolling_cycle")
    previous = row.get("previous_verified")
    guards = row.get("failure_proofs")
    ids = row["reserved_ids"]
    unrecorded = row.get("unrecorded_ids")
    return (
        row["schema"] == "v4-rolling-failed-1"
        and len(ids) == 3
        and (
            (row["reason"] == "timing-withheld" and row["gameplay"] == row["recorders"] == 3
             and "failure_proofs" not in row and unrecorded is None)
            # The collector's disk guard closed the block after its first
            # recording(s); every plan, recorded or not, is still spent.
            or (
                row["reason"] == "disk-closed"
                and "failure_proofs" not in row
                and isinstance(unrecorded, list) and 1 <= len(unrecorded) <= 2
                and unrecorded == ids[len(ids) - len(unrecorded) :]
                and row["gameplay"] == row["recorders"] == len(ids) - len(unrecorded)
            )
            # The first arm stopped while selecting its park: no recorder
            # started, but its three plans stay spent like any other stop.
            or (
                row["reason"] == "setup-stopped"
                and "failure_proofs" not in row and index == 0
                and unrecorded == ids and row["gameplay"] == row["recorders"] == 0
            )
            or (
                row["reason"] == "predispatch-timeout-cap" and row["gameplay"] == 2
                and index == 0
                and isinstance(guards, dict) and set(guards) == set(row["reserved_ids"])
                and all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
                        for v in guards.values())
                and len(set(guards.values())) == 3
                and row["recorders"] == 3 and unrecorded is None
            )
        )
        and row["clips"] == 0
        and PROVENANCE.intersection(row) == {"mode", "spent_plans"}
        and row["mode"] == "reclaim"
        and type(index) is int
        and index in (0, 1)
        and (
            (not index and "previous_verified" not in row)
            or (
                index
                and isinstance(previous, str)
                and re.fullmatch("[0-9a-f]{64}", previous)
            )
        )
        and isinstance(plans, dict)
        and set(plans) == set(row["reserved_ids"])
        and all(
            isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin)
            for pin in plans.values()
        )
        and when(row["deadline"]) - when(row["campaign_started"])
        in {timedelta(hours=n) for n in range(1, 5)}
        and when(row["campaign_started"]) <= when(row["started"]) < when(row["deadline"])
        and when(row["started"]) < when(row["released_at"]) <= when(row["blocked"])
        and (when(row["campaign_started"]) < when(row["started"])) == bool(index)
    )


def valid_stop(item):
    if item["schema"] == "v4-rolling-failed-1":
        return rolling_stop(item)
    return (
        item["schema"] == "v4-failed-1"
        and not {"rolling_cycle", "previous_verified", "campaign_started"}.intersection(item)
        and item["clips"] == 0
        and (
            (
                item["reason"] == "deck-rejected"
                and item["gameplay"] == 0
                and item["recorders"] == 1
                and (opening(item) or closed_rejection(item) or first_deck(item))
            )
            or partial_deck(item)
            or (
                item["reason"] == "timing-withheld"
                and item["gameplay"] == item["recorders"] == 3
                and item.get("mode") in ("retain", "reclaim")
            )
            or setup_stop(item)
            or monitor_stop(item)
            or link_stop(item)
        )
    )


def first_deck(item):
    """A first cycle whose first take was refused for its deck before motion."""
    ids = item["reserved_ids"]
    return (
        item["reason"] == "deck-rejected"
        and item["gameplay"] == 0
        and item["recorders"] == 1
        and item.get("unrecorded_ids") == ids[1:]
        and spent_block(item)
    )


def partial_deck(item):
    """A cycle with earlier takes (admitted, awaiting admission or timing-withheld) that then
    refused one for its deck, stopped one selecting its park, or timed one out. Every plan stays spent."""
    ids = item["reserved_ids"]
    kept = item.get("kept")
    pending = item.get("pending_ids")
    stopped = item["reason"] == "preflight-stopped"
    # A foreground timeout recorded gameplay; its movie is withheld, never admitted.
    guard = item["reason"] == "guard-timeout"
    # A take that played and exported its movie, then stopped before admission,
    # may be a cycle's first: it needs no earlier take.
    export = item["reason"] == "export-stopped"
    rid = item.get("stopped_id" if stopped else "guard_id" if guard
                   else "export_id" if export else "rejected_id")
    unrecorded = item.get("unrecorded_ids")
    timed = item.get("timing_withheld_ids", [])
    if not (isinstance(kept, dict) and isinstance(pending, list) and isinstance(timed, list)
            and (kept or pending or timed or export) and isinstance(unrecorded, list) and rid in ids):
        return False
    parts = [*kept, *pending, *timed, rid, *unrecorded]
    return (
        item["reason"] in ("deck-rejected", "preflight-stopped", "guard-timeout", "export-stopped")
        and sum(k in item for k in ("rejected_id", "stopped_id", "guard_id", "export_id")) == 1
        and len(parts) == len(set(parts)) and set(parts) == set(ids)
        and unrecorded == [x for x in ids if x in unrecorded]
        and all(
            type(v.get("clips")) is int and v["clips"] > 0
            and re.fullmatch("[0-9a-f]{64}", str(v.get("admission_sha256")))
            for v in kept.values()
        )
        and item["recorders"] == len(kept) + len(pending) + len(timed) + (not stopped)
        and item["gameplay"] == len(kept) + len(pending) + len(timed) + (guard or export)
        and spent_block(item)
    )


def monitor_stop(item):
    """A cycle stopped on a heartbeat fault between finished takes. Every plan stays spent."""
    return item["reason"] == "monitor-stopped" and between_takes(item)


def link_stop(item):
    """A cycle whose next link check gave up between finished takes. Every plan stays spent."""
    return item["reason"] == "link-stopped" and between_takes(item)


def between_takes(item):
    """Every recorded take finished; the rest of the block was never recorded."""
    ids = item["reserved_ids"]
    kept = item.get("kept")
    pending = item.get("pending_ids")
    timed = item.get("timing_withheld_ids", [])
    unrecorded = item.get("unrecorded_ids")
    if not (isinstance(kept, dict) and isinstance(pending, list)
            and isinstance(timed, list) and isinstance(unrecorded, list)):
        return False
    parts = [*kept, *pending, *timed, *unrecorded]
    recorded = len(ids) - len(unrecorded)
    return (
        item["reason"] in ("monitor-stopped", "link-stopped")
        and not {"rejected_id", "stopped_id", "guard_id", "export_id"}.intersection(item)
        and len(parts) == len(set(parts)) and set(parts) == set(ids)
        and unrecorded == [x for x in ids if x in unrecorded]
        and all(
            type(v.get("clips")) is int and v["clips"] > 0
            and re.fullmatch("[0-9a-f]{64}", str(v.get("admission_sha256")))
            for v in kept.values()
        )
        and item["recorders"] == item["gameplay"] == recorded
        and spent_block(item)
    )


def setup_stop(item):
    """A cycle that stopped selecting its park, before any recorder. Every booked plan stays spent."""
    ids = item["reserved_ids"]
    return (
        item["reason"] == "setup-stopped"
        and item["gameplay"] == item["recorders"] == 0
        and item.get("unrecorded_ids") == ids
        and spent_block(item)
    )


def spent_block(item):
    """Every booked plan of an ordinary first cycle stays spent."""
    ids = item["reserved_ids"]
    plans = item.get("spent_plans")
    return (
        item["schema"] == "v4-failed-1"
        and 3 <= len(ids) <= 15
        and "validation_after" not in item
        and item.get("mode") in ("retain", "reclaim")
        and isinstance(plans, dict) and set(plans) == set(ids)
        and all(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin) for pin in plans.values())
    )


def exclusions(failures, reserved):
    seen = set()
    lost = set()
    for item in failures:
        run = item["run"]
        ids = item["reserved_ids"]
        require(
            re.fullmatch("[a-f0-9]{32}", run)
            and run not in seen
            and valid_stop(item)
            and item["delivered"] >= 1
            and len(ids) == len(set(ids))
            and (len(ids) == 3 or setup_stop(item) or first_deck(item) or partial_deck(item)
                 or monitor_stop(item) or link_stop(item))
            and all(RID.fullmatch(rid) for rid in ids)
            and not (lost | reserved).intersection(ids)
            and when(item["started"]) < when(item["released_at"])
            # A monitor stop blocks first; its lease is released afterwards.
            and (when(item["released_at"]) <= when(item["blocked"])) != monitor_stop(item)
            and all(
                re.fullmatch("[0-9a-f]{64}", item[k])
                for k in ("intent", "key", "manifest_sha256")
            ),
            "invalid or overlapping failed block",
        )
        dated_name(item["tranche"])
        lost.update(ids)
        seen.add(run)
    by_run = {row["run"]: row for row in failures}
    for row in failures:
        if (opening(row) or row["schema"] == "v4-rolling-failed-1" or setup_stop(row)
                or first_deck(row) or partial_deck(row) or monitor_stop(row) or link_stop(row)):
            continue
        parent = by_run.get(row.get("validation_after"))
        require(
            parent is not None
            and "spent_plans" not in parent
            and within(parent, row)
            and sum(f.get("validation_after") == parent["run"] for f in failures) == 1,
            "unbound or repeated validation",
        )
        if row["reason"] == "deck-rejected":
            # The whole approval ends here. An opening parent never pinned a
            # remainder. Any other parent must have all of its plans consumed.
            require(
                opening(parent)
                or (
                    row["mode"] == parent["mode"]
                    and row["spent_plans"] == parent.get("remaining_plans")
                ),
                "rejected deck must exhaust exactly the original allowance",
            )
            continue
        if "spent_plans" in row:
            require(
                parent["reason"] == "timing-withheld"
                and row["mode"] == parent["mode"]
                and isinstance(row["spent_plans"], dict)
                and row["spent_plans"] == parent.get("remaining_plans")
                and set(row["spent_plans"]) == set(row["reserved_ids"])
                and "remaining_plans" not in row,
                "final block must exhaust exactly the original allowance",
            )
            continue
        plans = row.get("remaining_plans")
        # A future failed block can overlap these *proposed* IDs only if
        # that block accounts for the entire original mapping above.
        child = next(
            (f for f in failures if f.get("validation_after") == row["run"]), None
        )
        spent = set(child["reserved_ids"]) if child else set()
        require(
            parent["reason"] == "deck-rejected"
            and isinstance(plans, dict)
            and 1 <= len(plans) <= 3
            and lost.intersection(plans) == spent
            and all(
                RID.fullmatch(k) and re.fullmatch("[0-9a-f]{64}", v)
                for k, v in plans.items()
            ),
            "unbound remainder of exhausted validation",
        )
    return lost


def from_pool(pool):
    failures = []
    for path in sorted(pool.glob("withheld-*.json")):
        item = read(path)
        require(
            path.name == "withheld-" + item["run"] + ".json", "wrong exclusion filename"
        )
        failures.append(item)
    return failures


def on_rig(evidence, failures):
    """A missing laptop copy must never make an exhausted ID fresh again."""
    archived = sorted(evidence.glob("V4-RUN-*/failed-cycle"))
    require(
        [p.parent.name for p in archived] == ["V4-RUN-" + x["run"] for x in failures]
        and sorted(evidence.glob("V4-RUN-*/failed.json"))
        == [p.parent / "failed.json" for p in archived],
        "incomplete failed campaign history",
    )
    for path, item in zip(archived, failures, strict=True):
        intent = read(path / "intent.json", item["intent"])
        receipt = {k: v for k, v in item.items() if k not in ("intent", "delivered")}
        manifest = read(path / "collector/manifest.json", item["manifest_sha256"])
        monitor = read(path / "watch-closed.json")
        require(
            read(path.parent / "failed.json") == item
            and receipt == intent["receipt"]
            and read(path.parent / "STOP") == intent["backup"]
            and regular(path / "collector/captures/PAUSE").is_file()
            and [x["id"] for x in manifest["recordings"]] == item["reserved_ids"]
            and monitor["closed"]
            and monitor["run"] == item["run"]
            and monitor["delivered"] == item["delivered"]
            and monitor["next"] is None,
            "failed campaign proof changed",
        )
        if item.get("schema") == "v4-rolling-failed-1":
            tag = dated_name(item["tranche"])
            require(
                rolling_stop(item) and monitor["cycle"] == tag,
                "invalid rolling stop",
            )
            check_selection(manifest, PAIR[item["rolling_cycle"]], set())
            for rid, pin in item["spent_plans"].items():
                read(path / "collector/plans" / (rid + ".json"), pin)
            if item["reason"] == "predispatch-timeout-cap":
                from v4_failed import cap_delivery

                cap_delivery(monitor, path, item["run"], tag)
                for rid, pin in item["failure_proofs"].items():
                    read(path / "collector/captures" / rid / "retry-recovery/proof.json", pin)
            if item["rolling_cycle"]:
                from v4_names import TRANCHES, position

                require(position(tag) > 0, "missing prior rolling cycle")
                tag = TRANCHES[position(tag) - 1]
                prior = read(
                    path.parent / tag / "verified.json", item["previous_verified"]
                )
                require(
                    dated_name(prior["tranche"]) == tag
                    and when(prior["storage"]["released_at"]) <= when(item["started"]),
                    "changed rolling pilot handback",
                )


def validation_cells(failures, ref):
    """An exhausted first cell can continue only with its unused sibling."""
    sources = [f for f in failures if f["run"] == ref]
    require(
        len(sources) == 1
        and "spent_plans" not in sources[0]
        and sources[0].get("schema") != "v4-rolling-failed-1"
        and (sources[0]["reason"] == "timing-withheld" or opening(sources[0]))
        and not any(f.get("validation_after") == ref for f in failures),
        "missing or already consumed validation reference",
    )
    # A deck rejection without provenance looks like an ordinary opening. If it
    # could have spent an earlier opening's unclaimed approval, use neither.
    spent = [f.get("validation_after") for f in failures]
    roots = [f for f in failures if opening(f)]
    require(
        not any(
            ref in (a["run"], b["run"]) and a["run"] not in spent and within(a, b)
            for a in roots
            for b in roots
            if a is not b
        ),
        "deck rejection may be an unrecorded validation",
    )
    return PAIR[1:] if sources[0]["reason"] == "timing-withheld" else PAIR


# Time to settle the last take, restore the original XR2 runner and verify it.
RESTORE_MARGIN = timedelta(minutes=75)


def temporary_runner(spec):
    """Offline packet check. Only a fresh rolling pilot may name a staged runner."""
    ref = spec["identity"]
    require(
        type(ref) is dict and set(ref) == {"ticket", "pin", "deadline"}
        and re.fullmatch("[a-f0-9]{12}", ref["ticket"])
        and re.fullmatch("[a-f0-9]{64}", ref["pin"])
        and spec.get("rolling_pair") is True and "previous_setup" not in spec
        and when(spec["launch_before"]) + timedelta(hours=spec["hours"]) + RESTORE_MARGIN
        <= when(ref["deadline"]),
        "invalid temporary runner reference",
    )
    return ref


def validation(spec):
    if "rolling_pair" in spec:
        # A separate finite pilot has no continuation or unspent allowance
        # from the previous validation. A reviewed scene-only replacement
        # keeps the original clock and can never carry a physical attempt.
        link = spec.get("previous_setup")
        require(
            spec["rolling_pair"] is True
            and not {"validation_after", "finish_by"}.intersection(spec)
            and (
                "previous_setup" not in spec
                or (
                    type(link) is dict
                    and set(link) == {"key", "package", "scene_retry"}
                    and link["scene_retry"] == "newark-current"
                )
            )
            and [c["limit"] for c in spec["cycles"]] == [73, 73]
            and type(spec["hours"]) is int
            and 1 <= spec["hours"] <= 4
            and spec["reclamation"] == "reclaim"
            and when(spec["prepared"]) < when(spec["launch_before"]),
            "invalid rolling screenshot pilot",
        )
        failures = spec["failures"]
        lost = exclusions(failures, set())
        require(
            failures
            and spec["run"] not in {f["run"] for f in failures}
            and all(when(f["blocked"]) <= when(spec["prepared"]) for f in failures),
            "rolling pilot requires fresh schedules after the stopped runs",
        )
        check_selection(spec["preview"], PAIR[0], lost)
        if "identity" in spec:
            temporary_runner(spec)
        return PAIR
    ref = spec.get("validation_after")
    if ref is None:
        return (None,) * len(spec["cycles"])
    failures = spec.get("failures", [])
    exclusions(failures, set())
    cells = validation_cells(failures, ref)
    prior = next(f for f in failures if f["run"] == ref)
    require(
        spec["run"] not in {f["run"] for f in failures}
        and [c["limit"] for c in spec["cycles"]] == [73] * len(cells)
        and dated_name(prior["tranche"]) == dated_name(spec["cycles"][0]["tranche"])
        and 1 <= spec["hours"] <= 8
        and when(prior["blocked"])
        <= when(spec["prepared"])
        < when(spec["launch_before"])
        and when(spec["launch_before"]) + timedelta(hours=spec["hours"])
        <= when(spec["finish_by"])
        <= when(prior["deadline"]),
        "validation exceeds reviewed limits or cutoff",
    )
    if prior["reason"] == "timing-withheld":
        plans = prior["remaining_plans"]
        require(
            spec["reclamation"] == prior["mode"]
            and {r["id"] for r in spec["preview"]["recordings"]} == set(plans)
            and all(
                spec["indexes"].get(rid + ".json") == pin for rid, pin in plans.items()
            ),
            "remaining validation plans changed",
        )
        check_selection(spec["preview"], cells[0], exclusions(failures, set()))
    return cells


def check_selection(manifest, cell, excluded):
    rid = [row["id"] for row in manifest["recordings"]]
    require(not excluded.intersection(rid), "failed recording selected")
    if cell is not None:
        park, board = cell
        require(
            manifest["quotas"] == [{"park": park, "skateboard": board, "clips": 73}]
            and 1 <= len(rid) == len(set(rid)) <= 3
            and all(
                (r["park"], r["skateboard"]) == cell for r in manifest["recordings"]
            ),
            "validation route or physical cap changed",
        )
