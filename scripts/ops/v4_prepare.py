"""Prepare a finite V4 packet on the laptop from the reviewed existing plan pool."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

from build_v4_tranche import RECIPES, TARGET
from trueskate_ai.collection.skateboards import PARKS, ROUND4_NEW_PARKS
from v4_device.context import QUAL
from v4_eta import when
from v4_exclusions import (
    PAIR,
    RESTORE_MARGIN,
    check_selection,
    exclusions,
    from_pool,
    validation,
    validation_cells,
)
from v4_names import TRANCHES, dated_name, position
from v4_predispatch import RID
from v4_release import TREES, campaign, install
from v4_runtime import read, regular, require, sha, write
from v4_schedule import choose, history

REPO = Path(__file__).resolve().parents[2]

SUBFOLDER = "reserve-02-20261213"
FIRST = "round4i"
QUALITY = "ca56ccf6b50da5e3667bf42c77c5f5340dabbc90d6326f17a33ae1662d0b267c"

checked = read


def inputs(pool, root):
    prefix = "M1-RECURSIVE-"
    name = Path(root).name
    if not name.startswith(prefix):
        raise ValueError("wrong plan destination")
    tag = dated_name(name.removeprefix(prefix).lower())
    old = {k: pool / f"all-{k}-index.json" for k in RECIPES}
    if position(tag) < position(FIRST):
        return old
    parent = pool / SUBFOLDER
    if parent.is_symlink():
        raise ValueError("unexpected reserve directory")
    audit = checked(parent / "quality-precheck.json", QUALITY)
    check = checked(parent / "combined-check.json", audit["combined_check_sha256"])
    if (
        check["indexes"] != audit["indexes"]
        or set(check["indexes"]) != set(RECIPES)
        or audit["fresh_plans_checked"] != check["count"]
        or audit["previous_bundle_clips"] != 5455
        or audit["previous_recordings"] != 225
        or check["parent_seeds"] != 4 * check["count"]
        or audit["smallest_board_gap_us"] < 25000
        or not audit["physical_gap_count"]
        or any(
            audit[k] != 0
            for k in (
                "parent_split_conflicts",
                "video_split_conflicts",
                "family_split_conflicts",
                "repeated_seed_within_split",
            )
        )
    ):
        raise ValueError("reserve checks failed")
    new = {}
    count = 0
    for k in RECIPES:
        info = check["indexes"][k]
        original = checked(old[k], info["old_sha256"])
        path = parent / old[k].name
        joined = checked(path, info["sha256"])
        if original["pilot"] != joined["pilot"] or set(joined["bulk"]) != {
            "train",
            "validation",
            "test",
        }:
            raise ValueError("unexpected split")
        for split, records in joined["bulk"].items():
            source = original["bulk"][split]
            if (
                records[: len(source)] != source
                or len(records) - len(source) != info["added"].get(split, 0)
                or len(records)
                != audit["fresh_plans_per_recipe"].get(k + " " + split, 0)
            ):
                raise ValueError("old plan changed or reserve count differs")
            count += len(records)
        new[k] = path
    if count != check["count"]:
        raise ValueError("incomplete plan index")
    return new


def previous(pool, first):
    records = []
    for tag in TRANCHES[: position(first)]:
        result = read(
            pool / ("initial-result.json" if tag == "round4a" else tag + "-result.json")
        )
        gate = read(pool / (tag + "-storage-handback.json"))
        slug = gate["tranche"]
        start = (result if tag == "round4a" else read(pool / (tag + "-started.json")))[
            "token"
        ]
        # A predates the collector release field. Its settlement timestamp is only
        # an intermediate bound. Always use the actual storage release for ETA.
        midway = result[
            "settlement_token" if tag == "round4a" else "collector_released_at"
        ]
        require(
            datetime.fromisoformat(start)
            <= datetime.fromisoformat(midway)
            <= datetime.fromisoformat(gate["released_at"]),
            "bad history interval",
        )
        records.append(
            {"tranche": slug, "collector": result, "storage": gate, "started": start}
        )
    return records


def qualified(pool, evidence):
    cadence = read(pool / "round4-cadence-result.json")
    report = read(pool / "round4-verified-display-receipts.json")
    require(
        cadence["complete"] is True
        and cadence["safe_to_release"] is True
        and not cadence.get("error")
        and cadence["released_at"] == report["released"]
        and cadence["free_gib"] >= 56
        and set(cadence["qualified"]) == set(ROUND4_NEW_PARKS),
        "unreleased diagnostic campaign",
    )
    refs = read(pool / "qualified-five.json")
    slugs = ("paris", "berrics", "losangeles", "double-infinity", "new-jersey")
    for park, slug in zip(ROUND4_NEW_PARKS, slugs, strict=True):
        row = cadence["qualified"][park]
        ref = row["inputs"]
        path = Path(ref["display_cadence_qualification"])
        require(
            row["sha256"] == report["verified"][park]["receipt_sha256"]["qualification"]
            and path.parent.parent == evidence / QUAL
            and path.name == f"park-{PARKS.index(park):02d}"
            and path.parent.name in {f"cadence-{i:02d}" for i in range(2, 12)}
            and Path(ref["park_reference"])
            == evidence
            / "M1-ROUND4-PARK-ROUTES-20261211/verify-01"
            / (slug + "-game.png"),
            "unexpected cadence qualification",
        )
        refs[park] = ref
    require(
        len(PARKS) == 10
        and set(refs) == set(PARKS)
        and all(
            set(r) == {"park_reference", "display_cadence_qualification"}
            and all(Path(v).is_relative_to(evidence) for v in r.values())
            for r in refs.values()
        ),
        "incomplete park inputs",
    )
    return refs, cadence["selector_qualification_sha256"]


def stage_stock(pool, target, dest, reserved, count):
    """No cycle can select more than count rows from any recipe/split."""
    members, available, pins = set(), Counter(), {}
    for recipe, path in inputs(pool, target).items():
        blocks = {}
        for split, rows in read(path)["bulk"].items():
            blocks[split] = []
            for row in rows:
                rid = row["id"]
                require(
                    RID.fullmatch(rid)
                    and rid not in members
                    and row["split"] == split
                    and row["profile"] == "continuous-155s-stock-v1"
                    and row["duration_ms"] == 155000
                    and row["recording_seconds"] == 180
                    and row["report_step_us"] == 5000,
                    "changed recording profile or source",
                )
                members.add(rid)
                if rid in reserved:
                    continue
                available[recipe] += 1
                if len(blocks[split]) == count:
                    continue
                src = regular(path.parent / row["plan"])
                require(
                    src.is_relative_to(pool) and sha(src) == row["sha256"],
                    "source changed",
                )
                name = rid + ".json"
                pins[name] = write(dest / name, src.read_bytes())
                blocks[split].append(
                    {
                        "id": rid,
                        "plan": name,
                        "split": split,
                        "seed": row["seed"],
                        "sha256": row["sha256"],
                    }
                )
        name = recipe + ".json"
        pins[name] = write(dest / name, {"bulk": blocks})
    return dict(available), pins


def build(
    pool,
    first,
    limits,
    out,
    mode,
    hours,
    evidence,
    *,
    now=None,
    previous_setup=None,
    previous_key=None,
    withhold_first=None,
    guard_stop=None,
    validation_after=None,
    finish_by=None,
    rolling_pair=False,
    identity=None,
):
    os.umask(0o077)
    now = now or datetime.now(UTC)
    require(
        os.getenv("TRUESKATE_PARK_PROFILE") == "round4"
        and position(first) >= position(FIRST)
        and 0 < len(limits) <= 12
        and all(type(n) is int and 1 <= n <= 1500 for n in limits)
        and 1 <= hours <= 24
        and mode in ("reclaim", "retain"),
        "finite V4 campaign required",
    )
    require(
        not any(os.path.lexists(pool / name) for name in ("PAUSE", "STOP")),
        "laptop pool paused",
    )
    records = previous(pool, first)
    closed, reserved = history(records, evidence)
    failures = from_pool(pool)
    lost = exclusions(failures, reserved)
    reserved.update(lost)
    require(
        (validation_after is None) == (finish_by is None),
        "supply both validation reference and cutoff",
    )
    require(
        sum(limits) <= TARGET - sum(h["progress"]["clips"] for h in closed),
        "campaign exceeds V4 target",
    )
    refs, qualification_sha = qualified(pool, evidence)
    teachers = read(pool / "teachers.json")
    require(
        set(teachers.values()) == {"v2", "v3"} and len(teachers) == 2,
        "wrong teacher inputs",
    )
    require(
        (previous_setup is None) == (previous_key is None)
        and (
            previous_setup is not None
            or (withhold_first is None and guard_stop is None)
        )
        and not (withhold_first and guard_stop),
        "supply both prior packet and identity",
    )
    if rolling_pair:
        require(
            validation_after is None and not withhold_first and not guard_stop
            and hours <= 4 and mode == "reclaim" and list(limits) == [73, 73]
            and failures,
            "rolling pilot requires a new four-hour maximum, two 73-clip cycles and reclaim",
        )
    require(identity is None or (rolling_pair and previous_setup is None),
            "a temporary runner needs a fresh rolling pilot")
    old = campaign(previous_setup, previous_key) if previous_setup else None
    cycles = []
    for i, limit in enumerate(limits):
        name = TRANCHES[position(first) + i]
        require(
            not list(pool.glob(name + "-*started.json"))
            and not (pool / (name + "-result.json")).exists(),
            "already allocated or started",
        )
        slug = old["cycles"][i]["tranche"] if old else name + now.strftime("-%Y%m%d")
        require(dated_name(slug) == name, "different cycle in setup retry")
        cycles.append({"tranche": slug, "limit": limit})
    launch_before = now + timedelta(hours=4)
    cells = (
        validation_cells(failures, validation_after)
        if validation_after is not None
        else PAIR if rolling_pair else ()
    )
    if cells:
        require(
            list(limits) == [73] * len(cells) and hours <= 8, "invalid validation scope"
        )
        if finish_by is not None:
            launch_before = min(launch_before, when(finish_by) - timedelta(hours=hours))
            require(now < launch_before, "insufficient time before validation cutoff")
        for park, board in cells:
            require(
                sum(
                    r["clips"] == 73
                    and r["trainable_clips"] == 73
                    and (r["park"], r["skateboard"]) == (park, board)
                    for h in closed
                    for r in h["admitted"]
                )
                >= 2,
                "validation cell lacks previous full admissions",
            )
    if identity is not None:
        launch_before = min(
            launch_before, when(identity["deadline"]) - timedelta(hours=hours) - RESTORE_MARGIN
        )
        require(now < launch_before, "insufficient time before the runner is restored")
    target = evidence / ("M1-RECURSIVE-" + cycles[0]["tranche"].upper())
    out.mkdir(mode=0o700, exist_ok=False)
    inputs_dir = out / "inputs"
    inputs_dir.mkdir()
    count = 3 * sum((n + 145) // 146 for n in limits)
    stock, pins = stage_stock(pool, target, inputs_dir, reserved, count)
    indexes = {k: inputs_dir / (k + ".json") for k in RECIPES}
    cell = cells[0] if cells else None
    preview, _, _ = choose(
        target, closed, indexes, refs, teachers, limits[0], cell=cell
    )
    check_selection(preview, cell, lost)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO)

    require(
        not git("status", "--porcelain", "--", *TREES).strip(),
        "commit the tested release first",
    )
    commit = git("rev-parse", "HEAD").decode().strip()
    archive = out / "release.tar.gz"
    identity = write(archive, git("archive", "--format=tar.gz", commit, *TREES))
    files = install(archive, identity, out / "release")
    spec = {
        "schema": "v4-rig-1",
        "run": secrets.token_hex(16),
        "commit": commit,
        "profile": "round4",
        "reclamation": mode,
        "hours": hours,
        "cycles": cycles,
        "prior": records,
        "files": files,
        "indexes": pins,
        "prepared": now.isoformat(),
        "launch_before": launch_before.isoformat(),
        "archive_sha256": identity,
        "parks": refs,
        "teachers": teachers,
        "selector_qualification_sha256": qualification_sha,
        "available": stock,
        "reserved_before": len(reserved),
        "preview": preview,
    }
    # A setup retry must retain the original launch estimate and scoring.
    for flag in ("fixed_storage", "exclude_h_pause"):
        if old is None or old.get(flag):
            spec[flag] = True
    if failures:
        spec["failures"] = failures
    if rolling_pair:
        spec["rolling_pair"] = True
        if identity is not None:
            spec["identity"] = identity
        validation(spec)
    if validation_after is not None:
        spec.update(validation_after=validation_after, finish_by=finish_by)
        validation(spec)
    if old:
        from v4_preflight import compatible, withheld_ids

        spec["run"] = old["run"]
        spec["previous_setup"] = {
            "key": previous_key,
            "package": "v4-campaign-" + old["commit"][:10] + "-" + old["run"][:10],
        }
        if rolling_pair:
            spec["previous_setup"]["scene_retry"] = "newark-current"
        if guard_stop:
            spec["previous_setup"]["guard"] = guard_stop
            withhold_first = guard_stop
        if withhold_first is not None:
            spec["previous_setup"]["withheld_ids"] = [
                *withheld_ids(old),
                withhold_first,
            ]
        compatible(old, spec)
    key = write(out / "campaign.json", spec)
    campaign(out, key)
    return {
        "key": key,
        "commit": commit,
        "run": spec["run"],
        "available": stock,
        "staged": len(pins) - len(RECIPES),
        "cycles": cycles,
        "first": preview["quotas"],
        "files": len(files),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "pool", "rig-evidence"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--first", required=True)
    parser.add_argument("--limits", required=True, nargs="+", type=int)
    parser.add_argument("--hours", required=True, type=int)
    parser.add_argument("--mode", required=True, choices=("reclaim", "retain"))
    parser.add_argument("--previous-setup", type=Path)
    parser.add_argument("--previous-key")
    parser.add_argument(
        "--guard-stop",
        metavar="ID",
        help="Preserve an already charged, exported foreground timeout",
    )
    parser.add_argument(
        "--rolling-pair", action="store_true",
        help="Only for a separately approved Paris and Newark rolling screenshot pilot",
    )
    parser.add_argument(
        "--identity", nargs=3, metavar=("TICKET", "PIN", "DEADLINE"),
        help="Staged temporary runner, only for a separately approved rolling pilot",
    )
    parser.add_argument("--validation-after", metavar="FAILED_RUN")
    parser.add_argument("--finish-by", metavar="UTC")
    parser.add_argument(
        "--withhold-stop",
        "--withhold-first",
        dest="withhold_first",
        metavar="ID",
        help="After inspection, permanently exclude this stopped opening calibration and charge one fault",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.pool,
                args.first,
                args.limits,
                args.out,
                args.mode,
                args.hours,
                args.rig_evidence,
                previous_setup=args.previous_setup,
                previous_key=args.previous_key,
                withhold_first=args.withhold_first,
                guard_stop=args.guard_stop,
                validation_after=args.validation_after,
                finish_by=args.finish_by,
                rolling_pair=args.rolling_pair,
                identity=dict(zip(("ticket", "pin", "deadline"), args.identity, strict=True))
                if args.identity else None,
            )
        )
    )
