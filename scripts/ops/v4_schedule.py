"""Select each bounded V4 tranche from actual closures and the checked reserve."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path

from build_v4_tranche import RECIPES, TARGET, allocation, recipe_of
from collect_timed_pico_capture import verify_plan
from v4_handback import check_release
from v4_names import TRANCHES, dated_name
from v4_predispatch import RID
from v4_runtime import read, regular, require, sha, write

from trueskate_ai.collection.skateboards import PARKS, ROUND4_NEW_PARKS, SLOTS, quotas


def history(records, evidence):
    sources, reserved = [], set()
    require(0 < len(records) < len(TRANCHES), "empty or excessive history")
    for name, record in zip(TRANCHES, records):
        slug, result, gate = record["tranche"], record["collector"], record["storage"]
        require(dated_name(slug) == name, "nonconsecutive closure")
        h = check_release(result, gate, slug)
        root = evidence / ("M1-RECURSIVE-" + slug.upper())
        require(
            Path(h["manifest"]).parent == root
            and Path(h["capture"]) == root / "captures"
            and not reserved.intersection(h["reserved_ids"]),
            "reused recording or wrong history root",
        )
        sources.append(h)
        reserved.update(h["reserved_ids"])
    return sources, reserved


NJ = ROUND4_NEW_PARKS[-1]


def route(m, histories):
    """The park check runs before the board change. Enter NJ on the reviewed slot 2."""
    expected = quotas(m["quotas"])

    def cell(row):
        return row["park"], row["skateboard"]

    keys = [cell(r) for r in m["recordings"]]
    if set(keys) != set(expected) or keys != sorted(keys, key=list(expected).index):
        raise ValueError("incomplete quota blocks")
    if not any(p == NJ for p, _ in expected):
        return m
    before = [k for k in expected if k[0] != NJ]
    if not before:
        raise ValueError("New Jersey needs a prior park")
    preceding = before[-1][0]
    last = [slot for p, slot in expected if p == preceding]
    entering = [slot for p, slot in expected if p == NJ]
    if len(last) > 3 or len(entering) > 2:
        raise ValueError("choose a smaller route before booking")
    counts = Counter()
    for h in histories:
        for r in h["admitted"]:
            counts[cell(r)] += r["clips"]
    # Keep all already suitable slots. If the last slot must be changed, use
    # historical coverage to break ties among the qualified choices.
    options = [
        (*v, 2) for v in combinations([s for s in SLOTS if s < 2], len(last) - 1)
    ]
    best = min(
        options,
        key=lambda slots: (
            len(set(last) - set(slots)),
            sum(counts[preceding, s] for s in slots),
            slots,
        ),
    )
    board = (2, 4)[: len(entering)]
    mapping = {
        (p, s): t
        for p, src, dst in ((preceding, last, best), (NJ, entering, board))
        for s, t in zip(src, dst, strict=True)
    }
    out = deepcopy(m)
    for k in ("quotas", "recordings"):
        for r in out[k]:
            r["skateboard"] = mapping.get(cell(r), r["skateboard"])
    actual = quotas(out["quotas"])
    if (
        list(actual.values()) != list(expected.values())
        or len(actual) != len(expected)
        or [(p, s) for p, s in actual if p == preceding][-1] != (preceding, 2)
        or [s for p, s in actual if p == NJ] != list(board)
    ):
        raise ValueError("quota count or slot mismatch")
    return out


def choose(root, histories, indexes, parks, teachers, limit, *, cell=None):
    require(
        len(PARKS) == 10
        and set(parks) == set(PARKS)
        and len(SLOTS) == 6
        and 5 not in SLOTS,
        "missing round4 park or wrong board profile",
    )
    require(
        type(limit) is int and 1 <= limit <= 1500 and set(indexes) == set(RECIPES),
        "invalid quota or recipe",
    )
    manifest, files = allocation(
        histories,
        indexes,
        parks,
        teachers,
        limit,
        root / "plans",
        ensure_mix=True,
        only_cell=cell,
    )
    manifest = route(manifest, histories)
    target = sum(quotas(manifest["quotas"]).values())
    require(
        0 < target <= limit
        and target + sum(h["progress"]["clips"] for h in histories) <= TARGET,
        "V4 target exceeded",
    )
    prior = {rid for h in histories for rid in h["reserved_ids"]}
    require(
        len(files) == len(manifest["recordings"])
        and 0 < len(files) <= 33
        and not (prior & files.keys()),
        "duplicate reservation",
    )
    available = {}
    for recipe, index in indexes.items():
        for split, entries in read(index)["bulk"].items():
            for r in entries:
                require(
                    r["id"] not in available and RID.fullmatch(r["id"]),
                    "invalid or duplicate recording",
                )
                available[r["id"]] = (recipe, split, r["seed"], r["sha256"])
    plans = {}
    for row in manifest["recordings"]:
        rid = row["id"]
        plan = read(files[rid])
        pin = sha(regular(files[rid]))
        require(
            row["plan"] == str(root / "plans" / (rid + ".json"))
            and row["retain_recut_frames"] is True
            and all(row[k] == value for k, value in parks[row["park"]].items())
            and (recipe_of(plan, teachers), plan["split"], plan["seed"], pin)
            == available[rid],
            "changed schedule, teacher, split, or scene",
        )
        verify_plan(plan)
        plans[rid] = pin
    return manifest, files, plans


def materialize(root, manifest, files, pins):
    from run_timed_pico_campaign import read_campaign

    (root / "plans").mkdir(mode=0o700, exist_ok=True)
    for rid, path in files.items():
        require(
            RID.fullmatch(rid)
            and write(root / "plans" / (rid + ".json"), regular(path).read_bytes())
            == pins[rid],
            "changed schedule on deployment",
        )
    path = root / "manifest.json"
    identity = write(path, manifest)
    rows = read_campaign(path)
    require(
        [r["id"] for r in rows] == [r["id"] for r in manifest["recordings"]]
        and all(sha(regular(Path(r["plan"]))) == pins[r["id"]] for r in rows),
        "manifest failed readback",
    )
    return identity
