"""Select native V4 clips uniformly before restoring the corresponding recordings.

Operates on local receipts only. The usual timed reviewer gets the exact original
frame spans after the selected native movies and review metadata are restored.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from trueskate_ai.idm.curved.contract import save_json
from trueskate_ai.idm.timed_dataset import BUNDLE_SCHEMA, file_hash, validate_episode_spans
from trueskate_ai.idm.timed_recut import (
    END_MARGIN_US, MIN_SAME_TRACK_GAP_US, RECUT_SCHEMA, TRAIL_FADE_US, recut_list,
)
from v4_handback import check_release

RULES = dict(schema=RECUT_SCHEMA, fade_us=TRAIL_FADE_US, end_margin_us=END_MARGIN_US,
             min_gap_us=MIN_SAME_TRACK_GAP_US)


def verified_index(stem, *, receipt_path=None):
    receipt = json.loads((receipt_path or stem.with_suffix(".json")).read_bytes())
    raw = stem.with_suffix(".index").read_bytes()
    if receipt.get("verified") is not True or hashlib.sha256(raw).hexdigest() != receipt["index_sha256"]:
        raise ValueError("unverified or changed archive index")
    index = json.loads(raw)
    members = {f["path"]: f["sha256"] for f in index["files"]}
    if len(members) != len(index["files"]):
        raise ValueError("duplicate archive member")
    return receipt, index["metadata"], members


def tranche(result, gate, bundle, queue):
    """Bind every trainable clip to the archived compact and original take."""
    name = gate["tranche"]
    if not re.fullmatch(r"round4[a-z]-[0-9]{8}", name):
        raise ValueError("unknown tranche")
    h = check_release(result, gate, name)
    receipt, meta, members = verified_index(queue / "training-bundle",
                                             receipt_path=queue / "training-bundle-receipt.json")
    raw = bundle.read_bytes()
    rows = json.loads(raw)
    admitted = {r["id"]: r for r in h["admitted"] if r["trainable_clips"]}
    if (receipt["index_sha256"] != gate["bundle_index_sha256"]
            or meta["bundle_digest"] != h["bundle_digest"]
            or hashlib.sha256(raw).hexdigest() != members["bundle.json"]
            or rows["schema"] != BUNDLE_SCHEMA or len(rows["recordings"]) != len(admitted)
            or {r["id"] for r in rows["recordings"]} != set(admitted)
            or meta["episodes"] != sum(a["trainable_clips"] for a in admitted.values())):
        raise ValueError("training bundle differs from the verified closure")
    for row in rows["recordings"]:
        rid = row["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", rid):
            raise ValueError("invalid recording ID")
        a = admitted[rid]
        proof = row["recut"]
        key = name + "/" + rid
        take = "M1-RECURSIVE-" + name.upper() + "/captures/" + rid
        rec, source, files = verified_index(queue / "receipts" / rid)
        if (not rec["archive"].endswith("/recordings/" + key)
                or source["recording_path"] != take or source["recording_id"] != rid
                or files[source["ledger"]] != h["ledger_sha256"]
                or files[source["campaign_manifest"]] != h["manifest_sha256"]
                or files[take + "/admission.json"] != a["admission_sha256"]
                or proof["admission_sha256"] != a["admission_sha256"]
                or proof["admitted_bundle_digest"] != source["bundle_digest"]
                or len(proof["admitted_episodes"]) != a["clips"]
                or any(proof[k] != v for k, v in RULES.items())
                or any(a[k] != row[k] for k in ("park", "skateboard", "split"))
                or any(files[take + "/admitted-bundle/" + rid + "/" + f] != row["source_member_sha256"][k]
                       for k, f in (("pts", "pts.npy"), ("labels", "labels.json")))
                or any(members[row[k]] != row["member_sha256"][k] for k in ("pts", "labels", "frames"))
                or len(row["source_episodes"]) != a["trainable_clips"]):
            raise ValueError("original and compact receipts disagree for " + rid)
        validate_episode_spans(row, max(i+n for i, n in row["episodes"]))
        required = ("admission.json", "native.mp4", "plan.json", "clock-evidence.json",
                    "admitted-bundle/bundle.json", "admitted-bundle/skateboards.json",
                    f"admitted-bundle/{rid}/pts.npy", f"admitted-bundle/{rid}/labels.json")
        yield dict(id=rid, key=key, index_sha256=rec["index_sha256"], capture=take,
                   admission_sha256=a["admission_sha256"], video_sha256=files[take + "/native.mp4"],
                   source_episodes=row["source_episodes"], split=row["split"], park=row["park"],
                   skateboard=row["skateboard"], hashes={f: files[take + "/" + f] for f in required})


def sample(rows, seed, count):
    rows = list(rows)
    if any(len({r[k] for r in rows}) != len(rows) for k in ("id", "video_sha256")):
        raise ValueError("repeated recording or movie")
    episodes = [(i, span) for i, r in enumerate(rows) for span in r["source_episodes"]]
    if not 1 <= count <= min(99, len(episodes)):
        raise ValueError("invalid review size")
    picked = defaultdict(list)
    for index in sorted(np.random.default_rng(seed).choice(len(episodes), count, replace=False)):
        i, span = episodes[index]
        picked[i].append(span)
    return dict(population=len(episodes), recordings=len(rows), seed=seed, count=count,
                restore=[dict(rows[i], selected=spans) for i, spans in picked.items()])


def prepare_review(plan, restored):
    """Reproduce the full re-cut per selected movie before subsetting it for the viewer."""
    sources, selected = [], []
    for take in plan["restore"]:
        folder = (restored / take["capture"]).resolve()
        if not folder.is_relative_to(restored.resolve()) or folder.name != take["id"]:
            raise ValueError("restored recording is outside the audit directory")
        for name, digest in take["hashes"].items():
            path = (folder / name).resolve()
            if not path.is_relative_to(folder) or file_hash(path) != digest:
                raise ValueError("restored review member differs from its archive: " + name)
        listing = recut_list([folder], log=lambda _: None)
        row, = listing["recordings"]
        if (any(listing[k] != v for k, v in RULES.items()) or row["id"] != take["id"]
                or row["episodes"] != take["source_episodes"]
                or row["video_sha256"] != take["video_sha256"]
                or row["admission_sha256"] != take["admission_sha256"]
                or [s for s in row["episodes"] if s in take["selected"]] != take["selected"]):
            raise ValueError("restored episodes differ from the archived training windows")
        sources.append(str(folder))
        selected.append(dict(row, episodes=take["selected"]))
    if sum(len(r["episodes"]) for r in selected) != plan["count"]:
        raise ValueError("incomplete audit selection")
    return dict(**RULES, recordings=selected), sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tranche", nargs=4, action="append", type=Path, required=True,
                        metavar=("RESULT", "RELEASE", "BUNDLE_JSON", "QUEUE"))
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--restored", type=Path)
    args = parser.parse_args()
    rows = []
    for result, gate, bundle, queue in args.tranche:
        rows.extend(tranche(json.loads(result.read_bytes()), json.loads(gate.read_bytes()), bundle, queue))
    plan = sample(rows, args.seed, args.count)
    output = args.out / "audit-plan.json"
    if args.restored is None:
        save_json(output, plan)
    else:
        if json.loads(output.read_bytes()) != plan:
            raise ValueError("audit plan changed since restore selection")
        overrides, folders = prepare_review(plan, args.restored)
        if (args.out / "admitted.txt").exists():
            raise FileExistsError("audit already prepared")
        save_json(args.out / "episodes.json", overrides)
        with (args.out / "admitted.txt").open("x") as stream:
            stream.writelines(f + "\n" for f in folders)
    print(f"{plan['count']} of {plan['population']} clips in {len(plan['restore'])} of {len(rows)} movies")


if __name__ == "__main__":
    main()
