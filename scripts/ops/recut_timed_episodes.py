"""Offline trail- and end-aware re-cut of admitted timed-Pico recordings.

PYTHONPATH=src python scripts/ops/recut_timed_episodes.py CAPTURES_ROOT OUT [--fade-ms 400] [--end-ms 200] [--min-gap-ms 25]
    [--dry-run | --list | --partial]

CAPTURES_ROOT holds <recording>/ or <campaign-part>/<recording>/ folders copied
from the rig (admission.json, admitted-bundle/; packing also needs labels.json,
native_pts.json and native.mp4). --list writes OUT as a JSON episode list
(no video decode); otherwise OUT is a packed training bundle.
See trueskate_ai.idm.timed_recut for the rules.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from trueskate_ai.idm.timed_dataset import file_hash
from trueskate_ai.idm.timed_recut import END_MARGIN_US, MIN_SAME_TRACK_GAP_US, TRAIL_FADE_US, pack_recut, recut_list


def sources(root):
    rows = []
    for admission in sorted(Path(root).glob("*/admission.json")) + sorted(Path(root).glob("*/*/admission.json")):
        if json.loads(admission.read_text()).get("status") == "admitted":
            rows.append(dict(folder=admission.parent, campaign=admission.parent.parent.name))
    return rows


def totals(listing):
    total = Counter()
    for r in listing["recordings"]:
        total.update(old=len(r["old_episodes"]), new=len(r["episodes"]), kept=r["changes"]["kept"])
        total.update(f"new_{n}" for _, n in r["episodes"])
        total.update({f"new_{r['split']}": len(r["episodes"])})
        total.update(gap_dropped=len(r["changes"].get("gap_dropped", [])))
        total.update({f"gap_dropped_{r['split']}": len(r["changes"].get("gap_dropped", []))})
    return dict(sorted(total.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fade-ms", type=float, default=TRAIL_FADE_US/1000)
    parser.add_argument("--end-ms", type=float, default=END_MARGIN_US/1000)
    parser.add_argument("--min-gap-ms", type=float, default=MIN_SAME_TRACK_GAP_US/1000,
                        help="drop clips touching a same-finger lift->touch-down gap shorter than this (0: off)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true", help="write OUT as a JSON re-cut episode list")
    parser.add_argument("--partial", action="store_true", help="pack recordings whose movie is present; do not publish")
    args = parser.parse_args()
    fade_us, end_us, gap_us = round(args.fade_ms*1000), round(args.end_ms*1000), round(args.min_gap_ms*1000)
    rows = sources(args.captures)
    if args.dry_run or args.list:
        listing = recut_list([r["folder"] for r in rows], fade_us=fade_us, end_margin_us=end_us, min_gap_us=gap_us,
                             log=lambda m: print(m, flush=True))
        listing["totals"] = totals(listing)
        print(json.dumps(listing["totals"]))
        if args.list:
            if args.out.exists():
                raise FileExistsError(args.out)
            args.out.write_text(json.dumps(listing, indent=1))
    else:
        if args.partial:
            rows = [r for r in rows if (r["folder"]/"native.mp4").exists() and file_hash(r["folder"]/"native.mp4")
                    == json.loads((r["folder"]/"admission.json").read_text())["video_sha256"]]
        print(pack_recut(rows, args.out, fade_us=fade_us, end_margin_us=end_us, min_gap_us=gap_us,
                         log=lambda m: print(m, flush=True), finish=not args.partial))
