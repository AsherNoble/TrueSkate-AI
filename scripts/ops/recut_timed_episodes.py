"""Offline trail-aware re-cut of admitted timed-Pico recordings into one training bundle.

PYTHONPATH=src python scripts/ops/recut_timed_episodes.py CAPTURES_ROOT OUT [--fade-ms 400] [--dry-run]

CAPTURES_ROOT holds <campaign-part>/<recording>/ folders copied from the rig
(admission.json, labels.json, native_pts.json, native.mp4, admitted-bundle/).
See trueskate_ai.idm.timed_recut for the rule.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from trueskate_ai.idm.timed_dataset import episode_selection, file_hash
from trueskate_ai.idm.timed_recut import TRAIL_FADE_US, pack_recut, recut_episodes


def sources(root):
    rows = []
    for admission in sorted(Path(root).glob("*/*/admission.json")):
        if json.loads(admission.read_text()).get("status") == "admitted":
            rows.append(dict(folder=admission.parent, campaign=admission.parent.parent.name))
    return rows


def dry_run(rows, fade_us):
    total = Counter()
    for row in rows:
        folder = row["folder"]
        admission = json.loads((folder/"admission.json").read_text())
        old = json.loads((folder/"admitted-bundle"/"bundle.json").read_text())["recordings"][0]
        _, _, summary = recut_episodes(json.loads((folder/"native_pts.json").read_text()),
                                       json.loads((folder/"labels.json").read_text()),
                                       admission["episodes"], episode_selection(old), fade_us=fade_us)
        total.update(old=summary["old"], new=summary["new"], kept=summary["kept"])
    return dict(total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fade-ms", type=float, default=TRAIL_FADE_US/1000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--partial", action="store_true", help="pack recordings whose movie is present; do not publish")
    args = parser.parse_args()
    fade_us = round(args.fade_ms*1000)
    rows = sources(args.captures)
    if args.dry_run:
        print(json.dumps(dry_run(rows, fade_us)))
    else:
        if args.partial:
            rows = [r for r in rows if (r["folder"]/"native.mp4").exists() and file_hash(r["folder"]/"native.mp4")
                    == json.loads((r["folder"]/"admission.json").read_text())["video_sha256"]]
        print(pack_recut(rows, args.out, fade_us=fade_us, log=lambda m: print(m, flush=True), finish=not args.partial))
