"""Prepare the reduced V3 export for recursive replay, preserving original source splits."""
import argparse
import json
from pathlib import Path


def prepare(previous, old_plans, raw, ready):
    if ready["recordings"] != len(raw["gesture_files"]) or ready["checkpoint"] != raw["checkpoint"]:
        raise ValueError("label export incomplete or from another checkpoint")
    used_videos, families = set(previous["prior_videos"]), set(previous["prior_families"])
    seeds = set(map(tuple, previous["admitted_plan_seeds"]))
    assignments = {}
    for p in old_plans:
        seeds.add((p["split"], p["seed"]))
        for seq in p["sequences"]:
            if seq["origin"] != "human-derived":
                continue
            for label, key in [(used_videos, "video_sha256"), (families, "seed_family")]:
                value = seq[key]
                if assignments.setdefault((key, value), p["split"]) != p["split"]:
                    raise ValueError("prior human source crossed splits")
                label.add(value)
    rows = [r for r in previous["recordings"]
            if r["video_sha256"] not in used_videos and r["seed_family"] not in families]
    if not rows or any(r["split"] not in ("train","validation") for r in rows):
        raise ValueError("expected unused, split-assigned human gameplay")
    subset = {r["id"]:raw["gesture_files"][r["id"]] for r in rows}
    return (dict(previous, prior_bundle=ready["training_bundle"], prior_families=sorted(families),
                 prior_videos=sorted(used_videos), admitted_plan_seeds=sorted(seeds), recordings=rows,
                 source_counts={s:sum(r["split"] == s for r in rows) for s in ("train","validation")}),
            dict(raw, gesture_files=subset))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "captures", "label_dir", "out"):
        p.add_argument("--"+key.replace("_","-"), type=Path, required=True)
    a = p.parse_args()
    def read(path):
        return json.loads(path.read_text())
    paths = sorted(a.captures.glob("*/*/plan.json"))
    if not paths:
        p.error("need previous admitted capture plans")
    manifest, raw = prepare(read(a.previous), (read(f) for f in paths), read(a.label_dir/"raw.json"),
                            read(a.label_dir/"READY.json"))
    a.out.mkdir(parents=True, exist_ok=False)
    for name, data in [("recordings.json",manifest), ("raw.json",raw)]:
        (a.out/name).write_text(json.dumps(data,indent=2))
    print(manifest["source_counts"])
