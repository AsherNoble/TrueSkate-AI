"""Write the finger file for a set of timed IDM recordings, and the catalogue of touches to label.

Reads each recording's execution labels and plan, the operator's role review and any
exported touch batches. It never edits them. Rerun after a labelling export or new recordings.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))

from trueskate_ai.idm import finger_labels as fl  # noqa: E402


def bundles(paths):
    for path in paths:
        found = [path] if path.is_file() else sorted(path.rglob("bundle.json"))
        if not found:
            raise ValueError(f"no bundle.json under {path}")
        for bundle in found:
            for row in json.loads(bundle.read_text())["recordings"]:
                yield row, bundle.parent/row["labels"]


def find_plans(roots, wanted):
    """Every distinct version of each recording's plan: <id>.json or <id>/plan.json."""
    plans = {}
    for root in roots:
        for path in root.rglob("*.json"):
            name = path.parent.name if path.name == "plan.json" else path.stem
            if name not in wanted:
                continue
            data = json.loads(path.read_text())
            if not isinstance(data, dict) or not {"gestures", "sequences"} <= data.keys():
                continue
            versions = plans.setdefault(name, [])
            if not any(v["gestures"] == data["gestures"] and v["sequences"] == data["sequences"] for v in versions):
                versions.append(data)
    return plans


def match_plan(name, labels, versions):
    """The plan that was executed. Retimed copies may also match, but must name the same sources."""
    matches, reason = [], "no plan found"
    for plan in versions:
        try:
            origin = [(c["gesture_id"], kind, g.get("source_gesture_index"), g.get("source_down_us"),
                       s.get("gesture_sha256"), g.get("role")) for c, g, s, kind in fl.trace(labels, plan)]
        except ValueError as error:
            reason = str(error)
            continue
        matches.append((origin, plan))
    if not matches or any(origin != matches[0][0] for origin, _ in matches):
        raise ValueError(f"{name}: {'plan versions disagree' if matches else reason}")
    return matches[0][1]


def read_batches(folders):
    batches = []
    for folder in folders:
        exports = sorted(folder.glob("roles-*.json"))
        if exports:
            batches.append((json.loads((folder/"batch.json").read_text()), json.loads(exports[-1].read_text())))
    return batches


def build(rows, plans, review, batches):
    """``plans`` holds the matched plan of each recording."""
    reviewed, found = fl.review_index(review), fl.touch_index(batches)
    recordings, problems, before = {}, [], Counter()
    for row, path in rows:
        name = row["id"]
        if name in recordings:
            raise ValueError(f"recording appears twice: {name}")
        labels = json.loads(path.read_text())
        try:
            touches, issues = fl.resolve(labels, plans[name], reviewed, found)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        digest = fl.file_sha256(path)
        recordings[name] = dict(split=row["split"], labels_sha256=digest, touches=touches)
        fl.apply(labels, recordings[name], digest)
        problems += [dict(recording=name, **issue) for issue in issues]
        # What the old recording-wide flag did with the same touches.
        enforced = "enforced" if any(labels["roles_known"]) else "ignored"
        for t in touches.values():
            kind = "random" if t["reason"] == "random" else "operator" if t["finger"] in fl.FINGERS else "unknown"
            before[f"{kind}/{enforced}"] += 1
    return dict(schema=fl.SCHEMA, recordings=recordings, problems=problems,
                summary=dict(recordings=len(recordings), old_flag=dict(sorted(before.items())),
                             **fl.summarise(recordings)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, nargs="+", required=True, help="bundle.json files or folders of them")
    parser.add_argument("--plans", type=Path, nargs="+", required=True, help="folders searched for plans")
    parser.add_argument("--review", type=Path, required=True, help="role-assignments.json")
    parser.add_argument("--touch-batches", type=Path, nargs="*", default=(), help="labelling batch folders")
    parser.add_argument("--sources", type=Path, nargs="*", default=(), help="IDM label folders; also writes catalogue.json")
    parser.add_argument("--movies", type=Path, help="recordings.json locating each original movie (with --sources)")
    parser.add_argument("--paths", type=Path, help="label folder of an IDM with full paths, drawn on the page (with --sources)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(bundles(args.bundles))
    plans = find_plans(args.plans, {row["id"] for row, _ in rows})
    plans = {row["id"]: match_plan(row["id"], json.loads(path.read_text()), plans.get(row["id"], ()))
             for row, path in rows}
    result = build(rows, plans, json.loads(args.review.read_text()), read_batches(args.touch_batches))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")))
    print(json.dumps(dict(result["summary"], problems=len(result["problems"]), sha256=fl.file_sha256(args.out)), indent=1))
    for problem in result["problems"][:20]:
        print(problem)
    if args.sources:
        from trueskate_ai.policy.scene.finger_touches import catalogue
        found = catalogue(rows, plans, args.sources, json.loads(args.movies.read_text()), args.paths)
        path = args.out.with_name("catalogue.json")
        path.write_text(json.dumps(found))
        print("touches to label:", dict(Counter(m["split"]+("/line" if t.get("moves") else "/point")
                                                for m in found["movies"] for t in m["touches"])), path)


if __name__ == "__main__":
    main()
