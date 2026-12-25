"""Round-3 human footage: drop exact sha256 dupes only, split by file, write export manifests.

Minimal by operator request: no near-duplicate matching or content screening. Files with the same
rounded duration (any resolution) are kept in one split (cheap guard against copy leakage).
"""
import json, random, re, sys
from collections import defaultdict
from pathlib import Path

OUT = Path(sys.argv[1]); SRC = Path(sys.argv[2]); OLD = Path(sys.argv[3])  # OLD = HUMAN-FOOTAGE-20261207/SHA256SUMS
R = [json.loads(l) for l in (OUT / "inventory.jsonl").open()]
old = {}
for line in OLD.read_text().splitlines():
    h, name = line.split(None, 1)
    old[h] = name.strip()
VAL_OLD = {h for h, n in old.items() if "20-31-49" in n}
TARGET = 9 / 19.5

decisions, kept = [], {}
for r in sorted(R, key=lambda r: (-r["size_bytes"], r["file"])):
    w, h = sorted([r["width"] or 0, r["height"] or 0])
    aspect = w / h if h else 0
    reason = None
    if r["sha256"] in kept:
        reason = f"exact-duplicate-of:{kept[r['sha256']]['file']}"
    # Operator decision 2026-12-09: exclude exact duplicates only. Off-aspect files are flagged, not dropped.
    decisions.append(dict(file=r["file"], sha256=r["sha256"], duration_s=r["duration_s"], width=r["width"],
                          height=r["height"], avg_fps=r["avg_fps"], codec=r["codec"], keep=reason is None, off_aspect=abs(aspect - TARGET) > 0.01,
                          reason=reason or "kept"))
    if reason is None or r["sha256"] not in kept:
        kept.setdefault(r["sha256"], r) if reason is None else None

usable = [r for r in R if r["sha256"] in kept and kept[r["sha256"]] is r]
def rid(r):
    if r["sha256"] in old:
        m = re.search(r"(\d\d-\d\d-\d{4}) (\d\d-\d\d-\d\d)", old[r["sha256"]])
        return f"human-{m.group(1)}-{m.group(2)}"
    stem = re.sub(r"[^A-Za-z0-9]+", "-", Path(r["file"]).stem).strip("-")
    return f"human-r3-{stem}-{r['sha256'][:8]}"

groups = defaultdict(list)
for r in usable:
    groups[round(r["duration_s"])].append(r)
glist = sorted(groups.values(), key=lambda g: g[0]["sha256"])
total = sum(r["duration_s"] for r in usable)
split = {}
for g in glist:
    for r in g:
        if r["sha256"] in old:
            for x in g: split[x["sha256"]] = "validation" if r["sha256"] in VAL_OLD else "train"
rng = random.Random(20261209)
rest = [g for g in glist if g[0]["sha256"] not in split]
rng.shuffle(rest)
val_s = sum(r["duration_s"] for r in usable if split.get(r["sha256"]) == "validation")
for g in rest:
    d = sum(r["duration_s"] for r in g)
    s = "validation" if val_s + d <= 0.15 * total and d <= 0.05 * total else "train"
    if s == "validation": val_s += d
    for r in g: split[r["sha256"]] = s

recs = [dict(id=rid(r), video=str(SRC / r["file"]), sha256=r["sha256"], split=split[r["sha256"]],
             duration_s=round(r["duration_s"], 3), round=("round1-20261207" if r["sha256"] in old else "round3-20261209"))
        for r in sorted(usable, key=lambda r: rid(r))]
assert len({x["id"] for x in recs}) == len(recs)
(OUT / "recordings.json").write_text(json.dumps(dict(recordings=recs), indent=1))
(OUT / "recordings-new-only.json").write_text(json.dumps(dict(recordings=[x for x in recs if x["round"] != "round1-20261207"]), indent=1))
(OUT / "decisions.json").write_text(json.dumps(decisions, indent=1))
(OUT / "unique-spans.json").write_text(json.dumps([dict(file=x["video"], start_s=0.0, end_s=x["duration_s"], id=x["id"], split=x["split"]) for x in recs], indent=1))
h = lambda xs: round(sum(xs) / 3600, 3)
summ = dict(files=len(R), hours=h(r["duration_s"] for r in R),
            exact_dupe=dict(files=sum(d["reason"].startswith("exact") for d in decisions), hours=h(d["duration_s"] for d in decisions if d["reason"].startswith("exact"))),
            excluded={}, usable=dict(files=len(recs), hours=h(x["duration_s"] for x in recs)),
            splits={s: dict(files=sum(x["split"] == s for x in recs), hours=h(x["duration_s"] for x in recs if x["split"] == s)) for s in ("train", "validation")},
            off_aspect_kept=dict(files=sum(d["keep"] and d["off_aspect"] for d in decisions), hours=h(d["duration_s"] for d in decisions if d["keep"] and d["off_aspect"])),
            old_round_found=sum(x["round"] == "round1-20261207" for x in recs),
            new_only=dict(files=sum(x["round"] != "round1-20261207" for x in recs), hours=h(x["duration_s"] for x in recs if x["round"] != "round1-20261207")))
for d in decisions:
    if not d["keep"] and not d["reason"].startswith("exact"):
        k = d["reason"].split(":")[0]
        e = summ["excluded"].setdefault(k, dict(files=0, hours=0)); e["files"] += 1; e["hours"] += d["duration_s"] / 3600
for e in summ["excluded"].values(): e["hours"] = round(e["hours"], 3)
(OUT / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
