"""Plan a finite V4 tranche using admitted counts from previously closed tranches."""
import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path

from collect_timed_pico_capture import file_hash, load, verify_plan
from trueskate_ai.collection.skateboards import PARKS, SLOTS

TARGET = 17361
RECIPES = ("random", "v2", "v3")


def recipe_of(plan, teachers):
    sequences = plan["sequences"]
    if sequences and all(s["origin"] == "procedural" for s in sequences):
        return "random"
    digests = {s["teacher"]["checkpoint"] for s in sequences if s.get("label_origin") == "model1-prediction"}
    if not digests:
        return "legacy-mixed"  # the two historical R4a baseline plans
    if len(digests) != 1 or next(iter(digests)) not in teachers:
        raise ValueError("unknown or conflicting teacher provenance")
    return teachers[digests.pop()]


def allocation(histories, pools, park_inputs, teachers, limit, remote_dir):
    if not 1 <= limit <= 1500 or not park_inputs or set(park_inputs) - set(PARKS):
        raise ValueError("need qualified park inputs and a bounded tranche")
    cells = [(p,s) for p in PARKS if p in park_inputs for s in SLOTS]
    totals, by_cell, by_recipe_cell, by_split = Counter(), Counter(), Counter(), Counter()
    park_clips = Counter()
    reserved, closures = set(), set()
    for h in histories:
        if h["manifest_sha256"] in closures or reserved.intersection(h["reserved_ids"]):
            raise ValueError("duplicate tranche or reused recording ID")
        closures.add(h["manifest_sha256"])
        reserved.update(h["reserved_ids"])
        for r in h["admitted"]:
            n = r["clips"]
            key = (r["park"],r["skateboard"])
            totals[r["recipe"]] += n
            by_cell[key] += n
            park_clips[r["park"]] += n
            by_recipe_cell[r["recipe"],key] += n
            by_split[r["split"]] += n
    budget = min(limit, TARGET-sum(totals.values()))
    if budget <= 0:
        raise ValueError("V4 admitted quota already filled")
    available = defaultdict(deque)
    for recipe, index in pools.items():
        for split, rows in load(index)["bulk"].items():
            available[recipe,split].extend((index.parent,r) for r in rows if r["id"] not in reserved)
    records = defaultdict(list)
    quotas = Counter()
    artifacts = {}
    while budget:
        cell = min(cells, key=lambda c: (park_clips[c[0]], by_cell[c]+quotas[c]))
        candidates = [v for v in RECIPES if any(available[v,s] for s in ("train","validation","test"))]
        if not candidates:
            raise ValueError("fresh plans exhausted")
        recipe = min(candidates, key=lambda x:(totals[x], by_recipe_cell[x,cell], RECIPES.index(x)))
        # Two full 73-clip takes per cell, with a third fresh source in reserve.
        goal = min(budget,146)
        for _ in range(3):
            splits = [s for s in ("train","validation","test") if available[recipe,s]]
            if not splits:
                break
            split = min(splits,key=lambda s:by_split[s]/{"train":.75,"validation":.15,"test":.10}[s])
            folder, entry = available[recipe,split].popleft()
            plan_file = folder/entry["plan"]
            plan = load(plan_file)
            if (file_hash(plan_file)!=entry["sha256"] or recipe_of(plan, teachers)!=recipe
                    or entry["id"] in reserved or plan["split"]!=split or plan["seed"]!=entry["seed"]):
                raise ValueError("pool identity or provenance mismatch: "+entry["id"])
            verify_plan(plan)
            if set(park_inputs[cell[0]]) != {"park_reference","display_cadence_qualification"}:
                raise ValueError("missing per-park reference or cadence evidence")
            rid = entry["id"]
            records[cell].append(dict(id=rid, plan=str(remote_dir/(rid+".json")),
                                      park=cell[0], skateboard=cell[1], retain_recut_frames=True, **park_inputs[cell[0]]))
            reserved.add(rid)
            artifacts[rid] = plan_file
            by_split[split] += goal/3
        quotas[cell] += goal
        park_clips[cell[0]] += goal
        totals[recipe] += goal
        by_recipe_cell[recipe,cell] += goal
        budget -= goal
    manifest=dict(schema="pico-timed-capture-campaign-v1",
                  quotas=[dict(park=p,skateboard=s,clips=quotas[p,s]) for p,s in cells if quotas[p,s]],
                  recordings=[r for cell in cells for r in records[cell]])
    return manifest, artifacts


if __name__ == "__main__":
    import shutil
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--closed",nargs="*",type=Path,default=[])
    for version in RECIPES:
        p.add_argument("--"+version,type=Path)
    p.add_argument("--teachers",required=True,type=Path,help="JSON map of actual checkpoint SHA-256 to v2 or v3")
    p.add_argument("--park-inputs",required=True,type=Path)
    p.add_argument("--remote-plans",required=True,type=Path)
    p.add_argument("--limit",type=int,default=1500)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    manifest,files=allocation([load(f) for f in a.closed],{v:getattr(a,v) for v in RECIPES if getattr(a,v)},
                              load(a.park_inputs),load(a.teachers),a.limit,a.remote_plans)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"plans").mkdir()
    for rid,src in files.items():
        shutil.copyfile(src,a.out/"plans"/(rid+".json"))
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
