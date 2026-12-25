"""Plan a finite V4 tranche using admitted counts from previously closed tranches."""
import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path

from collect_timed_pico_capture import file_hash, load, verify_plan
from trueskate_ai.collection.pico_training_schedule import check_replay_movement, replay_movement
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


def _choice_order(blocks, recipes, inventory, totals, by_cell):
    """Return a deficit-ordered tuple of recipe names or None if no such tuple fits.

    The caller has already computed the park and board quotas. Every block
    takes up to three consecutive fresh rows from its recipe. Row order inside
    a recipe is immaterial to the number used. Row verification is separate.
    """
    from functools import lru_cache

    amounts = Counter()
    for cell, goal in blocks:
        amounts[cell] += goal
    cells = tuple(amounts)
    required = tuple((amounts[cell] + 72) // 73 for cell in cells)
    targets = tuple(cells.index(cell) for cell, _ in blocks)
    initial = tuple(inventory[r] for r in recipes)
    missing = frozenset(range(len(recipes))) if len(cells) >= 3 else frozenset()

    def step(i, stock, need, missing, k):
        used = min(3, stock[k])
        amounts = list(stock)
        amounts[k] -= used
        rest = list(need)
        cell = targets[i]
        rest[cell] = max(0, rest[cell] - used)
        return i + 1, tuple(amounts), tuple(rest), missing - {k}

    @lru_cache(maxsize=4096)
    def feasible(i, stock, need, missing):
        if len(missing) > len(blocks) - i or sum(need) > sum(stock):
            return False
        if i == len(blocks):
            return not any(need)
        if any(need[j] and j not in targets[i:] for j in range(len(need))):
            return False
        return any(n and feasible(*step(i, stock, need, missing, k)) for k, n in enumerate(stock))

    # Skip a preferred choice only if its suffix could not fill the very
    # same quotas with this row consumption rule. At most 11 blocks in V4.
    stock, need = initial, required
    sums, at_cell = Counter(totals), Counter(by_cell)
    choices = []
    for i, (cell, goal) in enumerate(blocks):
        def rank(k):
            r = recipes[k]
            return sums[r], at_cell[r, cell], k
        for k in sorted(range(len(recipes)), key=rank):
            if stock[k]:
                nxt = step(i, stock, need, missing, k)
                if feasible(*nxt):
                    _, stock, need, missing = nxt
                    recipe = recipes[k]
                    sums[recipe] += goal
                    at_cell[recipe, cell] += goal
                    choices.append(recipe)
                    break
        else:
            return None
    return tuple(choices)


def allocation(histories, pools, park_inputs, teachers, limit, remote_dir, *, ensure_mix=False, only_cell=None):
    """Optionally enforce the existing downstream three-recipe preparation check."""
    if type(ensure_mix) is not bool:
        raise ValueError("expected an explicit mix setting")
    if not 1 <= limit <= 1500 or not park_inputs or set(park_inputs) - set(PARKS):
        raise ValueError("need qualified park inputs and a bounded tranche")
    cells = [(p,s) for p in PARKS if p in park_inputs for s in SLOTS]
    if only_cell is not None:
        if only_cell not in cells or limit != 73 or not ensure_mix:
            raise ValueError("one reviewed 73-clip validation cell required")
        cells = [only_cell]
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
    # Park and board deficits depend only on clip counts. Work them out
    # first so a repeated cell is never mistaken for a distinct quota.
    blocks = []
    while budget:
        cell = min(cells, key=lambda c: (park_clips[c[0]], by_cell[c]+quotas[c]))
        goal = min(budget,146)
        blocks.append((cell, goal))
        quotas[cell] += goal
        park_clips[cell[0]] += goal
        budget -= goal
    moved = defaultdict(Counter)
    order = None
    if ensure_mix:
        stock = {v: sum(len(available[v, s]) for s in ("train", "validation", "test")) for v in RECIPES}
        if len(quotas) >= 3 and not all(stock.values()):
            raise ValueError("fresh plans exhausted for required recipe mix")
        order = _choice_order(blocks, RECIPES, stock, totals, by_recipe_cell)
        if order is None:
            raise ValueError("insufficient plans for required mix and quota at 73 clips per recording")
    for i, (cell, goal) in enumerate(blocks):
        candidates = [v for v in RECIPES if any(available[v,s] for s in ("train","validation","test"))]
        if not candidates:
            raise ValueError("fresh plans exhausted")
        if order is None:
            recipe = min(candidates, key=lambda x:(totals[x], by_recipe_cell[x,cell], RECIPES.index(x)))
        else:
            recipe = order[i]
            if recipe not in candidates:
                raise ValueError("insufficient plans for selected recipe")
        # Two full 73-clip takes per cell, with a third fresh source in reserve.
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
            moving, contacts = replay_movement([plan])
            moved[recipe].update(moving=moving, contacts=contacts)
            if set(park_inputs[cell[0]]) != {"park_reference","display_cadence_qualification"}:
                raise ValueError("missing per-park reference or cadence evidence")
            rid = entry["id"]
            records[cell].append(dict(id=rid, plan=str(remote_dir/(rid+".json")),
                                      park=cell[0], skateboard=cell[1], retain_recut_frames=True, **park_inputs[cell[0]]))
            reserved.add(rid)
            artifacts[rid] = plan_file
            by_split[split] += goal/3
        totals[recipe] += goal
        by_recipe_cell[recipe,cell] += goal
    for recipe, count in moved.items():
        try:
            check_replay_movement(count["moving"], count["contacts"])
        except ValueError as exc:
            raise ValueError(f"{recipe} pool is not fit to collect: {exc}") from None
    if ensure_mix and len(quotas) >= 3 and set(order) != set(RECIPES):
        raise ValueError("incomplete recipe mix")
    # Multiple blocks can merge into one quota. A spare from the first
    # block is still available to that same park and board in the second.
    if ensure_mix and any(73 * len(records[c]) < n for c,n in quotas.items()):
        raise ValueError("insufficient plans for quota at 73 clips per recording")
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
