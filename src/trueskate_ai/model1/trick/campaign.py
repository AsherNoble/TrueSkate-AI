"""Explore campaign limits, measured sizing, and preassigned whole-session quotas."""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import math
from pathlib import Path
import os

PARKS = ("Skatepark: Inbound", "SLS 2016 Newark", "SLS 2015: Super Crown",
         "SLS 2015: LosAngeles", "Macba")
# Workshop batch for the fine-tune, user-approved 2026-10-28: the base corpus never saw the
# park the expert footage and the old teacher come from.
EXTENSION_PARKS = ("The Workshop",)
COLLECTION_PARKS = PARKS + EXTENSION_PARKS
DEVICES = ("iPhone_XR", "iPhone_XR2")
SPLITS = (("train", 14), ("validation", 3), ("test", 3))
# Published Modal rates checked 2026-10-27, https://modal.com/pricing.
USD_PER_SECOND = .000222+4*.0000131+64*.00000222
LIMITS = dict(benchmark=1.5, main=21.6, overhead=1.5)  # user: $15 -> $20, then $7 for the Workshop fine-tune, 2026-10-28


class Ledger:
    """Reserve BEFORE cloud dispatch. Failed/unknown work retains its full reservation.

    One campaign file, locked across processes. Only a final metered receipt may lower
    a reservation. Keep cloud startup/build/egress in the overhead category.
    """
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def _transaction(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = json.loads(self.path.read_text()) if self.path.exists() else dict(
                model1_limit_usd=23., model2_reserved_usd=7., entries={})
            yield data
            temp = self.path.with_suffix(".partial")
            with temp.open("w") as stream:
                json.dump(data, stream, indent=2, allow_nan=False)
                stream.flush(); os.fsync(stream.fileno())
            os.replace(temp, self.path)

    def reserve(self, run, category, usd):
        if category not in LIMITS or not math.isfinite(usd) or usd <= 0:
            raise ValueError("positive finite reservation and known category required")
        with self._transaction() as data:
            if run in data["entries"]:
                raise ValueError("run already charged; resume needs a new attempt ID")
            used = sum(e["usd"] for e in data["entries"].values() if e["category"] == category)
            if used+usd > LIMITS[category]+1e-9:
                raise ValueError("campaign category budget exhausted")
            data["entries"][run] = dict(category=category, usd=usd, state="reserved")

    def settle(self, run, usd, *, receipt):
        with self._transaction() as data:
            entry = data["entries"][run]
            if (entry["state"] != "reserved" or not receipt or not math.isfinite(usd)
                    or not 0 <= usd <= entry["usd"]):
                raise ValueError("a final receipt within the reservation is required")
            entry.update(usd=usd, state="metered", receipt=receipt)


@dataclass(frozen=True)
class Benchmark:
    load_s_per_clip: float
    train_s_per_clip: float
    validation_s_per_clip: float
    checkpoint_s: float
    fixed_s: float
    host_bytes_per_clip: int
    peak_gpu_bytes: int


def size_corpus(benchmark: Benchmark, *, remaining_main_usd=15., remaining_phone_s=(28800., 28800.),
                usable_clips_per_phone_s, existing_train=0, existing_validation=0):
    """Largest multiple of 200 with 20% cost headroom, 80% RAM, and both rig caps.

    Collection throughput MUST include retrieval/admission/recovery, not just capture.
    Existing data keeps its split and contributes to compute and RAM forecasts.
    """
    values = [benchmark.load_s_per_clip, benchmark.train_s_per_clip, benchmark.validation_s_per_clip,
              benchmark.checkpoint_s, benchmark.fixed_s, benchmark.host_bytes_per_clip,
              remaining_main_usd, *remaining_phone_s, usable_clips_per_phone_s]
    if not all(math.isfinite(v) and v >= 0 for v in values) or min(
            benchmark.train_s_per_clip, benchmark.host_bytes_per_clip, usable_clips_per_phone_s) <= 0:
        raise ValueError("finite measured costs, memory and collection throughput required")
    def forecast(n):
        train, val = existing_train+.7*n, existing_validation+.15*n
        seconds = (benchmark.fixed_s+(train+val+.30*n)*benchmark.load_s_per_clip+.30*n*benchmark.validation_s_per_clip
                   +60*(train*benchmark.train_s_per_clip+val*benchmark.validation_s_per_clip+benchmark.checkpoint_s))
        return dict(clips=n, forecast_usd=1.2*seconds*USD_PER_SECOND,
                    host_bytes=(train+val)*benchmark.host_bytes_per_clip,
                    phone_s_each=n/2/usable_clips_per_phone_s)
    maximum = int(min(min(remaining_phone_s)*usable_clips_per_phone_s*2,
                      .8*64*2**30/benchmark.host_bytes_per_clip/.85))//200*200
    for n in range(maximum, 199, -200):
        estimate = forecast(n)
        if (estimate["forecast_usd"] <= min(15., remaining_main_usd)
                and estimate["host_bytes"] <= .8*64*2**30):
            return dict(**estimate, feasible=n >= 2000,
                        decision="collect" if n >= 2000 else "report constraint before collection")
    return dict(clips=0, feasible=False, decision="report constraint before collection")


def sessions(total):
    """20 equal sessions per park/device: exactly 70/15/15; assign before capture."""
    if type(total) is not int or total < 2000 or total % 200:
        raise ValueError("at least 2000 clips, a multiple of 200 required")
    quota = total//200
    return [dict(session=f"p{park}-d{device}-{split}-{i:02}", park=name, device=phone,
                 split=split, quota=quota)
            for park, name in enumerate(PARKS) for device, phone in enumerate(DEVICES)
            for split, count in SPLITS for i in range(count)]


def extension_sessions(park, first_index, quota=13):
    """One extension park with the base layout (20 sessions per device, 70/15/15)."""
    if park not in EXTENSION_PARKS:
        raise ValueError("approved extension park required")
    number = COLLECTION_PARKS.index(park)
    rows = [dict(session=f"p{number}-d{device}-{split}-{i:02}", park=park, device=phone, split=split, quota=quota)
            for device, phone in enumerate(DEVICES) for split, count in SPLITS for i in range(count)]
    for offset, row in enumerate(rows):
        row.update(root=row["session"], first_run=2000000 + (first_index + offset)*10001)
    return rows


def admit_quota(rows, plan, *, existing=()):
    """Keep whole-session splits and command duplicates together; surplus stays separate.

    Rows carry preassigned session and realization_id (command identity, not trail).
    Refuse cross-split duplicates, including matches to the unchanged old corpus.
    """
    definitions = {s["session"]: s for s in plan}
    duplicates, counts, accepted, surplus = {}, {}, [], []
    for row in existing:
        duplicates[row["realization_id"]] = row["split"]
    for row in rows:
        session = definitions[row["session"]]
        if any(row[k] != session[k] for k in ("park", "device", "split")):
            raise ValueError("capture differs from preassigned session")
        key, split = row["realization_id"], session["split"]
        if duplicates.setdefault(key, split) != split:
            raise ValueError("duplicate command realization leaks across splits")
        n = counts.get(row["session"], 0)
        (accepted if n < session["quota"] else surplus).append(row)
        counts[row["session"]] = n+1
    shortfall = {s["session"]: s["quota"]-counts.get(s["session"], 0)
                 for s in plan if counts.get(s["session"], 0) < s["quota"]}
    return dict(accepted=accepted, surplus=surplus, shortfall=shortfall, ready=not shortfall)


def material_improvement(old, new):
    """Same new validation corpus only; unsafe predictions already count as failures."""
    reasons = []
    if new["equal_park_pass_0.02"]-old["equal_park_pass_0.02"] < .05-1e-9:
        reasons.append("gain below five percentage points")
    for key in ("timing_pass", "count_accuracy"):
        if new[key] < old[key]-.02-1e-9:
            reasons.append(key+" declines by more than two points")
    # Directional shortfall must be reported separately for pop and flick.
    for family in ("pop", "flick"):
        a, b = old["endpoint_bias"][family], new["endpoint_bias"][family]
        if a is None or b is None or abs(b) >= abs(a):
            reasons.append(family+" endpoint bias not reduced")
    return dict(adopt=not reasons, reasons=reasons)


def freeze_campaign(data_root, assignment_path, out, *, previous=None):
    """Admission output → balanced manifest, using assignments saved BEFORE capture.

    Each session definition adds root/recording; existing manifest rows/splits are
    copied verbatim. No public-test labels are opened here beyond clip admission.
    An incomplete quota produces a report and refuses the training manifest.
    """
    from .dataset import clip_rows, verify_manifest, KIND, SCHEMA, SPLITS as PARTITIONS
    from trueskate_ai.model1.curved.contract import digest, save_json
    root = Path(data_root)
    assignment = json.loads(Path(assignment_path).read_text())
    plan = [s for s in assignment['sessions'] if s['park'] in PARKS]  # extensions: extend_campaign
    total = assignment['total']
    expected = sessions(total)
    if [{k:s[k] for k in expected[0]} for s in plan] != expected:
        raise ValueError('preassigned session quotas differ from campaign')
    mapping = {}
    for session in plan:
        key = session['root']
        if key in mapping: raise ValueError('a recording cannot belong to multiple sessions')
        mapping[key] = session
    rows, excluded = clip_rows(root, sorted({s['root'] for s in plan}))
    for row in rows:
        session = mapping[row['root']]
        meta = json.loads((root/row['sample_dir']/'meta.json').read_text())
        row.update(session=session['session'], split=session['split'], campaign=True,
                   realization_id=digest([dict(payload=g['payload_sha256']) for g in meta['strokes']]),
                   group=session['session'])
    old = []
    if previous:
        old_manifest = verify_manifest(json.loads(Path(previous).read_text()))
        if old_manifest['data_root'] != root.resolve().name:
            raise ValueError('old and new manifest data roots differ')
        old = old_manifest['samples']
    result = admit_quota(rows, plan, existing=[r for r in old if 'realization_id' in r])
    report = dict(total=total,excluded=excluded,surplus=[r['id'] for r in result['surplus']],
                  shortfall=result['shortfall'],ready=result['ready'])
    save_json(Path(out).with_suffix('.quotas.json'), report)
    if not result['ready']:
        raise ValueError('quota shortfall; main training withheld; see quotas report')
    all_rows = old+result['accepted']
    manifest = dict(schema=SCHEMA,kind=KIND,data_root=root.resolve().name,
                    roots=sorted({r['root'] for r in all_rows}),split_rule='campaign-preassigned-sessions-v1',
                    campaign_total=total,counts={s:dict(clips=sum(r['split']==s for r in all_rows),
                    strokes=sum(r['strokes'] for r in all_rows if r['split']==s)) for s in PARTITIONS},
                    excluded=excluded,samples=all_rows)
    manifest['sha256']=digest(manifest)
    verify_manifest(manifest); save_json(Path(out),manifest)
    return manifest


def extend_campaign(data_root, assignment_path, previous, out, *, park):
    """Previous balanced manifest verbatim plus one extension park's preassigned sessions."""
    from .dataset import clip_rows, verify_manifest, SPLITS as PARTITIONS
    from trueskate_ai.model1.curved.contract import digest, save_json
    root = Path(data_root)
    assignment = json.loads(Path(assignment_path).read_text())
    old_manifest = verify_manifest(json.loads(Path(previous).read_text()))
    if old_manifest['data_root'] != root.resolve().name:
        raise ValueError('old and new manifest data roots differ')
    plan = [s for s in assignment['sessions'] if s['park'] == park]
    first = next(i for i, s in enumerate(assignment['sessions']) if s['park'] == park)
    if plan != extension_sessions(park, first):
        raise ValueError('preassigned extension sessions differ')
    mapping = {s['root']: s for s in plan}
    rows, excluded = clip_rows(root, sorted(mapping))
    for row in rows:
        session = mapping[row['root']]
        meta = json.loads((root/row['sample_dir']/'meta.json').read_text())
        row.update(session=session['session'], split=session['split'], campaign=True,
                   realization_id=digest([dict(payload=g['payload_sha256']) for g in meta['strokes']]),
                   group=session['session'])
    old = old_manifest['samples']
    result = admit_quota(rows, plan, existing=[r for r in old if 'realization_id' in r])
    total = old_manifest['campaign_total'] + sum(s['quota'] for s in plan)
    save_json(Path(out).with_suffix('.quotas.json'), dict(total=total, park=park, excluded=excluded,
              surplus=[r['id'] for r in result['surplus']], shortfall=result['shortfall'], ready=result['ready']))
    if not result['ready']:
        raise ValueError('quota shortfall; fine-tune withheld; see quotas report')
    all_rows = old + result['accepted']
    parks = list(old_manifest.get('parks', PARKS)) + [park]
    manifest = dict(old_manifest, roots=sorted({r['root'] for r in all_rows}), campaign_total=total, parks=parks,
                    previous_manifest=old_manifest['sha256'], excluded=old_manifest['excluded']+excluded,
                    counts={s: dict(clips=sum(r['split'] == s for r in all_rows),
                                    strokes=sum(r['strokes'] for r in all_rows if r['split'] == s)) for s in PARTITIONS},
                    samples=all_rows)
    manifest.pop('sha256')
    manifest['sha256'] = digest(manifest)
    verify_manifest(manifest); save_json(Path(out), manifest)
    return manifest


def _sample_campaign_run(number, attempt):
    """Exact 50/25/25 categories in each block of four seeded commands."""
    import numpy as np
    from .sampling import (sample_gesture, _pick, KICKFLIP_RUNS, RUN_LENGTHS, MAX_GAP_MS)
    rng=np.random.default_rng([20261027,number,attempt])
    category=number%4
    if category<2:
        kind='kickflip_shaped'; families=_pick(rng,KICKFLIP_RUNS)
    elif category==2:
        kind='isolated_fast'; families=(_pick(rng,(("pop",1),("flick",1))),)
    else:
        kind='mixed'; families=tuple(_pick(rng,(("push",1),("catch",1),("random",2)))
                                    for _ in range(_pick(rng,RUN_LENGTHS)))
    gestures=[]; redraws=0
    for family in families:
        for _ in range(200):
            gesture,n=sample_gesture(rng,family); redraws+=n
            if kind!='isolated_fast' or gesture.times_ms[-1]<=200: break
        else: raise ValueError('no fast isolated command in bounded draws')
        gestures.append(gesture.to_dict())
    return dict(number=number,seed=[20261027,number,attempt],kind=kind,strokes=gestures,
                gaps_ms=[int(rng.integers(0,MAX_GAP_MS+1)) for _ in gestures[1:]],redraws=redraws)


class RigLedger(Ledger):
    """Independent per-phone eight-hour ceiling; unknown attempts stay fully charged."""
    def reserve(self, attempt, device, seconds):
        if device not in DEVICES or not math.isfinite(seconds) or not 0 < seconds <= 28800:
            raise ValueError('known phone and finite active-time cap required')
        with self._transaction() as data:
            if attempt in data['entries']: raise ValueError('rig attempt already reserved')
            used=sum(e['seconds'] for e in data['entries'].values() if e['device']==device)
            if used+seconds>28800: raise ValueError('eight active hours exhausted on '+device)
            data['entries'][attempt]=dict(device=device,seconds=seconds,state='reserved')

    def settle(self, attempt, seconds, *, receipt):
        with self._transaction() as data:
            row=data['entries'][attempt]
            if row['state']!='reserved' or not receipt or not 0<=seconds<=row['seconds']:
                raise ValueError('finite elapsed receipt within rig reservation required')
            row.update(seconds=seconds,state='measured',receipt=receipt)


def sample_campaign_run(number):
    """Keep the requested mixture after the native-clip scheduling fit check."""
    from .schedule import nominal_span_s, MAX_RUN_SPAN_S
    for attempt in range(200):
        run=_sample_campaign_run(number,attempt)
        if nominal_span_s(run)<=MAX_RUN_SPAN_S:
            return run
    raise ValueError('no complete campaign sequence fits a native clip in bounded draws')
