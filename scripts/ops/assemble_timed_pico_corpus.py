"""Assemble registered recordings from one or more finite XR2 capture campaigns.

PYTHONPATH=src:scripts/ops python scripts/ops/assemble_timed_pico_corpus.py \
    --campaign MANIFEST RUN_DIRECTORY [--campaign ...] --out NEW_BUNDLE [--full]
"""
import argparse
from collections import Counter, defaultdict, deque
import errno
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from run_timed_pico_campaign import read_campaign
from collect_timed_pico_capture import capture_plan
from trueskate_ai.model1.timed_dataset import (BUNDLE_SCHEMA, file_hash, load_bundle, query_grid,
                                              episode_selection,episode_union)
from trueskate_ai.model1.timed_contacts import STEP_US
from trueskate_ai.model1.timed_metrics import layouts, speed_band
from xr2_timed_paths.export_game_labels import verify_export
from trueskate_ai.collection.skateboards import condition, condition_name, CATALOGUE, PARKS, SLOTS, quotas
from trueskate_ai.control import pico_timed_path as timed

TARGET = {120: 333, 300: 334, 600: 333}
MEMBERS = ("frames", "pts", "labels")


def read(path):
    return json.loads(path.read_text())


def registered(folder, entry, plan):
    admission = read(folder / "admission.json")
    capture = read(folder / "capture.json")
    original = Path(entry["plan"])
    cadence = capture.get("frame_witness_source") == "game-display-cadence"
    if capture.get("status") != "captured" or read(original) != plan:
        raise ValueError(f"incomplete capture or changed registered source plan: {entry['id']}")
    expected_plan = capture_plan(original,cadence=True) if cadence else plan
    if cadence and expected_plan.get("timing_parent_sha256") == file_hash(original):
        if file_hash(folder/"source-plan.json") != file_hash(original):
            raise ValueError(f"compact timing source bytes differ for {entry['id']}")
    if (admission.get("schema") != "pico-timed-capture-admission-v1"
            or admission.get("status") != "admitted" or admission.get("id") != entry["id"]
            or read(folder / "plan.json") != expected_plan):
        raise ValueError(f"registration or source plan differs for {entry['id']}")
    if (folder/'raw-acquisition.json').is_file():
        from campaign_deferred_cleanup import verify_capture_cleanup
        verify_capture_cleanup(folder)
    labels = verify_export(folder)
    saved = folder / "admitted-bundle"
    hashes = {}
    identity, records = load_bundle(saved / "bundle.json", member_hashes=hashes)
    if len(records) != 1 or identity != admission["bundle_digest"]:
        raise ValueError(f"registered bundle bytes changed for {entry['id']}")
    row, _, times, packed_labels = records[0]
    ids = ("id", "group", "split", "park", "episodes")
    expected = (entry["id"], entry["id"], plan["split"], entry["park"],
                admission["episodes"])
    src = labels["source"]
    if (tuple(row[k] for k in ids) != expected or condition(row) != condition(entry) or packed_labels != labels
            or episode_selection(row)!=episode_selection(admission)
            or file_hash(folder / "labels.json") != admission["labels_sha256"]
            or any(admission[k] != src[k] for k in ("video_sha256", "receipts_sha256", "clock_evidence_sha256"))
            or not np.array_equal(times, np.rint(np.asarray(read(folder / "native_pts.json"))*1e6))):
        raise ValueError(f"registered recording differs from its raw capture: {entry['id']}")
    return dict(row=row, times=times, labels=labels, saved=saved, sequences=expected_plan["sequences"],
                bundle_digest=identity, hashes=hashes[entry["id"]])


def check_source_split(seq, plan, entry, assignments):
    """Preserve historical partition provenance but enforce the actual v1 partition.

    Reviewed source libraries may repartition a historical train movie into
    validation/test. Only all descendants' destination split establishes the
    current leakage boundary; retain the original split untouched. Legacy
    deck rows without an explicit destination split keep their former rule.
    """
    dest=plan["split"]
    recursive="skateboard" in entry or bool(plan.get("reviewed_only"))
    historical=seq.get("source_split")
    if not isinstance(historical,str) or not historical.strip():
        raise ValueError("missing historical human source split provenance")
    if seq.get("split",None if recursive else historical)!=dest:
        raise ValueError("human source destination split differs from its capture plan")
    def identity(value):
        return isinstance(value,str) and bool(value.strip())
    family,video=seq.get("seed_family"),seq.get("video_sha256")
    if not identity(family) or not identity(video):
        raise ValueError("missing human source identity")
    keys=[("family",family),("video",video)]
    collection,recording=seq.get("source_collection"),seq.get("source_recording")
    if identity(collection) and identity(recording):
        keys.append(("recording",collection,recording))
    elif recursive:
        raise ValueError("missing recursive human collection and recording identity")
    for key in keys:
        if assignments.setdefault(key,dest)!=dest:
            raise ValueError("human source family leaks across campaign splits")


def collect(campaigns, *, full=False):
    families, videos, recordings, pending = {}, set(), {}, {}
    inputs = {(Path(m).resolve(), Path(r).resolve()) for m,r in campaigns}
    for manifest, root in campaigns:
        source = read(manifest)
        state = read(root / "campaign.json")
        if file_hash(manifest) != state["manifest_sha256"]:
            raise ValueError("campaign ledger belongs to another manifest")
        epoch = None
        if source.get('physical_epoch') or state.get('physical_epoch'):
            from physical_profile_epoch import validate_epoch
            epoch = validate_epoch(manifest, root, state)
        carry = state.get('prior_pilot_smoke')
        if carry:
            from prior_pilot_smoke import validate_binding
            validate_binding(manifest, carry)
            if full and (Path(carry['pilot_manifest']).resolve(), Path(carry['pilot_root']).resolve()) not in inputs:
                raise ValueError('full corpus must include the exact carried pilot campaign')
        for entry in read_campaign(manifest):
            name = entry["id"]
            if name in recordings or name in pending:
                raise ValueError(f"duplicate recording ID across campaigns: {name}")
            plan = read(Path(entry["plan"]))
            if 'skateboard' in entry and timed.physical_step(plan) != timed.STEP_US and not epoch:
                raise ValueError('nondefault physical recording plan lacks an independently qualified epoch')
            for seq in plan["sequences"]:
                if seq["origin"] == "human-derived":
                    check_source_split(seq,plan,entry,families)
            status = state["recordings"].get(name, "pending capture")
            if status != "admitted":
                pending[name] = status
                continue
            capture = registered(root / name, entry, plan)
            selection=episode_selection(capture['row'])
            from run_timed_pico_campaign import overlap_policy
            policy=overlap_policy(state,entry)
            if (bool(selection)!=bool(policy) or (selection and
                    (selection['stride_frames'] not in policy['strides'] or len(capture['row']['episodes'])>policy['cap']))):
                raise ValueError('registered native overlap selection differs from prospective campaign policy: '+name)
            video = capture["labels"]["source"]["video_sha256"]
            if video in videos:
                raise ValueError("duplicate physical recording across campaigns")
            videos.add(video)
            recordings[name] = capture
    return recordings, pending


def choose(recordings):
    # Interleave capture conditions for each length so a long train batch
    # cannot consume an entire quota before later validation recordings.
    available = {length: defaultdict(deque) for length in TARGET}
    for name, capture in recordings.items():
        row = capture["row"]
        condition = (row["split"], row["park"], condition_name(row))
        for start, length in row["episodes"]:
            available[length][condition].append((name, start))
    selected = defaultdict(list)
    for length, groups in available.items():
        active = deque(groups[k] for k in sorted(groups))
        for _ in range(TARGET[length]):
            if not active:
                break
            group = active.popleft()
            name, start = group.popleft()
            selected[name].append([start, length])
            if group:
                active.append(group)
    return {name: sorted(episodes) for name, episodes in selected.items()}


def coverage(recordings, selected):
    totals, split_counts, parks, skateboards = Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    origin, complete, speed, layout, contact_counts = (Counter() for _ in range(5))
    split_origins = defaultdict(Counter)
    seconds = unique_seconds = 0.
    clip_frames = unique_frames = 0
    overlap_clips = Counter()
    admitted_sequences = {}
    for name, episodes in selected.items():
        cap = recordings[name]
        row, times, labels = cap["row"], cap["times"], cap["labels"]
        by_gesture = {gid: seq for seq in cap["sequences"] for gid in seq["gesture_ids"]}
        included = defaultdict(set)
        for start, n in episodes:
            totals[n] += 1
            split_counts[row["split"]][n] += 1
            if "skateboard" in row:
                skateboards[row["park"]][row["skateboard"]] += 1
            else:
                parks[row["park"]][condition_name(row)] += 1
            first, last = times[start], times[start+n-1]
            seconds += (last-first)/1e6
            clip_frames+=n
        # A repeated native frame is a real clip membership, not a new
        # independent physical recording or reference contact. Report both.
        selection=episode_selection(row)
        if selection:
            overlap_clips[str(selection['stride_frames'])]+=len(episodes)
        unique=episode_union(episodes) if selection else episodes
        for start,n in unique:
            first,last=times[start],times[start+n-1]
            unique_seconds+=(last-first)/1e6
            unique_frames+=n
            q = query_grid(first, last)
            events = [c for c in labels["contacts"] if q[0]<=c["down_us"]<c["up_us"]<q[-1]+STEP_US]
            for c in events:
                seq = by_gesture[c["gesture_id"]]
                included[seq["sequence_id"]].add(c["gesture_id"])
                contact_counts[seq["origin"]] += 1
                speed[speed_band(c)] += 1
                for combination in layouts(c, events):
                    # Geometry always identifies physical track slots; an unlabelled
                    # source gesture has no confirmed anatomical finger identity.
                    layout[combination.replace("index","track-0").replace("middle","track-1")] += 1
        for seq in cap["sequences"]:
            seen = included[seq["sequence_id"]]
            if seen:
                origin[seq["origin"]] += 1
                split_origins[row["split"]][seq["origin"]] += 1
                if seen == set(seq["gesture_ids"]):
                    complete[seq["origin"]] += 1
        admitted_sequences[name] = {key: sorted(gids) for key,gids in included.items() if gids}
    return dict(episodes=dict(totals), target=TARGET, split_episodes=dict(split_counts),
                park_skateboard_episodes=[dict(park=park, skateboard=slot, clips=n)
                                         for park, boards in skateboards.items() for slot,n in boards.items()],
                park_deck_episodes=dict(parks), summed_first_to_last_frame_seconds=seconds,
                unique_native_first_to_last_frame_seconds=unique_seconds,
                clip_native_frames=clip_frames,unique_native_frames=unique_frames,
                native_frame_reuse_factor=clip_frames/max(1,unique_frames),
                overlap_clip_counts_by_stride=overlap_clips,
                sequences_with_admitted_contacts=origin, fully_admitted_sequences=complete,
                admitted_contacts_by_origin=contact_counts,
                human_derived_fraction=origin["human-derived"]/max(1,sum(origin.values())),
                admitted_sequence_origins_by_split=dict(split_origins),
                human_derived_fraction_by_split={split: v["human-derived"]/sum(v.values())
                                                 for split,v in split_origins.items()},
                contacts_by_peak_speed=speed, contacts_by_observed_layout=layout,
                admitted_sequence_gestures=admitted_sequences)


def assemble(campaigns, out, *, full=False):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    recordings, pending = collect(campaigns, full=full)
    explicit = {}
    for manifest, _ in campaigns:
        for key, count in quotas(read(manifest).get('quotas', [])).items():
            explicit[key] = explicit.get(key, 0) + count
    if explicit:
        if any('skateboard' not in cap['row'] for cap in recordings.values()):
            raise ValueError('cannot mix legacy recordings into the recursive skateboard corpus')
        selected = {name: cap['row']['episodes'] for name, cap in recordings.items()}
    else:
        selected = choose(recordings)
    report = coverage(recordings, selected)
    if explicit:
        report['target'] = [dict(park=p, skateboard=b, clips=n) for (p,b),n in explicit.items()]
        actual = {(row['park'],row['skateboard']):row['clips'] for row in report['park_skateboard_episodes']}
        if any(n > explicit.get(k,0) for k,n in actual.items()):
            raise ValueError('admitted corpus exceeds explicit park/skateboard quotas')
    if not {"train", "validation"} <= set(report["split_episodes"]):
        raise ValueError("training bundle needs admitted train and validation recordings")
    smoke=any(len(c["row"]["episodes"])==3 and {n for _,n in c["row"]["episodes"]}==set(TARGET)
              for c in recordings.values())
    from qualify_composite_pilot_smoke import validate_composite
    for manifest,root in campaigns:
        state=read(Path(root)/'campaign.json')
        proof=state.get('composite_smoke')
        if proof:
            validate_composite(manifest,root,proof,state=state)
            ids={r['id'] for r in proof['recordings']}
            if not ids<=set(recordings) or {n for rid in ids for _,n in recordings[rid]['row']['episodes']}!=set(TARGET):
                raise ValueError('composite smoke actual admissions are absent from assembled corpus')
            smoke=True
    if not smoke:
        raise ValueError("registered actual captures must pass the three-length smoke (single or explicit composite)")
    if full and explicit:
        if (set(explicit) != {(p,b) for p in PARKS for b in SLOTS}
                or actual != explicit or 'test' not in report['split_episodes']):
            raise ValueError('full corpus lacks required park/skateboard quotas or splits')
    elif full:
        parks = {park: set(decks)-{"unidentified"} for park,decks in report["park_deck_episodes"].items()}
        if (report["episodes"] != TARGET or "test" not in report["split_episodes"] or len(parks)<3
                or not any(len(a & b)>=2 for a,b in combinations(parks.values(),2))):
            raise ValueError(f"full corpus lacks required quotas, splits or park/deck coverage: {report}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as staging:
        folder = Path(staging)/"bundle"
        folder.mkdir()
        rows = []
        for name, episodes in sorted(selected.items()):
            cap = recordings[name]
            row = dict(cap["row"], episodes=episodes, registered_bundle_sha256=cap["bundle_digest"])
            (folder/name).mkdir()
            for key in MEMBERS:
                src = cap["saved"]/row[key]
                dst = folder/name/(key+src.suffix)
                try:
                    os.link(src, dst)
                except OSError as exc:
                    if exc.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP):
                        raise
                    shutil.copyfile(src, dst)
                row[key] = str(dst.relative_to(folder))
            # These are the exact bytes that yielded admission.bundle_digest at
            # verification. The trainer rejects edits to any shared hardlink.
            row["member_sha256"] = cap["hashes"]
            rows.append(row)
        if any("skateboard" in row for row in rows):
            shutil.copyfile(CATALOGUE, folder/"skateboards.json")
        index = folder/"bundle.json"
        index.write_text(json.dumps(dict(schema=BUNDLE_SCHEMA, recordings=rows),indent=2))
        identity, _ = load_bundle(index)
        report.update(bundle_sha256=identity, mode="full" if full else "initial", pending_recordings=pending)
        report["source_plans"] = {name: os.path.relpath(recordings[name]["saved"].parent/"plan.json",out)
                                  for name in selected}
        (folder/"coverage.json").write_text(json.dumps(report,indent=2)+"\n")
        folder.rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, nargs=2, action="append", required=True,
                        metavar=("MANIFEST","RUN_DIRECTORY"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="require all 1,000 episodes and the planned scene coverage")
    args = parser.parse_args()
    print(json.dumps(assemble(args.campaign,args.out,full=args.full),indent=2))
