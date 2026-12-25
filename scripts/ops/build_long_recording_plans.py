#!/usr/bin/env python3
"""Continuous 95 s / 155 s (and 100 s / 160 s smoke), 5 ms plans for 2-/3-minute native recordings.

A long plan joins the complete training sequences of consecutive 52 s 50:50
originals of one split (fresh procedural schedules, or recursive_teacher_replay
proposals) in order. It keeps the profile's sequence count (22 for 95 s, 24 for 100 s, 38 for
155 s, 40 for 160 s: the 42 s plan's density) with an equal procedural/human split, always
keeping every predicted-replay sequence, and spaces the sequences evenly across one
continuous interval. No in-game sweeps (the continuous stock route proves timing
independently). Then 2 ms -> 5 ms retime and verify_plan.

  procedural  fresh seeds, same generator as build_recursive_round_plans.py
              (reviewed roles, two-active contacts, spin jitter, 50:50 mix).
  convert     a recursive_teacher_replay propose index -> long plans.

Both write the round layout (originals/, 2ms/, top-level 5 ms plans, index.json
with pilot/bulk per split, summary.json) that build_recursive_round_manifest.py
and extend_round_manifest.py read. Offline only.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from build_recursive_round_plans import STEP, _write
from collect_timed_pico_capture import verify_plan
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control import pico_timed_path as timed

SPLITS = ('train', 'validation', 'test')
TAGS = {'continuous-95s-stock-v1': '2m95', 'continuous-100s-stock-v1': '2m', 'continuous-155s-stock-v1': '3m155',
        'continuous-160s-stock-v1': '3m'}


def parents_needed(profile):
    return -(-sched.LONG_CONTINUOUS_PROFILES[profile][3] // 10)


def _encoded(plan):
    return (json.dumps(plan, allow_nan=False) + '\n').encode()


def long_plan(originals, profile, dropped=None, *, align_replays=False):
    """originals: [(raw bytes, 52 s plan)] of one split, in order.

    A sequence with a same-finger gap under 25 ms is left out of the pool
    (and listed in ``dropped``); the joined plan is checked again.
    """
    duration_ms, intervals, seconds, count = sched.LONG_CONTINUOUS_PROFILES[profile]
    (lo, hi), = intervals
    if len({p['split'] for _, p in originals}) != 1:
        raise ValueError('long plan parents must share one split')
    mix = originals[0][1]["requested_mix"]
    pure = mix == {"procedural": 1., "human-derived": 0.}
    if pure and profile != "continuous-155s-stock-v1":
        raise ValueError("all-procedural long plans require the round-4 profile")
    pool = []
    for k, (_, plan) in enumerate(originals):
        if plan['duration_ms'] != sched.DURATION_MS or plan.get('requested_mix') != mix or (not pure and mix != {'procedural': .5, 'human-derived': .5}):
            raise ValueError('long plans join original 52 s 50:50 plans')
        groups = {}
        for g in plan['gestures']:
            if g['purpose'] == 'training':
                groups.setdefault(g['sequence_id'], []).append(g)
        replaced = {r['sequence_id'] for r in plan.get('recursive_replay', {}).get('replaced', [])}
        for seq in plan['sequences']:
            group = groups[seq['sequence_id']]
            try:
                sched.check_same_finger_gaps(group)
            except ValueError:
                # Drop (never repair) an excerpt with a finger lifted under 25 ms.
                if dropped is not None:
                    dropped.append(dict(seed=plan['seed'], sequence_id=seq['sequence_id'], origin=seq['origin']))
                continue
            pool.append(dict(k=k, seq=seq, group=group, replay=seq['sequence_id'] in replaced,
                             first=min(g['onset_ms'] for g in group), last=max(map(sched.end_ms, group))))
    chosen = []
    for origin in ('procedural', 'human-derived'):
        rows = [r for r in pool if r['seq']['origin'] == origin]
        rows.sort(key=lambda r: (not r['replay'], r['k'], r['first']))
        needed = round(count * mix[origin])
        if len(rows) < needed:
            raise ValueError('not enough complete sequences in the supplied originals')
        chosen += rows[:needed]
    if any(r['replay'] for r in pool) and not all(r in chosen for r in pool if r['replay']):
        raise ValueError('too many predicted replays for one long plan')
    chosen.sort(key=lambda r: (r['k'], r['first']))
    gap = (hi - lo - sum(r['last'] - r['first'] for r in chosen)) / (count + 1)
    if gap < 2:
        raise ValueError('sequences leave insufficient neutral time')
    cursor = lo + gap
    gestures, sequences = [], []
    for n, r in enumerate(chosen):
        shift = 2 * round((cursor - r['first']) / 2)
        if align_replays and r['replay']:
            shift = sched.replay_shift_5ms(r['group'], shift)
        sid = f'seq-{n:02d}'
        ids = []
        for i, g in enumerate(sorted(sched.shifted(r['group'], shift), key=lambda g: (g['onset_ms'], g['finger']))):
            gid = f'{sid}-{i:02d}'
            ids.append(gid)
            gestures.append(dict(g, gesture_id=gid, sequence_id=sid))
        sequences.append(dict(r['seq'], sequence_id=sid, gesture_ids=ids, long_source=dict(
            original_index=r['k'], seed=originals[r['k']][1]['seed'], sequence_id=r['seq']['sequence_id'])))
        cursor += r['last'] - r['first'] + gap
    first_raw, base = originals[0]
    plan = {k: v for k, v in base.items() if k != 'recursive_replay'}
    plan.update(timing_profile=profile, duration_ms=duration_ms, scheduled_training_intervals_ms=intervals,
                gestures=sorted(gestures, key=lambda g: (g['onset_ms'], g['finger'])), sequences=sequences,
                requested_human_slots=[s.get('source_outcome') for s in sequences if s['origin'] == 'human-derived'],
                realized_human_sources=[dict(source=s['source_id'], source_class=s['source_class'],
                    outcome=s['source_outcome'], source_group=s.get('source_episode_id'),
                    original_indices=s['source_gesture_indices']) for s in sequences if s['origin'] == 'human-derived'],
                timing_parent_sha256=sha256(first_raw).hexdigest(),
                long_recording_parents=[dict(seed=p['seed'], sha256=sha256(raw).hexdigest()) for raw, p in originals],
                recording_seconds=seconds)
    if any(p.get('reviewed_only') is False for _, p in originals):
        plan['reviewed_only'] = False
    replays = [dict(p['recursive_replay'], parent_seed=p['seed']) for _, p in originals if 'recursive_replay' in p]
    if replays:
        plan['recursive_replay'] = dict(schema='pico-recursive-replay-long-v1', parents=replays,
            replaced=[dict(sequence_id=s['sequence_id'], parent_seed=s['long_source']['seed'],
                           parent_sequence_id=s['long_source']['sequence_id'])
                      for s, r in zip(sequences, chosen) if r['replay']])
    if any(p.get('spin_tap') != base.get('spin_tap') for _, p in originals[1:]):
        plan['spin_tap_parents'] = [p.get('spin_tap') for _, p in originals]
    plan['preflight'] = dict(base['preflight'], calibration_fit_gestures=0, calibration_check_gestures=0)
    sched.check_same_finger_gaps(plan['gestures'])
    plan['preflight']['nominal_60hz_windows'] = verify_plan(plan)
    return plan


def physical(originals, profile, dropped=None, *, align_replays=False):
    compact = long_plan(originals, profile, dropped, align_replays=align_replays)
    retimed = timed.retime_plan(compact, STEP)
    sched.check_same_finger_gaps(retimed['gestures'], report_step_us=STEP, board_phase_us=retimed['board_phase_us'])
    windows = verify_plan(retimed)
    if {w['frame_count'] for w in windows} != {120, 300, 600}:
        raise ValueError('long 5 ms plan lacks a nominal clip length')
    return compact, retimed


def _emit(out, rid, originals, compact, retimed, split, profile):
    row = dict(id=rid, seed=originals[0][1]['seed'], seeds=[p['seed'] for _, p in originals], split=split,
               profile=profile, report_step_us=STEP, duration_ms=retimed['duration_ms'],
               recording_seconds=retimed['recording_seconds'])
    row['original_plans'] = []
    for raw, p in originals:
        name = f'originals/{rid}-parent-{p["seed"]:05d}.json'
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as sink:
            sink.write(raw)
        row['original_plans'].append(dict(plan=name, sha256=sha256(raw).hexdigest()))
    row['source_2ms_sha256'] = _write(out / '2ms' / f'{rid}.json', compact)
    row['sha256'] = _write(out / f'{rid}.json', retimed)
    row.update(plan=f'{rid}.json', source_2ms_plan=f'2ms/{rid}.json')
    return row


def _finish(out, index, stats):
    (out / 'index.json').write_text(json.dumps(index, indent=2) + '\n')
    (out / 'summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    return index


def build_procedural(evidence_root, roles, out, *, profile, start_seed, counts, procedural_only=False):
    from trueskate_ai.collection.pico_seed_library import load_parents
    sidecar = role_proof = None
    if not procedural_only:
        snapshot = Path(roles).read_bytes()
        sidecar = json.loads(snapshot)
        role_proof = dict(schema=sidecar['schema'], revision=sidecar.get('revision'), sha256=sha256(snapshot).hexdigest())
    elif profile != "continuous-155s-stock-v1":
        raise ValueError("all-procedural collection requires the round-4 profile")
    out.mkdir(parents=True, exist_ok=False)
    index = {'pilot': {s: [] for s in SPLITS}, 'bulk': {s: [] for s in SPLITS}}
    stats = dict(role_review=role_proof, start_seed=start_seed, spin_jitter=True, profile=profile,
                 report_step_us=STEP, planned={}, rejections={})
    seed = start_seed
    for split, count in zip(SPLITS, counts, strict=True):
        parents = [] if procedural_only else load_parents(evidence_root, split, sidecar)
        rows, failures = index['bulk'][split], Counter()
        while len(rows) < count:
            if sum(failures.values()) > max(200, 20 * count):
                raise RuntimeError(f'insufficient {split} schedules: {dict(failures)}')
            originals = []
            while len(originals) < parents_needed(profile):
                current, seed = seed, seed + 1
                try:
                    plan = sched.make_schedule(current, split, parents, human_percent=0 if procedural_only else 50, reviewed_only=True,
                                               contact_profile='two-active',
                                               allow_reviewed_routine_fallback=(not procedural_only and split == 'test'), spin_jitter=True)
                except ValueError as exc:
                    failures[str(exc).split(' after preflight:')[0][:160]] += 1
                    continue
                if role_proof is not None:
                    plan['operator_role_review'] = role_proof
                originals.append((_encoded(plan), plan))
            try:
                compact, retimed = physical(originals, profile)
            except ValueError as exc:
                failures[str(exc)[:160]] += 1
                continue
            rid = f'recursive-{TAGS[profile]}-{originals[0][1]["seed"]:05d}'
            rows.append(_emit(out, rid, originals, compact, retimed, split, profile))
        stats['planned'][split], stats['rejections'][split] = len(rows), dict(failures)
        print(split, len(rows), 'rejections', sum(failures.values()), flush=True)
    stats['next_seed'] = seed
    return _finish(out, index, stats)


def convert(proposals, out, *, profile, teacher_version="v2"):
    """Join teacher proposals into long plans, per split in seed order."""
    if teacher_version not in ("v2","v3"):
        raise ValueError("unknown replay teacher version")
    proposals = Path(proposals).resolve()
    source = json.loads(proposals.read_text())
    out.mkdir(parents=True, exist_ok=False)
    index = {'pilot': {s: [] for s in SPLITS}, 'bulk': {s: [] for s in SPLITS}}
    stats = dict(profile=profile, report_step_us=STEP, proposals=str(proposals),
                 proposals_sha256=sha256(proposals.read_bytes()).hexdigest(), planned={}, rejections={}, unused={},
                 close_gap_dropped={}, movement={})
    need = parents_needed(profile)
    for split in SPLITS:
        entries = sorted((e for stage in source.values() for e in stage.get(split, [])), key=lambda e: e['seed'])
        queue = []
        for e in entries:
            if not e['id'].startswith(f'recursive-{teacher_version}-'):
                raise ValueError('proposal teacher version differs from requested pool')
            path = Path(e['plan'])
            path = path if path.is_absolute() else (proposals.parent / path).resolve()
            if not path.is_file():  # index written on another machine: same folder
                path = proposals.parent / path.name
            raw = path.read_bytes()
            plan = json.loads(raw)
            if plan['split'] != split or plan['seed'] != e['seed']:
                raise ValueError('proposal identity differs from its index: ' + e['id'])
            queue.append((raw, plan))
        rows, failures, dropped, moved = index['bulk'][split], Counter(), [], [0, 0]
        while len(queue) >= need:
            originals = queue[:need]
            try:
                compact, retimed = physical(originals, profile, dropped, align_replays=teacher_version=='v3')
            except ValueError as exc:
                failures[str(exc)[:160]] += 1
                queue.pop(0)  # drop the first parent and try the next composition
                continue
            del queue[:need]
            rid = f'recursive-{teacher_version}-{TAGS[profile]}-{originals[0][1]["seed"]:05d}'
            rows.append(_emit(out, rid, originals, compact, retimed, split, profile))
            moved = [a + b for a, b in zip(moved, sched.replay_movement([retimed]))]
        sched.check_replay_movement(*moved)
        stats['movement'][split] = dict(replayed_moving=moved[0], replayed=moved[1])
        stats['planned'][split], stats['rejections'][split] = len(rows), dict(failures)
        stats['unused'][split] = [p['seed'] for _, p in queue]
        stats['close_gap_dropped'][split] = sorted({tuple(d.values()) for d in dropped})
        print(split, len(rows), 'rejections', sum(failures.values()), 'unused', len(queue), flush=True)
    result = _finish(out, index, stats)
    if teacher_version == 'v3':
        for split in ('train', 'validation'):
            if any(rows.get(split) for rows in source.values()) and not index['bulk'][split]:
                raise ValueError(f'no runnable V3 {split} replay plans; see conversion summary')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='action', required=True)
    a = sub.add_parser('procedural')
    a.add_argument('--procedural-only', action='store_true', help='all 38 sequences randomly generated')
    a.add_argument('--evidence-root', type=Path)
    a.add_argument('--roles', type=Path)
    a.add_argument('--start-seed', type=int, required=True)
    a.add_argument('--counts', type=int, nargs=3, required=True, metavar=('TRAIN', 'VAL', 'TEST'))
    c = sub.add_parser('convert')
    c.add_argument('--teacher-version',choices=('v2','v3'),default='v2')
    c.add_argument('--proposals', type=Path, required=True, help='recursive_teacher_replay propose index.json')
    for q in (a, c):
        q.add_argument('--out', type=Path, required=True)
        q.add_argument('--profile', choices=tuple(sched.LONG_CONTINUOUS_PROFILES), default='continuous-95s-stock-v1')
    args = p.parse_args()
    if args.action == 'procedural':
        if not args.procedural_only and (not args.evidence_root or not args.roles):
            p.error('mixed procedural plans require --evidence-root and --roles')
        build_procedural(args.evidence_root, args.roles, args.out, profile=args.profile,
                         start_seed=args.start_seed, counts=args.counts, procedural_only=args.procedural_only)
    else:
        convert(args.proposals, args.out, profile=args.profile, teacher_version=args.teacher_version)
