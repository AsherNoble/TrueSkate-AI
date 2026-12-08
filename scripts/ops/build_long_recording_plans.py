#!/usr/bin/env python3
"""Build continuous 100 s / 160 s, 5 ms, spin-jittered plans for 2-/3-minute native recordings.

Explore smoke (2026-12-08). Each long plan joins the complete training sequences of
consecutive fresh 52 s originals (same generator, reviewed roles, two-active contacts,
spin jitter and 50:50 origin mix as round 2) in chronological order, keeps the
profile's sequence count with an equal procedural/human split, and spaces them
evenly across one continuous interval at the 42 s plan's density. No in-game sweeps
(the continuous stock route proves timing independently). Then 2 ms -> 5 ms retime.
Offline only; nothing here is a capture or an admission.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from build_recursive_round_plans import STEP, _write
from collect_timed_pico_capture import verify_plan
from trueskate_ai.collection.pico_seed_library import load_parents
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control import pico_timed_path as timed


def _original(seed, split, parents, role_proof):
    plan = sched.make_schedule(seed, split, parents, human_percent=50, reviewed_only=True,
                               contact_profile='two-active', allow_reviewed_routine_fallback=(split == 'test'),
                               spin_jitter=True)
    plan['operator_role_review'] = role_proof
    return plan


def long_plan(originals, profile):
    duration_ms, intervals, _, count = sched.LONG_CONTINUOUS_PROFILES[profile]
    (lo, hi), = intervals
    pool = []
    for k, (raw, plan) in enumerate(originals):
        groups = {}
        for g in plan['gestures']:
            if g['purpose'] == 'training':
                groups.setdefault(g['sequence_id'], []).append(g)
        for seq in sorted(plan['sequences'], key=lambda s: min(g['onset_ms'] for g in groups[s['sequence_id']])):
            pool.append((k, seq, groups[seq['sequence_id']]))
    taken = {'procedural': 0, 'human-derived': 0}
    chosen = []
    for k, seq, group in pool:
        if taken[seq['origin']] < count // 2:
            taken[seq['origin']] += 1
            chosen.append((k, seq, group))
    if len(chosen) != count:
        raise ValueError('not enough complete sequences in the supplied originals')
    spans = [(min(g['onset_ms'] for g in grp), max(map(sched.end_ms, grp))) for _, _, grp in chosen]
    gap = (hi - lo - sum(b - a for a, b in spans)) / (count + 1)
    if gap < 2:
        raise ValueError('sequences leave insufficient neutral time')
    cursor = lo + gap
    gestures, sequences = [], []
    for n, ((k, seq, group), (first, last)) in enumerate(zip(chosen, spans)):
        shift = 2 * round((cursor - first) / 2)
        sid = f'seq-{n:02d}'
        ids = []
        for i, g in enumerate(sorted(sched.shifted(group, shift), key=lambda g: (g['onset_ms'], g['finger']))):
            gid = f'{sid}-{i:02d}'
            ids.append(gid)
            gestures.append(dict(g, gesture_id=gid, sequence_id=sid))
        sequences.append(dict(seq, sequence_id=sid, gesture_ids=ids, long_source=dict(
            original_index=k, seed=originals[k][1]['seed'], sequence_id=seq['sequence_id'])))
        cursor += last - first + gap
    first_raw, base = originals[0]
    plan = dict(base, timing_profile=profile, duration_ms=duration_ms, scheduled_training_intervals_ms=intervals,
                gestures=sorted(gestures, key=lambda g: (g['onset_ms'], g['finger'])), sequences=sequences,
                requested_human_slots=[s['source_outcome'] if 'source_outcome' in s else s.get('variation')
                                       for s in sequences if s['origin'] == 'human-derived'],
                realized_human_sources=[dict(source=s['source_id'], source_class=s['source_class'],
                    outcome=s['source_outcome'], source_group=s.get('source_episode_id'),
                    original_indices=s['source_gesture_indices']) for s in sequences if s['origin'] == 'human-derived'],
                timing_parent_sha256=sha256(first_raw).hexdigest(),
                long_recording_parents=[dict(seed=p['seed'], sha256=sha256(r).hexdigest()) for r, p in originals],
                recording_seconds=sched.recording_seconds(profile))
    plan['preflight'] = dict(base['preflight'], calibration_fit_gestures=0, calibration_check_gestures=0)
    plan['preflight']['nominal_60hz_windows'] = verify_plan(plan)
    return plan


def build(evidence_root, roles, out, *, profile, start_seed, plans, split='train'):
    snapshot = roles.read_bytes()
    sidecar = json.loads(snapshot)
    role_proof = dict(schema=sidecar['schema'], revision=sidecar.get('revision'), sha256=sha256(snapshot).hexdigest())
    parents = load_parents(evidence_root, split, sidecar)
    need = -(-sched.LONG_CONTINUOUS_PROFILES[profile][3] // 10)
    out.mkdir(parents=True, exist_ok=True)
    seed, rows = start_seed, []
    while len(rows) < plans:
        originals = []
        while len(originals) < need:
            current, seed = seed, seed + 1
            try:
                plan = _original(current, split, parents, role_proof)
            except ValueError:
                continue
            originals.append(((json.dumps(plan, allow_nan=False) + '\n').encode(), plan))
        try:
            compact = long_plan(originals, profile)
            physical = timed.retime_plan(compact, STEP)
            windows = verify_plan(physical)
        except ValueError as exc:
            print('rejected', [p['seed'] for _, p in originals], exc, flush=True)
            continue
        rid = f'long-{profile.split("-")[1]}-{originals[0][1]["seed"]:05d}'
        row = dict(id=rid, seeds=[p['seed'] for _, p in originals], split=split, profile=profile,
                   report_step_us=STEP, duration_ms=physical['duration_ms'],
                   recording_seconds=physical['recording_seconds'], windows=[w['frame_count'] for w in windows])
        for (raw, p) in originals:
            _write(out / 'originals' / f'{rid}-seed-{p["seed"]}.json', p)
        row['source_2ms_sha256'] = _write(out / '2ms' / f'{rid}.json', compact)
        row['sha256'] = _write(out / f'{rid}.json', physical)
        row['plan'] = f'{rid}.json'
        rows.append(row)
        print(rid, row['seeds'], 'windows', row['windows'], flush=True)
    index = out / 'index.json'
    old = json.loads(index.read_text()) if index.exists() else []
    index.write_text(json.dumps(old + rows, indent=2) + '\n')
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence-root', type=Path, required=True)
    p.add_argument('--roles', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--profile', choices=tuple(sched.LONG_CONTINUOUS_PROFILES), required=True)
    p.add_argument('--start-seed', type=int, required=True)
    p.add_argument('--plans', type=int, default=3)
    a = p.parse_args()
    build(a.evidence_root, a.roles, a.out, profile=a.profile, start_seed=a.start_seed, plans=a.plans)
