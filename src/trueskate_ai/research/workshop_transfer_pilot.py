"""Freeze, offline review, and MOV inventory for the bounded XR2 Workshop pilot.

Live execution is a separate rig-only command. This module cannot establish
current board ownership, XR2 services, or the installed WDA timing build.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
import subprocess

from trueskate_ai.data.control_hitboxes import CONTROL_START_MAP_VERSION
from trueskate_ai.research.curved_audit import digest, reset_payload, save_new
from trueskate_ai.sim.timed_waypoints import TimedWaypoints

SCHEMA = 'xr2-workshop-transfer-pilot-v1'
CANDIDATE_SCHEMA = 'xr2-workshop-h1-candidates-v1'
EXPERIMENT = 'XR2-WORKSHOP-TRANSFER-PILOT'
DEVICE = 'iPhone_XR2'
PARK = 'The Workshop'
BOARD_OWNER = 'codex open-skate-workshop-transfer'
SIZE = [414, 896]
SEED = 20261014
CANDIDATE_COUNT = 6
ACTIVE_COUNT = 4
NO_TOUCH_COUNT = 2
MIN_STROKE_MS = 50
MAX_STROKE_MS = 1200
REPEATS = 4
TRIAL_LIMIT = CANDIDATE_COUNT * REPEATS
STOP_S = 59
SOURCE_PATHS = (
    'scripts/collection/prepare_workshop_transfer_pilot.py',
    'scripts/collection/run_workshop_transfer_pilot.py',
    'src/trueskate_ai/research/workshop_transfer_pilot.py',
    'src/trueskate_ai/research/workshop_transfer_live.py',
    'src/trueskate_ai/sim/timed_waypoints.py',
    'src/trueskate_ai/data/control_hitboxes.py',
    'src/trueskate_ai/data/gesture_sampling.py',
    'src/trueskate_ai/data/workshop_trial_export.py',
    'scripts/collection/align_xctest_traces.py',
    'src/trueskate_ai/research/curved_audit.py',
    'src/trueskate_ai/research/audit_execution.py',
    'src/trueskate_ai/collection/wda_action_timing.py',
    'src/trueskate_ai/collection/xctest_capture.py',
    'src/trueskate_ai/collection/gameplay_filter.py',
    'src/trueskate_ai/collection/scene_settle.py',
)
CAPTURE_POLICY = dict(fps=30, stop_s=STOP_S, preparation_lead_s=1.5,
                      maximum_recorder_start_latency_s=1.0,
                      late_tolerance_s=.10, wda_timing_schema_version=1,
                      board_owner=BOARD_OWNER,
                      pre_record_reset_and_settle=True,
                      recorded_pre_sample_reset_slot_s=5,
                      first_trial='no_touch_with_pre_sample_reset',
                      qualification='xr2-workshop-trial-qualification-v1')


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _seal(body: dict) -> dict:
    return {**body, 'sha256': digest(body)}


def _control_payload():
    # Same centre marker as the bounded repeatability probe. It is a visible
    # timing control, not an expert gesture or an outcome label.
    return {'actions': [dict(type='pointer', id='control', parameters={'pointerType': 'touch'}, actions=[
        dict(type='pointerMove', x=207, y=448, duration=0, origin='viewport'),
        dict(type='pointerDown', button=0), dict(type='pause', duration=50),
        dict(type='pointerUp', button=0)])]}


def _command(kind: str, slot_s: float, payload: dict, **extra) -> dict:
    return dict(kind=kind, slot_s=slot_s, payload=payload,
                payload_sha256=digest(payload), **extra)


def _candidate(row: dict) -> dict:
    required = {'id', 'kind', 'condition', 'pre_sample_reset', 'points', 'times_ms',
                'reason', 'source', 'hypothesized_effect'}
    if set(row) != required:
        raise ValueError(f'candidate requires exactly {sorted(required)}')
    if any(not isinstance(row[key], str) or not row[key].strip()
           for key in ('id', 'condition', 'reason', 'source', 'hypothesized_effect')):
        raise ValueError('candidate identity, condition, rationale, source and hypothesis required')
    if type(row['pre_sample_reset']) is not bool:
        raise ValueError('pre_sample_reset must be explicit boolean')
    if row['kind'] == 'no_touch':
        if row['points'] != [] or row['times_ms'] != []:
            raise ValueError('no_touch candidate must have no contact waypoints or timing')
        payload, quantized = {'actions': []}, []
    elif row['kind'] == 'single_contact':
        if row['pre_sample_reset'] is not True:
            raise ValueError('active candidates require pre-sample reset')
        if len(row['points']) != 2 or len(row['times_ms']) != 2:
            raise ValueError('active pilot candidates must be two-point strokes')
        path = TimedWaypoints(tuple(tuple(p) for p in row['points']), tuple(row['times_ms']))
        if not MIN_STROKE_MS <= path.times_ms[-1] <= MAX_STROKE_MS:
            raise ValueError('active pilot stroke duration must be 50–1200 ms')
        payload, quantized = path.payload(*SIZE), [list(p) for p in path.quantized(*SIZE)]
    else:
        raise ValueError('candidate kind must be single_contact or no_touch')
    return _seal(dict(**row, quantized_points=quantized, payload=payload,
                      payload_sha256=digest(payload), training_admission=False))


def _build(source: dict, *, wda_revision: str, source_sha256: dict,
           candidate_input_sha256: str) -> dict:
    if (source.get('schema') != CANDIDATE_SCHEMA or source.get('device') != DEVICE or
            source.get('park') != PARK or source.get('device_logical_size') != SIZE):
        raise ValueError('reviewed source must identify XR2, The Workshop, and 414x896')
    for key in ('operator_review', 'settings', 'board', 'initial_state'):
        if not isinstance(source.get(key), dict):
            raise ValueError(f'{key} must be an object; unknown scene fields remain empty')
    if not isinstance(source.get('candidates'), list) or len(source['candidates']) != CANDIDATE_COUNT:
        raise ValueError('exactly six operator-reviewed candidates required')
    if (not isinstance(wda_revision, str) or len(wda_revision) != 40 or
            any(c not in '0123456789abcdef' for c in wda_revision)):
        raise ValueError('explicit lowercase WDA build revision required; qualification is separate')
    if (not isinstance(candidate_input_sha256, str) or len(candidate_input_sha256) != 64 or
            any(c not in '0123456789abcdef' for c in candidate_input_sha256)):
        raise ValueError('candidate input SHA-256 required')
    candidates = [_candidate(c) for c in source['candidates']]
    active = [c for c in candidates if c['kind'] == 'single_contact']
    controls = [c for c in candidates if c['kind'] == 'no_touch']
    if (len(active) != ACTIVE_COUNT or len(controls) != NO_TOUCH_COUNT or
            len({c['id'] for c in candidates}) != CANDIDATE_COUNT or
            len({c['condition'] for c in candidates}) != CANDIDATE_COUNT or
            len({c['payload_sha256'] for c in active}) != ACTIVE_COUNT or
            {c['pre_sample_reset'] for c in controls} != {True, False}):
        raise ValueError('requires four unique active strokes and two distinct reset/no-reset no-touch controls')
    trials = []
    for block in range(REPEATS):
        order = list(range(CANDIDATE_COUNT))
        random.Random(SEED + block).shuffle(order)
        if block == 0:
            first = next(index for index, candidate in enumerate(candidates)
                         if candidate['kind'] == 'no_touch' and candidate['pre_sample_reset'])
            order.remove(first)
            order.insert(0, first)
        for candidate_index in order:
            candidate = candidates[candidate_index]
            number = len(trials) + 1
            commands = [
                _command('control', 1.5, _control_payload(), role='start'),
            ]
            if candidate['pre_sample_reset']:
                commands.append(_command('reset', 5, reset_payload()))
            commands.extend((
                _command('sample' if candidate['kind'] == 'single_contact' else 'no_touch',
                         14, candidate['payload'], candidate_id=candidate['id'],
                         candidate_sha256=candidate['sha256'],
                         dispatch=candidate['kind'] == 'single_contact'),
                _command('reset', 22, reset_payload()),
                _command('control', 30, _control_payload(), role='middle'),
                _command('reset', 49, reset_payload()),
                _command('control', 57, _control_payload(), role='end'),
            ))
            trials.append(dict(trial_id=f'trial_{number:02d}', block=block + 1,
                               candidate_id=candidate['id'], candidate_kind=candidate['kind'],
                               condition=candidate['condition'], candidate_sha256=candidate['sha256'],
                               commands=commands, stop_s=STOP_S, training_admission=False))
    return _seal(dict(schema=SCHEMA, experiment=EXPERIMENT, device=DEVICE, park=PARK,
                      device_logical_size=SIZE, wda_revision=wda_revision,
                      control_map=CONTROL_START_MAP_VERSION, seed=SEED,
                      settings=source['settings'], board=source['board'],
                      initial_state=source['initial_state'], operator_review=source['operator_review'],
                      candidates=candidates, trials=trials, source_sha256=source_sha256,
                      candidate_input_sha256=candidate_input_sha256,
                      capture_policy=CAPTURE_POLICY,
                      training_admission=False, live_execution_implemented=True,
                      provenance='frozen candidate input with explicit review scope; submitted W3C commands, not measured contacts'))


def freeze(candidate_file: Path, output: Path, *, repo: Path, wda_revision: str) -> dict:
    candidate_file, output, repo = Path(candidate_file), Path(output), Path(repo)
    source = json.loads(candidate_file.read_text())
    source_sha256 = {name: _file_sha(repo / name) for name in SOURCE_PATHS}
    value = _build(source, wda_revision=wda_revision, source_sha256=source_sha256,
                   candidate_input_sha256=_file_sha(candidate_file))
    verify_manifest(value, repo=repo)
    save_new(output, value)
    return value


def verify_manifest(value: dict, *, repo: Path) -> dict:
    if not isinstance(value, dict) or value.get('sha256') != digest({k: v for k, v in value.items() if k != 'sha256'}):
        raise ValueError('pilot manifest seal mismatch')
    if value.get('schema') != SCHEMA or value.get('training_admission') is not False or value.get('live_execution_implemented') is not True:
        raise ValueError('wrong pilot scope')
    sources = {name: _file_sha(Path(repo) / name) for name in SOURCE_PATHS}
    if value.get('source_sha256') != sources:
        raise ValueError('pilot implementation changed since freeze')
    source = {key: value[key] for key in ('settings', 'board', 'initial_state', 'operator_review')}
    source.update(schema=CANDIDATE_SCHEMA, device=DEVICE, park=PARK,
                  device_logical_size=SIZE,
                  candidates=[{key: c[key] for key in ('id', 'kind', 'condition', 'pre_sample_reset',
                                                        'points', 'times_ms', 'reason', 'source',
                                                        'hypothesized_effect')}
                              for c in value['candidates']])
    expected = _build(source, wda_revision=value['wda_revision'], source_sha256=sources,
                      candidate_input_sha256=value['candidate_input_sha256'])
    if value != expected:
        raise ValueError('pilot schedule or executable payload differs from frozen generation')
    return value


def exclusive_board_request(board: dict | None) -> dict | None:
    """Recognize the operator's sole live exclusive grant on RIG-BOARD.

    `now.who` can continue to name the session granting the slot. The operator
    explicitly uses request.status=granted to signal that the rig is free.
    Competing live requests fail closed, regardless of their owner.
    """
    if not isinstance(board, dict) or not isinstance(board.get('now'), dict) \
            or not isinstance(board.get('requests'), list):
        return None
    live = [row for row in board['requests'] if isinstance(row, dict) and
            row.get('status') in ('granted', 'active')]
    if len(live) != 1 or live[0].get('who') != BOARD_OWNER \
            or live[0].get('exclusive') is not True:
        return None
    return live[0]


def review_allows_trial(value: dict, trial_id: str | None) -> bool:
    """A technical no-touch review cannot authorize the unused active probes."""
    review = value.get('operator_review', {})
    if review.get('status') != 'reviewed' or not review.get('reviewer'):
        return False
    scope = review.get('scope', 'all_candidates')
    if scope == 'all_candidates':
        return True
    if scope != 'trial_01_no_touch_technical' or trial_id != 'trial_01':
        return False
    trial = next((row for row in value['trials'] if row['trial_id'] == trial_id), None)
    return trial is not None and trial['candidate_kind'] == 'no_touch'


def preflight(value: dict, *, repo: Path, board_evidence: dict | None = None,
              timing_qualification: dict | None = None) -> dict:
    """Review local evidence; always block live work because endpoints are unprobed."""
    verify_manifest(value, repo=repo)
    missing = []
    if value['operator_review'].get('status') != 'reviewed' or not value['operator_review'].get('reviewer'):
        missing.append('operator review of unqualified XR2 candidate sources and expected effects')
    elif value['operator_review'].get('scope') == 'trial_01_no_touch_technical':
        missing.append('review covers only trial_01 technical no-touch capture; active candidates remain unqualified')
    for key in ('settings', 'board', 'initial_state'):
        if not value[key]:
            missing.append(f'measured XR2 Workshop {key} snapshot for this exact manifest')
    board_snapshot_matches = exclusive_board_request(board_evidence) is not None
    if not board_snapshot_matches:
        missing.append('RIG-BOARD snapshot with exclusive granted/active XR2 ownership')
    timing_claim_matches = (isinstance(timing_qualification, dict) and timing_qualification.get('accepted') is True and
            timing_qualification.get('device') == DEVICE and
            timing_qualification.get('wda_revision') == value['wda_revision'] and
            timing_qualification.get('schema_version') == 1 and
            isinstance(timing_qualification.get('evidence_sha256'), str) and
            len(timing_qualification['evidence_sha256']) == 64 and
            all(c in '0123456789abcdef' for c in timing_qualification['evidence_sha256']))
    if not timing_claim_matches:
        missing.append('qualified XR2 WDA action-timing revision with source evidence')
    missing.extend((
        'confirm current exclusive RIG-BOARD ownership from its authoritative file at live start',
        'current XR2 WDA/Appium, UDID, session-idle, foreground, recorder and tunnel read-only checks on rig',
        'verify installed XR2 WDA build and timing schema on rig',
        'operator validation of candidate board response, initial scene, control visibility, and exact schedule',
    ))
    return dict(schema=SCHEMA + '-preflight-v1', manifest_sha256=value['sha256'],
                offline_plan_valid=True, board_snapshot_matches=board_snapshot_matches,
                timing_claim_matches=timing_claim_matches,
                live_ready=False, missing_gates=missing,
                training_admission=False)


def inventory_attempts(value: dict, *, repo: Path, attempts_root: Path) -> dict:
    """Read retained local attempts and exact native MOV PTS; never replace a miss."""
    verify_manifest(value, repo=repo)
    from trueskate_ai.research.curve_measurement import frame_pts
    root = Path(attempts_root)
    rows = []
    for trial in value['trials']:
        directory = root / trial['trial_id']
        movie = directory / 'original.mov'
        row = dict(trial_id=trial['trial_id'], candidate_id=trial['candidate_id'],
                   reserved=directory.is_dir(), original_mov_present=movie.is_file(),
                   training_admission=False)
        if movie.is_file():
            row['original_mov_sha256'] = _file_sha(movie)
            try:
                info = json.loads(subprocess.check_output([
                    'ffprobe', '-v', 'error', '-select_streams', 'v:0',
                    '-show_entries', 'stream=width,height', '-of', 'json', str(movie)]))
                stream = info['streams'][0]
                row['video_size'] = [stream['width'], stream['height']]
                if row['video_size'] != [828, 1792]:
                    raise ValueError('unexpected native XR2 video geometry')
                row['frame_pts_s'] = [float(t) for t in frame_pts(movie)]
                row['exact_pts_valid'] = True
            except (ValueError, KeyError, IndexError, subprocess.CalledProcessError) as exc:
                row['exact_pts_valid'] = False
                row['pts_error'] = f'{type(exc).__name__}: {exc}'
        failure = directory / 'live-failure.json'
        if failure.is_file():
            row['live_failure_sha256'] = _file_sha(failure)
        rows.append(row)
    return dict(schema=SCHEMA + '-mov-inventory-v1', manifest_sha256=value['sha256'],
                attempts=rows, attempts_reserved=sum(r['reserved'] for r in rows),
                exact_pts_valid_count=sum(r.get('exact_pts_valid', False) for r in rows),
                complete=all(r.get('exact_pts_valid', False) for r in rows),
                training_admission=False)
