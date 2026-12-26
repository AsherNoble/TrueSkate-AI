"""One bounded, frozen XR2 Workshop trial on an already-owned live session.

Transport is injected so schedule/retention behaviour can be tested offline.
The rig CLI performs board, WDA, Appium, UDID, and foreground checks before
calling this function. No data here is admitted to training or given outcomes.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
from pathlib import Path
import time

from trueskate_ai.collection.wda_action_timing import validate_action_timing_report
from trueskate_ai.research.curved_audit import digest, reset_payload, save_new
from trueskate_ai.research.linear_speed_probe import deadline_sleep
from trueskate_ai.research.workshop_transfer_pilot import review_allows_trial, verify_manifest

LATE_S = .10
MAX_RECORDING_S = 59.0
PREPARATION_S = 1.5
MAX_START_LATENCY_S = 1.0


def _result_dict(value):
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, dict):
        return {key: str(item) if isinstance(item, Path) else item
                for key, item in value.items()}
    return {"summary": repr(value)}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run_frozen_trial(*, manifest: dict, trial_id: str, repo: Path, out: Path,
                     recorder, timing, perform, screenshot, guard, settle,
                     board_guard, clock=time.monotonic, sleep=deadline_sleep,
                     epoch=time.time) -> dict:
    """Reserve exactly one attempt, execute its fixed minute, retain all evidence.

    ``guard`` must verify session ownership, device, foreground and gameplay;
    ``board_guard`` must read the current authoritative board on every call.
    A failure stops the recording once and prevents any replacement.
    """
    verify_manifest(manifest, repo=repo)
    if (manifest['operator_review'].get('status') != 'reviewed' or
            not all(manifest[key] for key in ('settings', 'board', 'initial_state'))):
        raise ValueError('live trial needs reviewed candidates and measured XR2 context')
    trial = next((item for item in manifest['trials'] if item['trial_id'] == trial_id), None)
    if trial is None:
        raise ValueError('trial is not in frozen 24-slot schedule')
    if not review_allows_trial(manifest, trial_id):
        raise ValueError('frozen review scope does not authorize this trial')
    if trial['stop_s'] != MAX_RECORDING_S:
        raise ValueError('frozen trial exceeds bounded recording schedule')
    commands = trial['commands']
    if (not commands or any(b['slot_s'] <= a['slot_s']
                            for a, b in zip(commands, commands[1:])) or
            commands[-1]['slot_s'] >= MAX_RECORDING_S):
        raise ValueError('invalid frozen command schedule')
    authority = board_guard()  # Before reservation and before any phone action.
    guard()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    save_new(out / 'reservation.json', {
        'trial_id': trial_id, 'candidate_id': trial['candidate_id'],
        'candidate_sha256': trial['candidate_sha256'],
        'manifest_sha256': manifest['sha256'],
        'reserved_epoch_s': epoch(), 'board_authority': authority,
        'no_replacements': True, 'training_admission': False,
    })
    save_new(out / 'planned.json', {
        'experiment': manifest['experiment'], 'trial': trial,
        'device': manifest['device'], 'park': manifest['park'],
        'settings': manifest['settings'], 'board': manifest['board'],
        'initial_state': manifest['initial_state'],
        'wda_revision': manifest['wda_revision'],
        'manifest_sha256': manifest['sha256'],
        'qualification_smoke': trial_id == 'trial_01',
        'training_admission': False,
    })
    events, schedule, failures, pre_record_events = [], [], [], []
    started = False
    report = None
    video = None
    error = None
    try:
        board_guard()
        guard()
        # The same reset applies to all six conditions. A no-reset control only
        # omits the additional reset in its recorded pre-sample interval.
        pre_reset = {'kind': 'pre_record_reset', 'payload': reset_payload()}
        pre_record_events.append({'kind': pre_reset['kind'],
                                  'payload_sha256': digest(pre_reset['payload']),
                                  'call_start_epoch_s': epoch(), 'success': False})
        perform(pre_reset)
        pre_record_events[-1].update(success=True, call_end_epoch_s=epoch())
        initial = settle(10.)
        save_new(out / 'initial-settle.json', initial.summary())  # Retained even when unsettled.
        if not getattr(initial, 'settled', False):
            raise RuntimeError('pre-recording scene failed to settle')
        board_guard()
        initial_image = guard()
        (out / 'initial-scene.png').write_bytes(
            initial_image if isinstance(initial_image, bytes) else screenshot())
        timing.start()
        start_call = clock()
        recorder.start()
        started = True
        origin = clock()
        if origin - start_call > MAX_START_LATENCY_S:
            raise RuntimeError('recorder startup exceeded 1 s before first touch')
        hard_stop = start_call + MAX_RECORDING_S
        for index, spec in enumerate(commands):
            target = origin + spec['slot_s']
            preparation = target - PREPARATION_S
            if clock() > preparation + LATE_S:
                raise RuntimeError('preparation/execution schedule overrun')
            sleep(max(0., preparation - clock()))
            board_guard()
            guard()
            if clock() > target + LATE_S:
                raise RuntimeError('guard overran command slot')
            sleep(max(0., target - clock()))
            woke = clock()
            schedule.append({'kind': spec['kind'], 'slot_s': spec['slot_s'],
                             'woke_monotonic_s': woke, 'lateness_s': woke - target})
            if woke > target + LATE_S:
                raise RuntimeError('schedule wake overrun')
            if spec['payload_sha256'] != digest(spec['payload']):
                raise ValueError('frozen command payload changed')
            event = {'spec': spec, 'dispatched': spec.get('dispatch', True),
                     'call_start_monotonic_s': clock(), 'call_start_epoch_s': epoch(),
                     'success': False}
            events.append(event)
            if event['dispatched']:
                response = perform(spec)
                event['response_repr'] = repr(response)[:1000]
            elif spec['kind'] != 'no_touch' or spec['payload'] != {'actions': []}:
                raise ValueError('only the frozen empty no-touch slot may skip dispatch')
            event.update(success=True, call_end_monotonic_s=clock(),
                         call_end_epoch_s=epoch())
            next_slot = (commands[index + 1]['slot_s']
                         if index + 1 < len(commands) else MAX_RECORDING_S)
            if clock() >= origin + next_slot - PREPARATION_S:
                raise RuntimeError('execution overran next slot')
            if spec['kind'] == 'reset':
                reserve = max(0., origin + next_slot - PREPARATION_S - clock())
                settled = settle(reserve)
                event['settle'] = settled.summary()
                if not settled.settled or clock() > origin + next_slot - PREPARATION_S:
                    raise RuntimeError('recorded reset did not settle before next preparation')
        # Check authority before the final wait. No slow network/screenshot call
        # is permitted between the hard deadline and the stop RPC.
        board_guard()
        sleep(max(0., hard_stop - clock()))
        if clock() > hard_stop + LATE_S:
            raise RuntimeError('recording exceeded 59 s stop deadline')
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        failures.append({'phase': 'execution', 'error': error})
    finally:
        if started:
            try:
                stop_call = clock()
                result = recorder.stop_and_save(out / 'original.mov')
                video = _result_dict(result)
                video['stop_call_monotonic_s'] = stop_call
                video['start_call_monotonic_s'] = start_call
                if not (out / 'original.mov').is_file() or (out / 'original.mov').stat().st_size == 0:
                    raise RuntimeError('native MOV was not retained')
            except BaseException as exc:
                detail = f'recorder retrieval failed: {type(exc).__name__}: {exc}'
                failures.append({'phase': 'recorder_stop', 'error': detail})
                error = error or detail
        if timing.active:
            try:
                report = timing.stop()
                save_new(out / 'wda-timing.json', report)
            except BaseException as exc:
                detail = f'timing stop failed: {type(exc).__name__}: {exc}'
                failures.append({'phase': 'timing_stop', 'error': detail})
                error = error or detail
        try:
            timing.cleanup()
        except BaseException as exc:
            detail = f'timing cleanup failed: {type(exc).__name__}: {exc}'
            failures.append({'phase': 'timing_cleanup', 'error': detail})
            error = error or detail
        if not error:
            try:
                validate_action_timing_report(
                    report, expected_revision=manifest['wda_revision'],
                    expected_count=sum(spec.get('dispatch', True) for spec in commands))
            except Exception as exc:
                detail = f'timing validation failed: {type(exc).__name__}: {exc}'
                failures.append({'phase': 'timing_validation', 'error': detail})
                error = detail
        execution = {
            'schema': 'xr2-workshop-transfer-execution-v1',
            'manifest_sha256': manifest['sha256'], 'trial_id': trial_id,
            'qualification_smoke': trial_id == 'trial_01',
            'pre_record_events': pre_record_events,
            'events': events, 'schedule': schedule, 'video': video,
            'artifacts_sha256': {name: _sha256(out / name)
                                 for name in ('original.mov', 'wda-timing.json')
                                 if (out / name).is_file()},
            'timing_report_retained': report is not None,
            'error': error, 'failures': failures,
            'training_admission': False,
        }
        save_new(out / 'execution.json', execution)
        if error:
            save_new(out / 'live-failure.json', {
                'error': error, 'failures': failures,
                'no_replacements': True, 'training_admission': False,
            })
    if error:
        raise RuntimeError(error)
    return execution
