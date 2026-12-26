"""Bounded XR2 Workshop live runner, offline: fakes only, no rig, phone, board or network."""
import base64
import copy
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import socket
import subprocess
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from trueskate_ai.collection.scene_settle import SettleResult
from trueskate_ai.collection.wda_action_timing import BOUNDARIES
from trueskate_ai.research import workshop_transfer_live as live
from trueskate_ai.research import workshop_transfer_pilot as pilot
from trueskate_ai.research.curved_audit import save_new

REPO = Path(__file__).resolve().parents[1]
FROZEN = REPO / 'research/experiments/XR2-WORKSHOP-TRANSFER-PILOT-PROVISIONAL.manifest.json'
REVISION = 'a' * 40
EVIDENCE = {'reservation.json', 'planned.json', 'initial-settle.json', 'initial-scene.png',
            'original.mov', 'wda-timing.json', 'execution.json'}


@pytest.fixture(scope='module')
def cli():
    spec = importlib.util.spec_from_file_location(
        'workshop_transfer_cli', REPO / 'scripts/collection/run_workshop_transfer_pilot.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path, cli):
    """Any real subprocess, socket, URL, Appium session or default board read fails the test."""
    import appium.webdriver
    import trueskate_ai.collection.wda_action_timing as wda_timing
    contacts = []
    def refuse(*args, **kwargs):
        contacts.append(repr(args)[:200])
        raise RuntimeError('offline test attempted a real service call')
    for name in ('run', 'call', 'check_call', 'check_output', 'Popen'):
        monkeypatch.setattr(subprocess, name, refuse)
    monkeypatch.setattr(urllib.request, 'urlopen', refuse)
    monkeypatch.setattr(wda_timing, 'urlopen', refuse)
    monkeypatch.setattr(socket, 'create_connection', refuse)
    monkeypatch.setattr(socket.socket, 'connect', refuse)
    monkeypatch.setattr(appium.webdriver, 'Remote', refuse)
    monkeypatch.setattr(cli.board_grant, '__defaults__', (tmp_path / 'no-real-RIG-BOARD.json',))
    yield
    assert not contacts, contacts


def reviewed_source():
    return dict(schema=pilot.CANDIDATE_SCHEMA, device=pilot.DEVICE, park=pilot.PARK,
                device_logical_size=pilot.SIZE,
                operator_review=dict(reviewer='fixture reviewer', status='reviewed', note='synthetic'),
                settings=dict(profile='fixture', allow_idle_navigation=True),
                board=dict(deck='fixture'), initial_state=dict(camera='fixture'),
                candidates=[dict(id=f'line_{i}', kind='single_contact', condition=f'active-{i}',
                                 pre_sample_reset=True, reason=f'fixture line {i}', source='test fixture',
                                 hypothesized_effect='unknown',
                                 points=[[.30 + i * .01, .4], [.65 + i * .01, .45 + i * .005]],
                                 times_ms=[0, 300 + i * 100]) for i in range(4)] + [
                    dict(id=f'control_{reset}', kind='no_touch', condition=f'no-touch-reset-{reset}',
                         pre_sample_reset=reset, reason='fixture control', source='test fixture',
                         hypothesized_effect='unknown', points=[], times_ms=[])
                    for reset in (True, False)])


def freeze(directory, repo=REPO):
    directory.mkdir(parents=True)
    (directory / 'candidates.json').write_text(json.dumps(reviewed_source()))
    return pilot.freeze(directory / 'candidates.json', directory / 'manifest.json',
                        repo=repo, wda_revision=REVISION)


@pytest.fixture
def manifest(tmp_path):
    value = freeze(tmp_path / 'plan')
    assert value['trials'][0]['candidate_kind'] == 'no_touch'
    assert value['trials'][0]['candidate_id'] == 'control_True'
    return value


def read(path):
    return json.loads(Path(path).read_text())


def trial_of(manifest, candidate_id):
    return next(t for t in manifest['trials'] if t['candidate_id'] == candidate_id)


class Clock:
    def __init__(self):
        self.now = 0.
    def __call__(self):
        return self.now
    def sleep(self, seconds):
        assert seconds >= 0
        self.now += seconds


@dataclass
class Video:
    mov_path: Path
    started_at_epoch_s: float = 1000.


class Recorder:
    def __init__(self, log=None, clock=None):
        self.log, self.clock = ([] if log is None else log), clock
        self.starts = self.stops = 0
        self.start_latency_s, self.fail_stop = 0., False
    def start(self):
        self.starts += 1
        self.log.append(('start',))
        if self.clock:
            self.clock.sleep(self.start_latency_s)
    def stop_and_save(self, path):
        self.stops += 1
        self.log.append(('stop',))
        if self.fail_stop:
            raise RuntimeError('synthetic retrieval failure')
        Path(path).write_bytes(b'synthetic native mov')
        return Video(Path(path))


class Timing:
    """Instrumented-WDA stand-in: one valid record per submitted W3C request."""
    def __init__(self, clock):
        self.clock, self.records, self.active = clock, [], False
        self.starts = self.stops = self.cleanups = 0
    def start(self):
        self.starts += 1
        self.active = True
    def record(self):
        if not self.active:
            return
        t = self.clock()
        self.records.append(dict(sequence=len(self.records), outcome='success', session_id='synthetic-wda',
                                 missing_ios_callback=False, ios_callback_result=True,
                                 **{b: dict(monotonic_s=t + i * .01, epoch_s=1000 + t + i * .01)
                                    for i, b in enumerate(BOUNDARIES)}))
    def stop(self):
        self.active = False
        self.stops += 1
        return dict(schema_version=1, build_revision=REVISION, dropped_records=0, records=list(self.records))
    def cleanup(self):
        self.cleanups += 1


class Rig:
    """Injected transport for one trial; board reads, guards and phone calls are logged in order."""
    def __init__(self, manifest, root, trial_id='trial_01'):
        self.manifest, self.trial_id, self.out = manifest, trial_id, root / trial_id
        self.clock, self.log = Clock(), []
        self.recorder, self.timing = Recorder(self.log, self.clock), Timing(self.clock)
        self.perform_s = .35  # 50 ms tap plus the ~0.3 s WDA request return (GESTURES.md).
        self.settled = SettleResult(True, .5, [.4, .3])
        self.on_perform = self.on_guard = self.on_sleep = self.revoke = None

    def sent(self):
        return [entry[1:] for entry in self.log if entry[0] == 'send']

    def perform(self, spec):
        self.log.append(('send', spec['kind'], round(self.clock(), 6)))
        if self.on_perform:
            self.on_perform(spec)
        self.timing.record()
        self.clock.sleep(self.perform_s)
        return {'value': None}

    def guard(self):
        self.log.append(('guard',))
        if self.on_guard:
            self.on_guard()
        return b'synthetic png'

    def board_guard(self):
        self.log.append(('board',))
        if self.revoke and self.revoke():
            raise RuntimeError('RIG-BOARD now.who does not grant this XR2 run')
        return dict(owner='fixture owner', request_status='granted', exclusive=True)

    def sleep(self, seconds):
        self.clock.sleep(seconds + (self.on_sleep(seconds) if self.on_sleep else 0.))

    def run(self):
        return live.run_frozen_trial(
            manifest=self.manifest, trial_id=self.trial_id, repo=REPO, out=self.out,
            recorder=self.recorder, timing=self.timing, perform=self.perform,
            screenshot=lambda: b'synthetic png', guard=self.guard, settle=lambda max_wait_s: self.settled,
            board_guard=self.board_guard, clock=self.clock, sleep=self.sleep,
            epoch=lambda: 1000 + self.clock())


@pytest.mark.parametrize('candidate_id', ['line_0', 'control_True', 'control_False'])
def test_one_frozen_minute_retains_all_evidence_and_admits_nothing(manifest, tmp_path, candidate_id):
    trial = trial_of(manifest, candidate_id)
    rig = Rig(manifest, tmp_path / 'attempts', trial['trial_id'])
    execution = rig.run()
    assert {p.name for p in rig.out.iterdir()} == EVIDENCE
    # The no-touch interval is planned and logged but never sent to WDA.
    assert [kind for kind, _ in rig.sent()] == ['pre_record_reset'] + [
        c['kind'] for c in trial['commands'] if c.get('dispatch', True)]
    assert rig.recorder.starts == rig.recorder.stops == 1 and rig.timing.stops == 1 and not rig.timing.active
    assert execution['video']['stop_call_monotonic_s'] - execution['video']['start_call_monotonic_s'] == pytest.approx(live.MAX_RECORDING_S)
    assert execution == read(rig.out / 'execution.json')
    assert execution['error'] is None and execution['failures'] == [] and execution['timing_report_retained']
    assert [e['dispatched'] for e in execution['events']] == [c.get('dispatch', True) for c in trial['commands']]
    assert all(e['success'] for e in execution['events'])
    assert all(row['lateness_s'] == pytest.approx(0.) for row in execution['schedule'])
    last_control = max(i for i, entry in enumerate(rig.log)
                       if entry[0] == 'send' and entry[1] == 'control')
    assert [entry[0] for entry in rig.log[last_control + 1:]] == ['board', 'stop']
    reservation = read(rig.out / 'reservation.json')
    assert (reservation['trial_id'], reservation['candidate_sha256'], reservation['manifest_sha256']) == (
        trial['trial_id'], trial['candidate_sha256'], manifest['sha256'])
    assert reservation['no_replacements'] is True and reservation['board_authority']['owner'] == 'fixture owner'
    assert read(rig.out / 'planned.json')['trial'] == trial
    for name in ('reservation.json', 'planned.json', 'execution.json'):
        assert read(rig.out / name)['training_admission'] is False
    # Board and phone guards precede the reservation and every submission.
    assert rig.log[:2] == [('board',), ('guard',)]
    gates = set()
    for kind, *_ in rig.log[rig.log.index(('start',)):]:
        if kind == 'send':
            assert gates == {'board', 'guard'}
            gates = set()
        elif kind in ('board', 'guard'):
            gates.add(kind)


@pytest.mark.parametrize('failure', ['execution', 'interrupt', 'guard', 'stop', 'timing'])
def test_failure_stops_recorder_once_and_the_slot_cannot_be_retried(manifest, tmp_path, cli, failure):
    root = tmp_path / 'attempts'
    rig = Rig(manifest, root)
    def fail_sample(spec):
        if spec['kind'] == 'reset' and spec['slot_s'] == 5:
            raise (KeyboardInterrupt if failure == 'interrupt' else OSError)('synthetic WDA failure')
    def lose_foreground():
        if ('reset',) in [tuple(sent[:1]) for sent in rig.sent()]:
            raise RuntimeError('True Skate foreground lost')
    if failure in ('execution', 'interrupt'):
        rig.on_perform = fail_sample
    elif failure == 'guard':
        rig.on_guard = lose_foreground
    elif failure == 'stop':
        rig.recorder.fail_stop = True
    else:
        rig.timing.record = lambda: None  # WDA retained no record of the submitted requests.
    with pytest.raises(RuntimeError) as raised:
        rig.run()
    execution, record = read(rig.out / 'execution.json'), read(rig.out / 'live-failure.json')
    assert execution['error'] == record['error'] == str(raised.value)
    assert record['no_replacements'] is True and record['training_admission'] is False
    assert rig.recorder.starts == rig.recorder.stops == 1
    assert rig.timing.stops == 1 and (rig.out / 'wda-timing.json').is_file()
    assert (rig.out / 'original.mov').is_file() == (failure != 'stop')
    every = ['pre_record_reset'] + [c['kind'] for c in manifest['trials'][0]['commands']
                                    if c.get('dispatch', True)]
    expected = every[:3] if failure in ('execution', 'interrupt', 'guard') else every
    assert [kind for kind, _ in rig.sent()] == expected
    rig.on_perform = rig.on_guard = None
    with pytest.raises(FileExistsError):
        rig.run()
    assert rig.recorder.starts == 1 and len(rig.sent()) == len(expected)
    for selected in (None, 'trial_01', 'trial_02'):
        with pytest.raises(RuntimeError, match='no replacement'):
            cli._remaining(manifest, root, selected)


@pytest.mark.parametrize('when,sent', [('before_reservation', None), ('before_recording', []),
                                       ('mid_schedule', ['pre_record_reset', 'control', 'reset'])])
def test_board_revocation_aborts_before_the_next_phone_action(manifest, tmp_path, when, sent):
    rig = Rig(manifest, tmp_path / 'attempts')
    rig.revoke = {'before_reservation': lambda: True,
                  'before_recording': lambda: rig.log.count(('board',)) > 1,
                  'mid_schedule': lambda: ('reset',) in [tuple(s[:1]) for s in rig.sent()]}[when]
    with pytest.raises(RuntimeError, match='RIG-BOARD'):
        rig.run()
    if sent is None:  # No reservation, no guard, no phone contact.
        assert not rig.out.exists() and rig.log == [('board',)]
        return
    assert [kind for kind, _ in rig.sent()] == sent
    assert read(rig.out / 'live-failure.json')['no_replacements'] is True
    assert rig.recorder.starts == rig.recorder.stops == (1 if sent else 0)


@pytest.mark.parametrize('overrun,match,sent', [
    ('recorder_start', 'recorder startup exceeded 1 s', ['pre_record_reset']),
    ('wake', 'schedule wake overrun', ['pre_record_reset', 'control', 'reset']),
    ('guard', 'guard overran command slot', ['pre_record_reset']),
    ('execution', 'execution overran next slot', ['pre_record_reset', 'control', 'reset']),
    ('stop', 'recording exceeded 59 s stop deadline',
     ['pre_record_reset', 'control', 'reset', 'reset', 'control', 'reset', 'control']),
])
def test_schedule_overrun_aborts_with_retained_evidence(manifest, tmp_path, overrun, match, sent):
    rig = Rig(manifest, tmp_path / 'attempts')
    if overrun == 'recorder_start':
        rig.recorder.start_latency_s = 1.7  # The start control is due 1.5 s after the start call.
    elif overrun == 'wake':
        rig.on_sleep = lambda seconds: .2 if rig.clock() + seconds == pytest.approx(14.35) else 0.
    elif overrun == 'guard':
        rig.on_guard = lambda: rig.recorder.starts and rig.clock.sleep(1.7)
    elif overrun == 'execution':
        rig.on_perform = lambda spec: spec['kind'] == 'reset' and spec['slot_s'] == 5 and rig.clock.sleep(8.)
    else:
        rig.on_sleep = lambda seconds: .2 if rig.clock() > 57 and seconds > 1 else 0.
    with pytest.raises(RuntimeError, match=match):
        rig.run()
    assert [kind for kind, _ in rig.sent()] == sent
    assert rig.recorder.starts == rig.recorder.stops == 1
    assert match in read(rig.out / 'live-failure.json')['error']
    assert read(rig.out / 'execution.json')['training_admission'] is False


def test_profiled_full_guard_latency_fits_the_frozen_schedule(manifest, tmp_path):
    rig = Rig(manifest, tmp_path / 'attempts')
    rig.on_guard = lambda: rig.clock.sleep(1.12)  # Ownership 0.18 s + screenshot 0.38 s + image checks 0.56 s.
    execution = rig.run()
    assert execution['error'] is None
    assert all(row['lateness_s'] == pytest.approx(0.) for row in execution['schedule'])


def test_technical_review_cannot_execute_an_unused_active_probe(tmp_path):
    from tests.test_workshop_transfer_pilot import _candidate_source
    source = _candidate_source()
    source['operator_review']['scope'] = 'trial_01_no_touch_technical'
    candidates = tmp_path / 'technical-candidates.json'
    candidates.write_text(json.dumps(source))
    technical = pilot.freeze(candidates, tmp_path / 'technical-manifest.json',
                              repo=REPO, wda_revision=REVISION)
    rig = Rig(technical, tmp_path / 'attempts')
    active = next(t for t in technical['trials'] if t['candidate_kind'] != 'no_touch')
    with pytest.raises(ValueError, match='review scope'):
        live.run_frozen_trial(manifest=technical, trial_id=active['trial_id'], repo=REPO,
                              out=tmp_path / 'forbidden', recorder=rig.recorder,
                              timing=rig.timing, perform=rig.perform, screenshot=lambda: b'png',
                              guard=rig.guard, settle=lambda _: rig.settled, board_guard=rig.board_guard,
                              clock=rig.clock, sleep=rig.sleep, epoch=rig.clock)
    assert rig.recorder.starts == 0 and not (tmp_path / 'forbidden').exists()


def test_unsettled_initial_scene_keeps_its_evidence_and_never_records(manifest, tmp_path):
    rig = Rig(manifest, tmp_path / 'attempts')
    rig.settled = SettleResult(False, 10., [3.3, 2.5])
    with pytest.raises(RuntimeError, match='failed to settle'):
        rig.run()
    assert read(rig.out / 'initial-settle.json') == rig.settled.summary()
    assert rig.recorder.starts == rig.timing.starts == 0
    assert [kind for kind, _ in rig.sent()] == ['pre_record_reset']
    assert read(rig.out / 'live-failure.json')['no_replacements'] is True


def test_unreviewed_tampered_or_unknown_plans_never_reserve(manifest, tmp_path):
    root = tmp_path / 'attempts'
    tampered = copy.deepcopy(manifest)
    tampered['trials'][0]['commands'][2]['slot_s'] = 15
    unreviewed = copy.deepcopy(manifest)
    unreviewed['operator_review']['status'] = 'unqualified'
    unreviewed['sha256'] = pilot.digest({k: v for k, v in unreviewed.items() if k != 'sha256'})
    for value, trial_id, match in ((unreviewed, 'trial_01', 'reviewed candidates'),
                                   (tampered, 'trial_01', 'seal mismatch'),
                                   (manifest, 'trial_25', '24-slot schedule')):
        rig = Rig(value, root, trial_id)
        with pytest.raises(ValueError, match=match):
            rig.run()
        assert rig.log == []
    assert not root.exists()


def own(board):
    return board['requests'][-1]


BOARDS = {
    'granted': (lambda b: None, 'granted'),
    'active': (lambda b: own(b).update(status='active'), 'active'),
    'earlier_own_request_done': (lambda b: b['requests'].insert(0, dict(own(b), status='done')), 'granted'),
    'done': (lambda b: own(b).update(status='done'), None),
    'pending': (lambda b: own(b).update(status='pending'), None),
    'granting_session_still_named': (lambda b: b['now'].update(who='claude xr1-touch-delivery-pilot'), 'granted'),
    'competing_other_live_grant': (lambda b: b['requests'].insert(0, dict(
        who='claude xr1-touch-delivery-pilot', status='active', exclusive=True)), None),
    'no_current_holder': (lambda b: b.update(now=None), None),
    'request_of_other_owner': (lambda b: own(b).update(who='codex another-task'), None),
    'two_live_requests': (lambda b: b['requests'].append(dict(own(b), status='active')), None),
    'not_exclusive': (lambda b: own(b).update(exclusive=False), None),
    'exclusive_unstated': (lambda b: own(b).pop('exclusive'), None),
    'exclusive_as_text': (lambda b: own(b).update(exclusive='true'), None),
    'requests_missing': (lambda b: b.pop('requests'), None),
}


@pytest.mark.parametrize('case', BOARDS)
def test_board_grant_needs_one_exclusive_live_request_for_the_owner(cli, tmp_path, case):
    change, status = BOARDS[case]
    board = dict(now=dict(who=cli.BOARD_OWNER, what='bounded XR2 Workshop pilot', until='fixture'),
                 requests=[dict(who='claude xr1-touch-delivery-pilot', need='XR1 capture', exclusive=True,
                                minutes=80, earliest='fixture', status='done'),
                           dict(who=cli.BOARD_OWNER, need='bounded XR2 pilot', exclusive=True,
                                minutes=45, earliest='fixture', status='granted')])
    change(board)
    path = tmp_path / 'RIG-BOARD.json'
    path.write_text(json.dumps(board))
    if status is None:
        with pytest.raises(RuntimeError, match='RIG-BOARD'):
            cli.board_grant(path)
        return
    assert cli.board_grant(path) == dict(board_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                         owner=cli.BOARD_OWNER, request_status=status, exclusive=True,
                                         now=board['now'])


def attempt(root, manifest, trial_id, *, skip=(), error=None, failure=False, sha=None, recorded_id=None):
    directory = root / trial_id
    directory.mkdir(parents=True)
    save_new(directory / 'reservation.json', dict(trial_id=trial_id, manifest_sha256=manifest['sha256']))
    save_new(directory / 'planned.json', dict(manifest_sha256=manifest['sha256'],
                                              trial=next(t for t in manifest['trials'] if t['trial_id'] == trial_id)))
    if 'original.mov' not in skip:
        (directory / 'original.mov').write_bytes(b'synthetic native mov')
    if 'wda-timing.json' not in skip:
        save_new(directory / 'wda-timing.json', dict(records=[]))
    if 'execution.json' not in skip:
        artifacts = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                     for name in ('original.mov', 'wda-timing.json') if (directory / name).is_file()}
        save_new(directory / 'execution.json', dict(trial_id=recorded_id or trial_id,
                                                    manifest_sha256=sha or manifest['sha256'],
                                                    artifacts_sha256=artifacts, error=error))
    if failure:
        save_new(directory / 'live-failure.json', dict(error='synthetic', no_replacements=True))


def test_remaining_offers_only_the_next_unreserved_slot(manifest, tmp_path, cli):
    root = tmp_path / 'attempts'
    root.mkdir()
    ids = [t['trial_id'] for t in manifest['trials']]
    assert [t['trial_id'] for t in cli._remaining(manifest, root, None)] == ids
    assert cli._remaining(manifest, root, 'trial_01') == manifest['trials'][:1]
    attempt(root, manifest, 'trial_01')
    assert [t['trial_id'] for t in cli._remaining(manifest, root, None)] == ids[1:]
    assert cli._remaining(manifest, root, 'trial_02') == manifest['trials'][1:2]
    for selected in ('trial_01', 'trial_03', 'trial_99'):
        with pytest.raises(ValueError, match='next unreserved'):
            cli._remaining(manifest, root, selected)
    for trial_id in ids[1:]:
        attempt(root, manifest, trial_id)
    assert cli._remaining(manifest, root, None) == []
    with pytest.raises(ValueError, match='next unreserved'):
        cli._remaining(manifest, root, 'trial_24')


@pytest.mark.parametrize('case', ['gap', 'gap_before_first', 'reserved_only', 'no_movie', 'no_timing',
                                  'changed_movie', 'changed_timing',
                                  'failed', 'failure_record', 'other_manifest', 'other_trial'])
def test_remaining_refuses_gaps_and_incomplete_or_failed_attempts(manifest, tmp_path, cli, case):
    root = tmp_path / 'attempts'
    if case == 'gap':
        attempt(root, manifest, 'trial_01')
        attempt(root, manifest, 'trial_03')
    elif case == 'gap_before_first':
        attempt(root, manifest, 'trial_02')
    else:
        attempt(root, manifest, 'trial_01', **dict(
            reserved_only=dict(skip=('original.mov', 'wda-timing.json', 'execution.json')),
            no_movie=dict(skip=('original.mov',)), no_timing=dict(skip=('wda-timing.json',)),
            changed_movie={}, changed_timing={},
            failed=dict(error='RuntimeError: schedule wake overrun'), failure_record=dict(failure=True),
            other_manifest=dict(sha='0' * 64), other_trial=dict(recorded_id='trial_02'))[case])
        if case == 'changed_movie':
            (root / 'trial_01/original.mov').write_bytes(b'changed')
        if case == 'changed_timing':
            (root / 'trial_01/wda-timing.json').write_bytes(b'changed')
    for selected in (None, 'trial_01', 'trial_02'):
        with pytest.raises(RuntimeError, match='gap' if case.startswith('gap') else 'no replacement'):
            cli._remaining(manifest, root, selected)


def test_canonical_root_is_bound_to_one_manifest(manifest, tmp_path, cli, monkeypatch):
    root = tmp_path / 'XR2-WORKSHOP-TRANSFER-PILOT'
    monkeypatch.setattr(cli, 'RIG_EXPERIMENT_ROOT', root)
    attempts = cli._attempts_root(manifest)
    assert attempts == root / 'attempts'
    assert read(root / 'manifest-binding.json') == dict(
        experiment=manifest['experiment'], manifest_sha256=manifest['sha256'])
    assert cli._attempts_root(manifest) == attempts
    (root / 'manifest-binding.json').write_text(json.dumps(dict(
        experiment=manifest['experiment'], manifest_sha256='0' * 64)))
    with pytest.raises(RuntimeError, match='bound to another manifest'):
        cli._attempts_root(manifest)


def test_qualification_checks_all_native_sources_and_flags(manifest, tmp_path, cli):
    rig = Rig(manifest, tmp_path / 'attempts')
    rig.run()
    root = rig.out.parent
    with pytest.raises(RuntimeError, match='native qualification'):
        cli._trial_01_qualified(manifest, root)
    sources = {name: hashlib.sha256((rig.out / name).read_bytes()).hexdigest()
               for name in cli.QUALIFICATION_FILES}
    qualification = dict(schema=cli.QUALIFICATION_SCHEMA, trial_id='trial_01',
                         manifest_sha256=manifest['sha256'], accepted=True,
                         training_admission=False, source_sha256=sources,
                         technical_capture={flag: True for flag in cli.QUALIFICATION_FLAGS})
    (rig.out / 'qualification.json').write_text(json.dumps(qualification))
    cli._trial_01_qualified(manifest, root)
    qualification['technical_capture']['native_pts_verified'] = False
    (rig.out / 'qualification.json').write_text(json.dumps(qualification))
    with pytest.raises(RuntimeError, match='invalid'):
        cli._trial_01_qualified(manifest, root)
    qualification['technical_capture']['native_pts_verified'] = True
    (rig.out / 'qualification.json').write_text(json.dumps(qualification))
    (rig.out / 'original.mov').write_bytes(b'mutated after qualification')
    with pytest.raises(RuntimeError, match='source changed'):
        cli._trial_01_qualified(manifest, root)


@pytest.mark.parametrize('state', ['ready', 'daemon_stopped', 'no_tunnel', 'other_device', 'leftover',
                                   'unlistable'])
def test_recording_checks_only_read_tunnel_and_attachment_state(cli, monkeypatch, state):
    commands = []
    def check_output(argv, **kwargs):
        commands.append(argv)
        return 'state = not running' if state == 'daemon_stopped' else 'state = running'
    def urlopen(url, timeout):
        assert url == cli.TUNNEL_REGISTRY + 'synthetic-xr2'
        if state == 'no_tunnel':
            raise urllib.error.HTTPError(url, 404, 'Not Found', {}, io.BytesIO(b''))
        return io.BytesIO(b'{"udid": "synthetic-other"}' if state == 'other_device' else b'{"udid": "synthetic-xr2"}')
    def run(argv, **kwargs):
        commands.append(argv)
        count = 2 if state == 'leftover' else 0
        return SimpleNamespace(returncode=int(state == 'unlistable'), stderr='',
                               stdout=f'Found {count} UUID-shaped attachments in testmanagerd Attachments')
    monkeypatch.setattr(cli.subprocess, 'check_output', check_output)
    monkeypatch.setattr(cli.subprocess, 'run', run)
    monkeypatch.setattr(cli.urllib.request, 'urlopen', urlopen)
    if state == 'ready':
        cli._recording_cleanup_ready('synthetic-xr2')
    else:
        with pytest.raises(OSError if state == 'no_tunnel' else RuntimeError):
            cli._recording_cleanup_ready('synthetic-xr2')
    # Only launchd status and a dry-run XR2 listing: nothing is started, kicked or deleted.
    assert commands[0] == ['launchctl', 'print', 'system/com.trueskate.remotexpc-tunnel']
    assert all(argv == ['appium', 'driver', 'run', 'xcuitest', 'cleanup-videos', '--',
                        '--udid', 'synthetic-xr2', '--dry-run'] for argv in commands[1:])


def test_cli_refuses_laptop_and_unreviewed_manifest_before_any_contact(cli, monkeypatch, tmp_path):
    root = tmp_path / 'experiment'
    monkeypatch.setattr(cli, 'RIG_EXPERIMENT_ROOT', root)
    argv = ['--manifest', str(FROZEN), '--trial-id', 'trial_01']
    monkeypatch.setattr(cli, 'board_grant', lambda *a: pytest.fail('board read before local gates'))
    monkeypatch.setattr(cli.socket, 'gethostname', lambda: 'laptop')
    with pytest.raises(RuntimeError, match='training-server only'):
        cli.main(argv)
    monkeypatch.setattr(cli.socket, 'gethostname', lambda: 'training-server')
    with pytest.raises(ValueError, match='reviewed candidates must be frozen'):
        cli.main(argv)
    assert not root.exists()


def fixture_repo(tmp_path):
    """Copies of the sealed sources plus a synthetic .env; the real checkout is never written."""
    repo = tmp_path / 'repo'
    for name in pilot.SOURCE_PATHS:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / name, repo / name)
    (repo / '.env').write_text('IPHONE_XR2_UDID=synthetic-xr2\nIPHONE_XR_UDID=synthetic-xr1\n')
    return repo


def test_cli_rejects_xr1_udid_alias_before_board_or_appium(cli, monkeypatch, tmp_path):
    repo = fixture_repo(tmp_path)
    freeze(tmp_path / 'plan', repo=repo)
    (repo / '.env').write_text('IPHONE_XR2_UDID=same-device\nIPHONE_XR_UDID=same-device\n')
    monkeypatch.setattr(cli, 'REPO', repo)
    monkeypatch.setattr(cli.socket, 'gethostname', lambda: 'training-server.local')
    monkeypatch.setattr(cli, 'board_grant', lambda: pytest.fail('board read before UDID check'))
    with pytest.raises(RuntimeError, match='distinct XR2 and XR1 UDIDs'):
        cli.main(['--manifest', str(tmp_path / 'plan/manifest.json'), '--trial-id', 'trial_01'])


def test_cli_runs_next_slots_on_xr2_only_and_stops_without_replacement(cli, monkeypatch, tmp_path):
    import appium.webdriver
    import trueskate_ai.collection.gameplay_filter as gameplay
    import trueskate_ai.collection.scene_settle as scene
    import trueskate_ai.collection.wda_action_timing as wda_timing
    import trueskate_ai.collection.xctest_capture as capture
    from trueskate_ai.sim.device import BUNDLE_ID
    repo = fixture_repo(tmp_path)
    freeze(tmp_path / 'plan', repo=repo)
    experiment_root = tmp_path / 'experiment'
    root = experiment_root / 'attempts'
    argv = ['--manifest', str(tmp_path / 'plan/manifest.json')]
    clock = Clock()
    rig = SimpleNamespace(driver=None, timing=None, trial=None, fail_trial=None, runs=[], urls=[],
                          boards=0, cleanups=[], quits=0, recorders=[], idle=[])
    monkeypatch.setattr(cli, 'REPO', repo)
    monkeypatch.setattr(cli, 'RIG_EXPERIMENT_ROOT', experiment_root)
    monkeypatch.setenv('IPHONE_XR2_UDID', 'inherited-udid')  # The rig .env must win.
    monkeypatch.setattr(cli.socket, 'gethostname', lambda: 'training-server')
    monkeypatch.setattr(cli.signal, 'signal', lambda *a: None)

    def board():
        rig.boards += 1
        return dict(owner=cli.BOARD_OWNER, request_status='granted', exclusive=True)

    def http(url, payload=None):
        assert payload is None and url.startswith(('http://127.0.0.1:8103/', 'http://127.0.0.1:4726/')), url
        rig.urls.append(url)
        owned = rig.driver is not None and not rig.driver.closed
        if url.endswith('/appium/sessions'):
            return dict(value=[dict(id='synthetic-appium')] if owned else [])
        if url.endswith('/status'):
            return dict(value={}, sessionId='synthetic-wda' if owned else None)
        if url.endswith('/wda/activeAppInfo'):
            return dict(value=dict(bundleId=BUNDLE_ID))
        if url.endswith('/wda/video'):
            return dict(value=None)
        if url.endswith('/session/synthetic-wda/wda/actionTiming'):
            return dict(value=dict(schema_version=1, build_revision=REVISION, enabled=False))
        if url.endswith('/screenshot'):
            return dict(value=base64.b64encode(b'synthetic png').decode())
        raise AssertionError(f'unexpected XR2 request {url}')

    class Driver:
        def __init__(self, url, *, options):
            assert url == 'http://127.0.0.1:4726'
            rig.caps, rig.driver = options.to_capabilities(), self
            self.closed, self.session_id = False, 'synthetic-appium'
            self.capabilities = {'udid': rig.caps['appium:udid']}
        def get_window_size(self):
            return {'width': 414, 'height': 896}
        def query_app_state(self, bundle_id):
            return 4 if bundle_id == BUNDLE_ID else 1
        def execute(self, command, payload):
            assert command == 'actions' and not self.closed
            if rig.trial == rig.fail_trial:
                raise OSError('synthetic WDA failure')
            rig.timing.record()
            clock.sleep(.35)
            return {'value': None}
        def quit(self):
            self.closed = True
            rig.quits += 1

    def timing_capture(*, wda_port, expected_revision):
        assert (wda_port, expected_revision) == (8103, REVISION)
        rig.timing = Timing(clock)
        return rig.timing

    def recorder(driver, *, fps):
        assert driver is rig.driver
        rig.recorders.append((fps, Recorder()))
        return rig.recorders[-1][1]

    def run(**kwargs):
        rig.trial = kwargs['trial_id']
        rig.runs.append(rig.trial)
        assert kwargs['out'] == root / rig.trial and kwargs['board_guard'] is board
        return live.run_frozen_trial(**kwargs, clock=clock, sleep=clock.sleep, epoch=lambda: 1000 + clock())

    monkeypatch.setattr(cli, 'board_grant', board)
    monkeypatch.setattr(cli, '_recording_cleanup_ready', rig.cleanups.append)
    monkeypatch.setattr(cli, 'run_frozen_trial', run)
    monkeypatch.setattr(wda_timing, '_http_json', http)
    monkeypatch.setattr(wda_timing, 'WDAActionTimingCapture', timing_capture)
    monkeypatch.setattr(capture, 'XCTestScreenRecorder', recorder)
    monkeypatch.setattr(scene, 'wait_for_centre_settle', lambda screenshot, **kw: SettleResult(bool(screenshot()), .5))
    monkeypatch.setattr(gameplay, 'is_editor_frame', lambda image: False)
    monkeypatch.setattr(gameplay, '_to_rgb01', lambda image: image)
    monkeypatch.setattr(gameplay, 'is_menu_frame', lambda image, *, allow_idle_navigation:
                        rig.idle.append(allow_idle_navigation))
    monkeypatch.setattr(appium.webdriver, 'Remote', Driver)

    cli.main(argv + ['--trial-id', 'trial_01'])
    assert rig.runs == ['trial_01'] and [p.name for p in root.iterdir()] == ['trial_01']
    assert {p.name for p in (root / 'trial_01').iterdir()} == EVIDENCE
    assert rig.quits == 1 and rig.recorders[0][0] == 30 and rig.recorders[0][1].stops == 1
    assert rig.cleanups == ['synthetic-xr2', 'synthetic-xr2'] and set(rig.idle) == {True}
    assert {key: rig.caps['appium:' + key] for key in ('udid', 'webDriverAgentUrl', 'wdaLocalPort',
                                                       'usePrebuiltWDA', 'noReset', 'bundleId')} == dict(
        udid='synthetic-xr2', webDriverAgentUrl='http://127.0.0.1:8103', wdaLocalPort=8103,
        usePrebuiltWDA=True, noReset=True, bundleId=BUNDLE_ID)
    assert {key: rig.caps['appium:' + key] for key in
            ('autoLaunch', 'forceAppLaunch', 'shouldTerminateApp', 'useNewWDA')} == dict(
                autoLaunch=False, forceAppLaunch=False, shouldTerminateApp=False, useNewWDA=False)

    contacted = (len(rig.urls), rig.boards, rig.quits)
    with pytest.raises(ValueError, match='next unreserved'):
        cli.main(argv + ['--trial-id', 'trial_01'])
    assert (len(rig.urls), rig.quits) == (contacted[0], contacted[2])
    assert rig.boards == contacted[1] + 1

    with pytest.raises(RuntimeError, match='native qualification'):
        cli.main(argv + ['--remaining'])
    files = {name: hashlib.sha256((root / 'trial_01' / name).read_bytes()).hexdigest()
             for name in cli.QUALIFICATION_FILES}
    save_new(root / 'trial_01/qualification.json', dict(
        schema=cli.QUALIFICATION_SCHEMA, trial_id='trial_01',
        manifest_sha256=read(tmp_path / 'plan/manifest.json')['sha256'],
        source_sha256=files, accepted=True, training_admission=False,
        technical_capture={flag: True for flag in cli.QUALIFICATION_FLAGS}))

    rig.fail_trial = 'trial_03'
    with pytest.raises(RuntimeError, match='synthetic WDA failure'):
        cli.main(argv + ['--remaining'])
    assert rig.runs == ['trial_01', 'trial_02', 'trial_03'] and rig.quits == 2
    assert sorted(p.name for p in root.iterdir()) == ['trial_01', 'trial_02', 'trial_03']
    assert read(root / 'trial_03/live-failure.json')['no_replacements'] is True
    contacted = (len(rig.urls), rig.boards)
    with pytest.raises(RuntimeError, match='no replacement'):
        cli.main(argv + ['--remaining'])
    assert len(rig.urls) == contacted[0] and rig.boards == contacted[1] + 1
