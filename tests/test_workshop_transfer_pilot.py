"""The XR2 transfer pilot can only freeze and inspect plans offline."""
import json
from pathlib import Path

import pytest

from trueskate_ai.research import workshop_transfer_pilot as pilot
from scripts.collection.prepare_workshop_transfer_pilot import main as pilot_cli

REPO = Path(__file__).resolve().parents[1]


def _candidate_source():
    return dict(schema=pilot.CANDIDATE_SCHEMA, device=pilot.DEVICE, park=pilot.PARK,
                device_logical_size=pilot.SIZE,
                operator_review=dict(reviewer='fixture reviewer', status='reviewed',
                                     note='test candidates only'),
                settings=dict(profile='fixture'), board=dict(deck='fixture'),
                initial_state=dict(camera='fixture'),
                candidates=[dict(id=f'line_{i}', kind='single_contact',
                                 condition=f'active-{i}', pre_sample_reset=True,
                                 reason=f'fixture line {i}', source='test fixture',
                                 hypothesized_effect='unknown',
                                 points=[[.30 + i * .01, .4], [.65 + i * .01, .45 + i * .005]],
                                 times_ms=[0, 300 + i * 100]) for i in range(4)] + [
                    dict(id=f'control_{reset}', kind='no_touch',
                         condition=f'no-touch-reset-{reset}', pre_sample_reset=reset,
                         reason='fixture control', source='test fixture',
                         hypothesized_effect='unknown', points=[], times_ms=[])
                    for reset in (True, False)])


def _freeze(tmp_path, source=None):
    candidate_file = tmp_path / 'candidates.json'
    candidate_file.write_text(json.dumps(source or _candidate_source()))
    manifest_file = tmp_path / 'pilot.json'
    value = pilot.freeze(candidate_file, manifest_file, repo=REPO, wda_revision='a' * 40)
    assert json.loads(manifest_file.read_text()) == value
    return value


def test_freezes_exactly_24_repeated_payloads_without_admission(tmp_path):
    value = _freeze(tmp_path)
    assert pilot.verify_manifest(value, repo=REPO) == value
    assert len(value['trials']) == 24
    assert [t['trial_id'] for t in value['trials']] == [f'trial_{i:02d}' for i in range(1, 25)]
    for block in range(1, 5):
        rows = [t for t in value['trials'] if t['block'] == block]
        assert len(rows) == 6
        assert {t['candidate_id'] for t in rows} == {c['id'] for c in value['candidates']}
    for trial in value['trials']:
        slots = [1.5, 5, 14, 22, 30, 49, 57] if trial['candidate_id'] != 'control_False' \
            else [1.5, 14, 22, 30, 49, 57]
        assert [c['slot_s'] for c in trial['commands']] == slots
        assert all(c['payload_sha256'] == pilot.digest(c['payload']) for c in trial['commands'])
        assert trial['training_admission'] is False
        if trial['candidate_kind'] == 'no_touch':
            command = next(c for c in trial['commands'] if c['kind'] == 'no_touch')
            assert command['payload'] == {'actions': []} and command['dispatch'] is False
    assert value['live_execution_implemented'] is True
    assert value['trials'][0]['candidate_kind'] == 'no_touch'
    assert value['trials'][0]['candidate_id'] == 'control_True'
    assert value['capture_policy']['fps'] == 30
    assert value['training_admission'] is False


def test_rejects_wrong_device_unsafe_command_and_tamper(tmp_path):
    wrong = _candidate_source()
    wrong['device'] = 'iPhone_XR'
    with pytest.raises(ValueError, match='XR2'):
        _freeze(tmp_path, wrong)
    wrong = _candidate_source()
    wrong['candidates'][0]['points'] = [[.01, .01], [.4, .4]]
    with pytest.raises(ValueError, match='protected controls'):
        _freeze(tmp_path, wrong)
    value = _freeze(tmp_path)
    value['trials'][0]['commands'][2]['slot_s'] = 15
    with pytest.raises(ValueError, match='seal mismatch'):
        pilot.verify_manifest(value, repo=REPO)


def test_preflight_reports_pending_board_and_current_live_gates(tmp_path):
    value = _freeze(tmp_path)
    report = pilot.preflight(value, repo=REPO, board_evidence=dict(
        board='RIG-BOARD', status='pending', device=pilot.DEVICE,
        manifest_sha256=value['sha256']))
    assert report['offline_plan_valid'] is True
    assert report['live_ready'] is False
    assert 'RIG-BOARD' in report['missing_gates'][0]
    assert 'action-timing' in report['missing_gates'][1]
    approved = dict(now=dict(who=pilot.BOARD_OWNER),
                    requests=[dict(who=pilot.BOARD_OWNER, status='granted', exclusive=True)])
    timing = dict(accepted=True, device=pilot.DEVICE, wda_revision='a' * 40,
                  schema_version=1, evidence_sha256='b' * 64)
    report = pilot.preflight(value, repo=REPO, board_evidence=approved,
                             timing_qualification=timing)
    assert report['live_ready'] is False
    assert report['board_snapshot_matches'] is True
    assert report['timing_claim_matches'] is True
    assert len(report['missing_gates']) == 4  # snapshots cannot prove current rig state


def test_inventory_retains_all_24_missing_attempt_slots(tmp_path):
    value = _freeze(tmp_path)
    report = pilot.inventory_attempts(value, repo=REPO, attempts_root=tmp_path / 'attempts')
    assert len(report['attempts']) == 24
    assert report['attempts_reserved'] == 0
    assert report['exact_pts_valid_count'] == 0
    assert report['complete'] is False
    assert report['training_admission'] is False


def test_technical_review_authorizes_only_the_first_no_touch_trial(tmp_path):
    source = _candidate_source()
    source['operator_review']['scope'] = 'trial_01_no_touch_technical'
    value = _freeze(tmp_path, source)
    assert pilot.review_allows_trial(value, 'trial_01')
    assert not pilot.review_allows_trial(value, 'trial_02')
    assert not pilot.review_allows_trial(value, None)
    report = pilot.preflight(value, repo=REPO)
    assert any('active candidates remain unqualified' in gate for gate in report['missing_gates'])


def test_cli_has_no_live_runner_and_preflight_exits_blocked(tmp_path, capsys):
    value = _freeze(tmp_path)
    with pytest.raises(SystemExit) as missing:
        pilot_cli(['run'])
    assert missing.value.code == 2
    with pytest.raises(SystemExit) as blocked:
        pilot_cli(['preflight', '--manifest', str(tmp_path / 'pilot.json')])
    assert blocked.value.code == 2
    assert '"live_ready": false' in capsys.readouterr().out
