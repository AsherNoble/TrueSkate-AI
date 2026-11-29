from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from test_pico_training_schedule import parents
from trueskate_ai.collection import pico_training_schedule as sched


def test_compact_plan_preserves_every_report_and_sequence(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts' / 'ops'))
    from compact_timed_pico_plan import compact_file, compact_plan
    from collect_timed_pico_capture import verify_plan

    rows = parents()
    for row in rows:
        row['roles'] = ['index', 'middle']
        row['role_details'] = [dict(role_source='manual', geometry_status='as_proposed') for _ in range(2)]
    original = sched.make_schedule(7, 'train', rows, human_percent=50, reviewed_only=True, contact_profile='solo-board')
    source, out = tmp_path/'original.json', tmp_path/'compact.json'
    source.write_text(json.dumps(original))
    original_bytes = source.read_bytes()
    compact_file(source, out)
    assert source.read_bytes() == original_bytes
    plan = json.loads(out.read_bytes())
    assert plan['timing_parent_sha256'] == hashlib.sha256(original_bytes).hexdigest()
    assert original['duration_ms'] == 52_000 and 'timing_profile' not in original
    assert plan['duration_ms'] == 42_000 and plan['timing_profile'] == 'compact-42s'
    assert plan['sequences'] == original['sequences']
    assert Counter(s['origin'] for s in plan['sequences']) == {'human-derived':5, 'procedural':5}
    assert sum(g['purpose'] != 'training' for g in plan['gestures']) == 18
    original_paths = {g['gesture_id']:g for g in original['gestures']}
    assert original_paths.keys() == {g['gesture_id'] for g in plan['gestures']}
    shifts = defaultdict(set)
    origin = 1_000_000 + sched.BOARD_PHASE_US
    for g in plan['gestures']:
        old = original_paths[g['gesture_id']]
        assert g == dict(old, onset_ms=g['onset_ms'])
        delta = round(g['onset_ms']*1000) - round(old['onset_ms']*1000)
        assert delta % sched.timed.STEP_US == 0
        key = g['sequence_id'] if g['purpose'] == 'training' else g['sequence_id'].rsplit('-', 1)[0]
        shifts[key].add(delta)
        a = sched.timed.compile_path([old], origin)
        b = sched.timed.compile_path([g], origin)
        assert (b.first_slot_us, b.lift_slot_us) == (a.first_slot_us+delta, a.lift_slot_us+delta)
        for t in range(a.first_slot_us-sched.timed.STEP_US, a.lift_slot_us+1, sched.timed.STEP_US):
            assert a.state_at(t) == b.state_at(t+delta)
    assert all(len(values) == 1 for values in shifts.values())
    assert [shifts[f'cal-{band}'] for band in range(3)] == [{0}, {-5_000_000}, {-10_000_000}]
    windows = verify_plan(plan)
    assert windows == plan['preflight']['nominal_60hz_windows']
    assert [w['frame_count'] for w in windows] == [600,300,120]
    ordered = sorted(windows, key=lambda w: w['start_frame'])
    assert all(a['end_frame'] <= b['start_frame'] for a,b in zip(ordered,ordered[1:]))

    with pytest.raises(FileExistsError):
        compact_file(source, out)
    with pytest.raises(ValueError, match='original 52-second'):
        compact_plan(plan)
    with pytest.raises(ValueError, match='unsupported'):
        verify_plan({k:v for k,v in plan.items() if k != 'timing_profile'})
    with pytest.raises(ValueError, match='unsupported'):
        verify_plan(dict(original, timing_profile=sched.COMPACT_PROFILE))
    with pytest.raises(ValueError, match='unsupported'):
        verify_plan(dict(plan, timing_profile='unknown'))
    with pytest.raises(ValueError, match='sequence mix'):
        verify_plan(dict(plan, requested_mix={'human-derived':.2,'procedural':.8}))
    with pytest.raises(ValueError, match='calibration boundaries'):
        verify_plan(dict(plan, scheduled_training_intervals_ms=sched.TRAINING_INTERVALS))
    tampered = deepcopy(plan)
    next(g for g in tampered['gestures'] if g['purpose']=='clock_check')['onset_ms'] += 2
    with pytest.raises(ValueError, match='sweep identities'):
        verify_plan(tampered)
    with pytest.raises(ValueError, match='original 52-second'):
        compact_plan(sched.make_schedule(7, 'train', rows))


def test_asymmetric_opt_in_preserves_complete_contacts_calibration_and_mixed_windows(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
    from compact_timed_pico_plan import compact_file,compact_plan
    from collect_timed_pico_capture import verify_plan,capture_plan
    rows=parents()
    for row in rows:
        row['roles']=['index','middle']
        row['role_details']=[dict(role_source='manual',geometry_status='as_proposed') for _ in range(2)]
    original=sched.make_schedule(15,'train',rows,human_percent=50,reviewed_only=True,contact_profile='two-active')
    source=tmp_path/'original.json';source.write_text(json.dumps(original))
    out=tmp_path/'asymmetric.json'
    compact_file(source,out,profile=sched.ASYMMETRIC_PROFILE)
    plan=json.loads(out.read_text())
    assert plan==capture_plan(out,cadence=True)
    assert capture_plan(source,cadence=True)['timing_profile']==sched.COMPACT_PROFILE  # old default unchanged
    assert plan['duration_ms']==42_000
    assert plan['scheduled_training_intervals_ms']==[[6700,20700],[27100,35000]]
    assert plan['sequences']==original['sequences']
    assert Counter(s['origin'] for s in plan['sequences'])=={'human-derived':5,'procedural':5}
    originals={g['gesture_id']:g for g in original['gestures']}
    assert set(originals)=={g['gesture_id'] for g in plan['gestures']}
    shifts=defaultdict(set)
    for g in plan['gestures']:
        old=originals[g['gesture_id']]
        assert g==dict(old,onset_ms=g['onset_ms'])
        delta=round((g['onset_ms']-old['onset_ms'])*1000)
        assert delta%sched.timed.STEP_US==0
        key=g['sequence_id'] if g['purpose']=='training' else g['sequence_id'].rsplit('-',1)[0]
        shifts[key].add(delta)
    assert all(len(values)==1 for values in shifts.values())
    assert [shifts[f'cal-{band}'] for band in range(3)]==[{0},{-1_950_000},{-10_000_000}]
    windows=verify_plan(plan)
    assert [w['frame_count'] for w in windows]==[600,300,120]
    assert windows[0]['start_frame']>=402 and windows[0]['end_frame']<=1242
    assert all(a['end_frame']<=b['start_frame'] for a,b in zip(sorted(windows,key=lambda w:w['start_frame']),sorted(windows,key=lambda w:w['start_frame'])[1:]))
    retimed=sched.timed.retime_plan(plan,5000)
    assert verify_plan(retimed)==windows
    with pytest.raises(ValueError,match='sweep identities'):
        verify_plan(dict(plan,timing_profile=sched.COMPACT_PROFILE))
    with pytest.raises(ValueError,match='calibration boundaries'):
        verify_plan(dict(plan,scheduled_training_intervals_ms=sched.COMPACT_INTERVALS))
    assert compact_plan(original,profile=sched.ASYMMETRIC_PROFILE)['gestures']==plan['gestures']


def test_continuous_stock_profile_preserves_every_training_path_and_requires_independent_route(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
    from compact_timed_pico_plan import compact_file
    from collect_timed_pico_capture import verify_plan,capture_plan
    rows=parents()
    for row in rows:
        row['roles']=['index','middle']
        row['role_details']=[dict(role_source='manual',geometry_status='as_proposed') for _ in range(2)]
    original=sched.make_schedule(15,'train',rows,human_percent=50,reviewed_only=True,contact_profile='two-active')
    source=tmp_path/'original.json';source.write_text(json.dumps(original))
    out=tmp_path/'continuous.json'
    compact_file(source,out,profile=sched.CONTINUOUS_PROFILE)
    plan=json.loads(out.read_text())
    assert plan['duration_ms']==42000 and plan['scheduled_training_intervals_ms']==[[700,41300]]
    assert plan['sequences']==original['sequences']
    assert Counter(s['origin'] for s in plan['sequences'])=={'human-derived':5,'procedural':5}
    original_training={g['gesture_id']:g for g in original['gestures'] if g['purpose']=='training'}
    assert set(original_training)=={g['gesture_id'] for g in plan['gestures']}
    assert all(g['purpose']=='training' for g in plan['gestures'])
    assert plan['preflight']['calibration_fit_gestures']==plan['preflight']['calibration_check_gestures']==0
    shifts=defaultdict(set)
    for g in plan['gestures']:
        old=original_training[g['gesture_id']]
        assert dict(old,onset_ms=g['onset_ms'])==g
        delta=round((g['onset_ms']-old['onset_ms'])*1000)
        assert delta%sched.timed.STEP_US==0
        shifts[g['sequence_id']].add(delta)
    assert all(len(values)==1 for values in shifts.values())
    assert [w['frame_count'] for w in verify_plan(plan)]==[600,300,120]
    assert verify_plan(sched.timed.retime_plan(plan,5000))==verify_plan(plan)
    assert capture_plan(out,cadence=True)==plan
    with pytest.raises(ValueError,match='requires independent'):
        capture_plan(out,cadence=False)
    wrong=deepcopy(plan); wrong['preflight']['calibration_fit_gestures']=12
    with pytest.raises(ValueError,match='no in-game calibration'):
        verify_plan(wrong)
    wrong=deepcopy(plan);wrong['gestures'].append(next(g for g in original['gestures'] if g['purpose']!='training'))
    with pytest.raises(ValueError,match='sweep identities'):
        verify_plan(wrong)
