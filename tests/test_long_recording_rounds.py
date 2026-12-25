"""2-/3-minute recording rounds: batch timing, duration-scaled clip caps, take margin, long plan joining."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'ops'))

from round_batch_timing import batch_timing, take_seconds, DRAIN_S  # noqa: E402
import run_timed_pico_campaign as campaign  # noqa: E402
from trueskate_ai.collection import pico_training_schedule as sched  # noqa: E402

LONG = 'continuous-100s-stock-v1'


@pytest.mark.parametrize('tunnel', [900, 1800])
@pytest.mark.parametrize('minutes', [1, 2, 3])
def test_batch_fits_tunnel_with_drain(minutes, tunnel):
    t = batch_timing(minutes, tunnel)
    assert t['minutes'] * 60 + DRAIN_S <= tunnel
    # the last allowed take starts by the cutoff and ends (pull included) inside the batch
    assert t['cutoff_minutes'] * 60 + take_seconds(minutes) <= t['minutes'] * 60 + 1
    assert t['max_takes'] >= 1


def test_two_minute_batches():
    assert batch_timing(2, 900)['max_takes'] == 2
    assert batch_timing(2, 1800)['max_takes'] == 6
    with pytest.raises(ValueError):
        batch_timing(2, 1200)
    with pytest.raises(ValueError):
        batch_timing(2, 900, remaining_seconds=200)


def test_caps_scale_with_plan_duration():
    assert campaign.scaled_cap(12, sched.CONTINUOUS_PROFILE) == 12
    assert campaign.scaled_cap(12, LONG) == 28
    assert campaign.scaled_cap(20, LONG) == 47
    assert campaign.dense_caps(LONG) == {19, 21, 23, 26, 28}
    assert 28 in campaign.all_dense_caps() and 12 in campaign.all_dense_caps()


def _plan(tmp_path, profile):
    path = tmp_path / f'{profile}.json'
    path.write_text(json.dumps({'timing_profile': profile}))
    return str(path)


def test_recording_cap_and_overlap_follow_profile(tmp_path):
    short, long = (dict(id=p, plan=_plan(tmp_path, p)) for p in (sched.CONTINUOUS_PROFILE, LONG))
    state = dict(clips_per_recording=4, continuous_clips_per_recording=12)
    assert campaign.recording_clip_cap(state, short) == 12
    assert campaign.recording_clip_cap(state, long) == 28
    state['continuous_overlap_selection'] = dict(strides=[60, 30, 15], cap=20, historical_ids=[])
    assert campaign.recording_clip_cap(state, short) == 20
    assert campaign.recording_clip_cap(state, long) == 47
    assert 47 in campaign.overlap_caps(LONG) and 47 not in campaign.overlap_caps(sched.CONTINUOUS_PROFILE)


def test_take_margin_follows_recording_length(tmp_path):
    campaign._TAKE_MARGIN.clear()
    assert campaign.take_margin_s(dict(plan=_plan(tmp_path, sched.CONTINUOUS_PROFILE))) == 65
    assert campaign.take_margin_s(dict(plan=_plan(tmp_path, LONG))) == 125
    assert campaign.take_margin_s(dict(plan=str(tmp_path / 'missing.json'))) == 65


def _original(seed, *, replay=()):
    """A minimal 52 s 50:50 plan: ten single-gesture sequences, alternating origin."""
    gestures, sequences = [], []
    for i in range(10):
        sid = f'seq-{i:02d}'
        onset = 7_000 + i * 3_500
        gestures.append(dict(gesture_id=f'{sid}-00', sequence_id=sid, purpose='training', finger=i % 2,
                             onset_ms=onset, times_ms=[0., 300.], xs=[.4, .5], ys=[.5, .5]))
        origin = 'procedural' if i % 2 == 0 else 'human-derived'
        sequences.append(dict(sequence_id=sid, gesture_ids=[f'{sid}-00'], origin=origin, source_id=f's{i}',
                              source_class='varied_play', source_outcome='varied', source_gesture_indices=[i]))
    plan = dict(seed=seed, split='train', duration_ms=sched.DURATION_MS, gestures=gestures, sequences=sequences,
                requested_mix={'procedural': .5, 'human-derived': .5}, preflight={})
    if replay:
        plan['recursive_replay'] = dict(replaced=[dict(sequence_id=s) for s in replay])
        plan['reviewed_only'] = False
    return (json.dumps(plan).encode(), plan)


def test_long_plan_keeps_every_replay_and_balances_origins(monkeypatch):
    import build_long_recording_plans as build
    monkeypatch.setattr(build, 'verify_plan', lambda plan: [])
    originals = [_original(1), _original(2), _original(3, replay=('seq-07', 'seq-09'))]
    plan = build.long_plan(originals, LONG)
    origins = [s['origin'] for s in plan['sequences']]
    assert len(origins) == 24 and origins.count('procedural') == 12
    kept = {(s['long_source']['seed'], s['long_source']['sequence_id']) for s in plan['sequences']}
    assert {(3, 'seq-07'), (3, 'seq-09')} <= kept
    assert len(plan['recursive_replay']['replaced']) == 2 and plan['reviewed_only'] is False
    onsets = [g['onset_ms'] for g in plan['gestures']]
    assert onsets == sorted(onsets) and 700 < onsets[0] and max(onsets) < 99_300
    assert plan['duration_ms'] == 100_000 and plan['recording_seconds'] == 120
    with pytest.raises(ValueError, match='one split'):
        other = _original(4)
        other[1]['split'] = 'validation'
        build.long_plan(originals[:2] + [other], LONG)


def test_label_worker_reservation_bound_follows_plan(tmp_path):
    import deferred_label_worker as worker
    assert worker.max_reserved_clips(dict(plan=_plan(tmp_path, sched.CONTINUOUS_PROFILE))) == 20
    assert worker.max_reserved_clips(dict(plan=_plan(tmp_path, LONG))) == 47
    assert worker.max_reserved_clips(dict(plan=str(tmp_path / 'missing.json'))) == 20


def test_default_two_minute_profile_leaves_campaign_setup_room():
    duration, _, seconds, count = sched.LONG_CONTINUOUS_PROFILES['continuous-95s-stock-v1']
    # stop 1.5 s early, 4 s reserve: campaign setup measured 13.4-14.1 s must fit with margin
    assert seconds - 1.5 - 4 - duration / 1000 >= 19
    assert count % 2 == 0 and campaign.scaled_cap(20, 'continuous-95s-stock-v1') == 45


THREE = 'continuous-155s-stock-v1'


def test_three_minute_profile_keeps_the_two_minute_setup_allowance(tmp_path):
    duration, intervals, seconds, count = sched.LONG_CONTINUOUS_PROFILES[THREE]
    two = sched.LONG_CONTINUOUS_PROFILES['continuous-95s-stock-v1']
    allowance = lambda d, s: s - 1.5 - 4 - d / 1000
    assert seconds == 180 and allowance(duration, seconds) == allowance(two[0], two[2]) == 19.5
    assert count % 2 == 0 and intervals == ((700, duration - 700),)
    assert campaign.scaled_cap(20, THREE) == 73 and campaign.scaled_cap(12, THREE) == 44
    campaign._TAKE_MARGIN.clear()
    assert campaign.take_margin_s(dict(plan=_plan(tmp_path, THREE))) == 185


def test_three_minute_batches_fit_the_1800_s_tunnel():
    t = batch_timing(3, 1800)
    assert t['max_takes'] == 4 and t['take_seconds'] == 40 + 180 + 17 + 81
    assert batch_timing(2, 1800)['max_takes'] == 6 and batch_timing(3, 900)['max_takes'] == 2


def test_three_minute_plan_joins_four_parents_and_keeps_replays(monkeypatch):
    import build_long_recording_plans as build
    monkeypatch.setattr(build, 'verify_plan', lambda plan: [])
    assert build.parents_needed(THREE) == 4 and build.TAGS[THREE] == '3m155'
    originals = [_original(1), _original(2), _original(3, replay=('seq-01',)), _original(4, replay=('seq-03',))]
    plan = build.long_plan(originals, THREE)
    origins = [s['origin'] for s in plan['sequences']]
    assert len(origins) == 38 and origins.count('human-derived') == 19
    kept = {(s['long_source']['seed'], s['long_source']['sequence_id']) for s in plan['sequences']}
    assert {(3, 'seq-01'), (4, 'seq-03')} <= kept
    assert plan['duration_ms'] == 155_000 and plan['recording_seconds'] == 180
    assert max(g['onset_ms'] for g in plan['gestures']) < 154_300


def test_post_stop_status_read_tolerates_one_late_reply():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'ops' / 'xr2_touch_timeline'))
    import run_helper_pilot as pilot
    calls = []
    def late_once(url, payload=None, timeout=0):
        calls.append((url, timeout))
        assert payload is None and 0 < timeout <= 4.
        if len(calls) == 1:
            raise TimeoutError('timed out')
        return dict(value=dict(bundleId='helper'))
    assert pilot.status_read('http://phone:8100', '/wda/activeAppInfo', request=late_once) == dict(bundleId='helper')
    assert [u for u, _ in calls] == ['http://phone:8100/wda/activeAppInfo'] * 2
    calls.clear()
    def always_late(url, payload=None, timeout=0):
        calls.append(timeout)
        raise TimeoutError('timed out')
    with pytest.raises(TimeoutError):
        pilot.status_read('p', '/wda/video', request=always_late)
    assert len(calls) == 2
    def refused(url, payload=None, timeout=0):
        raise ConnectionRefusedError()
    with pytest.raises(ConnectionRefusedError):
        pilot.status_read('p', '/status', request=refused)


def test_long_plan_drops_a_sequence_with_a_short_same_finger_gap(monkeypatch):
    import build_long_recording_plans as build
    monkeypatch.setattr(build, 'verify_plan', lambda plan: [])
    raw, bad = _original(3, replay=('seq-07',))
    seq = next(s for s in bad['sequences'] if s['sequence_id'] == 'seq-07')
    first = next(g for g in bad['gestures'] if g['sequence_id'] == 'seq-07')
    bad['gestures'].append(dict(first, gesture_id='seq-07-01', onset_ms=first['onset_ms'] + 310))   # 10 ms lift
    seq['gesture_ids'].append('seq-07-01')
    originals = [_original(1), _original(2), (json.dumps(bad).encode(), bad), _original(4)]
    dropped = []
    plan = build.long_plan(originals, LONG, dropped)
    assert dropped == [dict(seed=3, sequence_id='seq-07', origin='human-derived')]
    assert (3, 'seq-07') not in {(s['long_source']['seed'], s['long_source']['sequence_id']) for s in plan['sequences']}
    assert 'recursive_replay' not in plan or not plan['recursive_replay']['replaced']
    sched.check_same_finger_gaps(plan['gestures'])


def test_round4_all_procedural_plan_passes_real_physical_preflight():
    import build_long_recording_plans as builder
    parents = []
    for seed in range(81000, 81010):
        plan = sched.make_schedule(seed, "train", [], human_percent=0, contact_profile="two-active",
                                   reviewed_only=True, spin_jitter=True)
        parents.append((builder._encoded(plan), plan))
    _, physical = builder.physical(parents, "continuous-155s-stock-v1")
    assert physical["requested_mix"] == {"procedural":1, "human-derived":0}
    assert len(physical["sequences"]) == 38
    assert all(seq["origin"] == "procedural" for seq in physical["sequences"])
    assert physical["realized_human_sources"] == []


def test_replay_alignment_preserves_vertices_and_rejects_impossible_paths():
    group = [dict(onset_ms=200, finger=0, times_ms=[0,4,30], xs=[.4,.41,.42], ys=[.6]*3)]
    with pytest.raises(ValueError, match="vertices collide"):
        sched.preflight(group, 300, report_step_us=5000)
    for placement in (0, 4068, 125820):
        shift = sched.replay_shift_5ms(group, placement)
        assert shift % 2 == 0 and abs(shift - placement) <= 24
        moved = sched.shifted(group, shift)
        assert moved == [dict(group[0], onset_ms=200+shift)]
        sched.preflight(moved, 300+shift, report_step_us=5000)
    group[0].update(times_ms=[0,2,4,30], xs=[.4,.41,.42,.43], ys=[.6]*4)
    with pytest.raises(ValueError, match="complete replay cannot run"):
        sched.replay_shift_5ms(group, 0)
