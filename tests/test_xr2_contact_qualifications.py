from itertools import permutations
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'ops'))
from xr2_timed_paths import contact_order, reviewed_motion
from xr2_timed_paths.analyze import expected
from xr2_timed_paths.export_game_labels import connected, path_speed
from xr2_timed_paths.score_contact_order import trials


def test_order_changes_keep_geometry_constant_and_group_contacts_correctly():
    plan = contact_order.build()
    gestures = plan['gestures']
    groups = connected([(g['finger'], g['onset_ms'], g['onset_ms']+g['times_ms'][-1]) for g in gestures])
    assert len(gestures) == 30 and len(groups) == 12 and plan['seconds'] == 25
    assert [tuple(gestures[i]['finger'] for i in group) for group in groups] == [
        *permutations(range(3), 2), *permutations(range(3))]
    for group in groups:
        moves = [gestures[i] for i in group]
        starts = [g['onset_ms'] for g in moves]
        ends = [g['onset_ms']+g['times_ms'][-1] for g in moves]
        assert all(b-a == 160 for a, b in zip(starts, starts[1:]))
        assert min(ends)-max(starts) >= 400
        assert ends == sorted(ends, reverse=True)
        for g in moves:
            assert set(zip(g['xs'], g['ys'])) == {contact_order.POINTS[g['finger']]}


def test_motion_probe_replays_reviewed_peaks_at_the_original_grid_phase():
    plan = reviewed_motion.build()
    actual = expected(plan, dict(path_mode='timed', gesture_origin_board_us=100942))
    speed = {g['condition']: path_speed(c['path']) for g, c in zip(plan['gestures'], actual, strict=True)}
    assert speed['reviewed-train-044-seq-07-00'] == pytest.approx(6.71751, abs=.00001)
    assert speed['reviewed-train-044-seq-01-00'] == pytest.approx(8.05621, abs=.00001)
    for f in range(2):
        assert 0 < speed[f'solo-{f}-300ms'] < 6 < 8.1 < speed[f'solo-{f}-30ms']
    assert speed['board-pair-index'] > 0 and speed['board-pair-middle'] > 0 and speed['solo-spin'] == 0


def test_classify_cancelled_missing_and_complete_in_one_capture():
    clock = SimpleNamespace(covers=lambda d: True, bounds=lambda d: (d, d))
    actual, events = [], []
    for group, cancelled in enumerate((True, False)):
        for ordinal, (x, y) in enumerate(contact_order.POINTS):
            start = 1 + 2*group + .16*ordinal
            end = 1.9 + 2*group - .09*ordinal
            pos = (round(x*10000), round(y*10000))
            point = (round(start*1e6), round(start*1e6), *pos)
            lift = (round(end*1e6), round(end*1e6), *pos)
            actual.append(dict(finger=ordinal, gesture={'gesture_id':len(actual)+1}, path=[point], lift=lift))
            if cancelled and ordinal == 2:
                continue
            row = dict(kind='touch', touch_type=0, contact_id=10*group+ordinal, callback_id=0, x=x, y=y)
            events.append(dict(row, phase='began', sample_uptime_s=start+.001))
            at = 1.321 if cancelled else end
            events.append(dict(row, phase='cancelled' if cancelled else 'ended', sample_uptime_s=at, callback_uptime_s=at+.012))
    score = trials(actual, events, clock, clock)
    a, b = score['trials']
    assert [r['status'] for r in a['contacts']] == ['cancelled', 'cancelled', 'absent']
    assert a['contacts'][0]['last_sample_minus_final_usb_down_ms'] == pytest.approx([1, 1])
    assert a['contacts'][0]['cancel_callback_minus_final_usb_down_ms'] == pytest.approx([13, 13])
    assert not a['complete_ordered_overlap'] and a['usb_overlap_ms'] == 400
    assert b['complete_ordered_overlap'] and b['phone_overlap_ms'] == pytest.approx(399)
    assert score['unassigned_phone_ids'] == []


def test_all_receiver_measurements_constrain_each_tested_layout():
    from xr2_timed_paths.export_game_labels import combine_profiles

    fast = dict(ok=True, position_error=.0005, time_us=[-30, 70], max_speed={'0':10.})
    wider = dict(ok=True, position_error=.0007, time_us=[-40, 60], max_speed={'0':4.})
    missing_sample = dict(wider, ok=False)
    merged = combine_profiles([{(0,):fast, (0,1):wider}, {(0,):wider, (0,1):missing_sample}])
    assert merged[(0,)] == dict(ok=True, position_error=.0007, time_us=[-40, 70], max_speed={'0':10.})
    assert not merged[(0,1)]['ok']
