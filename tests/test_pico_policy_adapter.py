from dataclasses import replace

import pytest

from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.control.pico_protocol import decode, encode
from trueskate_ai.policy.execution_trace import HistoryEstimate, NEUTRAL
from trueskate_ai.policy.pico_adapter import LatePlan, SessionTiming, policy_knots, policy_state, prepare_plan
from test_execution_trace import calibration, observation


def prepare(rows, obs=None, cal=None, **extra):
    args = dict(started_ns=1_001_000_000, finished_ns=1_036_000_000,
                session=1, seq=2, expected_revision=2, max_callback_age_us=10_000)
    chosen_cal = cal or calibration()
    args['session_timing'] = extra.get('session_timing') or SessionTiming(1, observation().policy_epoch_ns, chosen_cal,
        source_offset_bounds_us=(chosen_cal.board_minus_host_us,)*2)
    args.update(extra)
    return prepare_plan(obs or observation(), rows, NEUTRAL, chosen_cal, **args)


def test_prepared_plan_preserves_twelve_new_knots_and_explicit_board_grid():
    plan = prepare([(1, .3, .5, 1, .6, .7, 1)]*12)
    assert plan.command.start_tick == 11 and len(plan.command.knots) == 12
    assert plan.board_slots_us[0] == 1_104_000 and plan.board_slots_us[-1] == 1_288_000
    assert all(t % 2000 == 0 for t in plan.board_slots_us)
    assert plan.command.source_us == 1_001_000
    assert decode(encode(plan.command)[:-1]) == plan.command
    knot = plan.command.knots[0]
    assert knot.mask == 7 and knot.coords[:4] == (3000, 5000, 6000, 7000)
    assert knot.coords[4:] == tuple(round(v*10000) for v in SPIN_POINT)


def test_late_full_plan_is_rejected_not_trimmed_or_shifted():
    with pytest.raises(LatePlan) as caught:
        prepare([(1, .3, .5, 0, 0, 0, 0)]*12, cal=calibration(delay=160_000))
    assert caught.value.timing.first_board_slot_us == 1_024_000
    assert caught.value.timing.deadline_slack_ns < 0


def test_entire_suffix_must_fit_calibration_validity_not_only_first_state():
    with pytest.raises(ValueError, match='expired'):
        prepare([(1, .3, .5, 0, 0, 0, 0)]*12,
                cal=replace(calibration(), valid_until_host_ns=1_200_000_000))


def test_same_session_grid_origin_for_successive_policy_ticks():
    first = prepare([(0, 0, 0, 0, 0, 0, 0)]*12)
    next_obs = replace(observation(), source_index=3, source_arrival_ns=1_045_000_000,
                       policy_index=3, policy_tick_ns=1_050_000_000, consumed_at_ns=1_051_000_000)
    second = prepare([(0, 0, 0, 0, 0, 0, 0)]*12, obs=next_obs,
                     started_ns=1_051_000_000, finished_ns=1_086_000_000, seq=3)
    assert second.timeline_origin_board_us == first.timeline_origin_board_us
    assert second.command.start_tick == first.command.start_tick+3
    assert second.board_slots_us[:9] == first.board_slots_us[3:]


def test_duplicate_or_stale_source_metadata_is_not_disguised_as_a_new_image():
    obs = replace(observation(), consumed_at_ns=1_020_000_000)
    with pytest.raises(ValueError, match='too old'):
        prepare([(0, 0, 0, 0, 0, 0, 0)], obs=obs, started_ns=1_021_000_000)


def test_freshly_consumed_frame_cannot_age_in_queue_then_renew_from_new_start():
    with pytest.raises(ValueError, match='too old'):
        prepare([(0, 0, 0, 0, 0, 0, 0)], cal=calibration(delay=0),
                started_ns=1_100_000_000, finished_ns=1_101_000_000)


@pytest.mark.parametrize('row', [(1, float('nan'), .5, 0, 0, 0, 0),
                               (1, 1.1, .5, 0, 0, 0, 0),
                               (.5, .5, .5, 0, 0, 0, 0),
                               (1, .1, .1, 0, 0, 0, 0)])
def test_invalid_or_unsafe_policy_outputs_not_clipped_or_admitted(row):
    with pytest.raises(ValueError):
        policy_knots([row], NEUTRAL)


def test_new_plan_validates_path_from_retained_predecessor_not_replaced_forecast():
    predecessor = ((True, 500, 5000),) + NEUTRAL[1:]
    # Both endpoints usable, but this crosses the missing upper-left corner.
    with pytest.raises(ValueError, match='usable'):
        policy_knots([(1, .2, .2, 0, 0, 0, 0)], predecessor)
    assert policy_knots([(1, .2, .6, 0, 0, 0, 0)], predecessor)


def test_lifts_and_overlapping_fingers_are_not_shortened_to_fit():
    rows = [(1, .3, .5, 0, 0, 0, 0), (1, .4, .6, 1, .6, .5, 1),
            (0, 0, 0, 1, .7, .5, 0), (0, 0, 0, 0, 0, 0, 0)]
    assert [k.mask for k in policy_knots(rows, NEUTRAL)] == [1, 7, 2, 0]
    with pytest.raises(ValueError, match='twelve'):
        policy_knots(rows*4, NEUTRAL)


def test_model_history_requires_receipts_and_keeps_original_seven_columns():
    unknown = HistoryEstimate(None, (), 'submitted_proxy_estimate', 'unknown', 1)
    with pytest.raises(ValueError, match='fresh'):
        policy_state(unknown)
    known = replace(unknown, state=((True, 3000, 5000), (False, 0, 0), (True, 1000, 4000)))
    assert policy_state(known) == (1., .3, .5, 0., 0., 0., 1.)


def timed_case(epoch_ns, index, *, delay_us=80_000):
    tick = epoch_ns + index * 1_000_000_000 // 60
    obs = replace(observation(), policy_index=index, policy_tick_ns=tick,
                  source_arrival_ns=tick-5_000_000, consumed_at_ns=tick+1_000_000)
    cal = calibration(delay=delay_us)
    context = SessionTiming(1, epoch_ns, cal, source_offset_bounds_us=(cal.board_minus_host_us,)*2)
    return obs, cal, context, dict(started_ns=tick+1_000_000, finished_ns=tick+36_000_000)


def test_rounding_regression_uses_receiver_slot_without_a_two_ms_shift():
    obs, cal, context, times = timed_case(1_001_334_000, 2)
    plan = prepare([(0, 0, 0, 0, 0, 0, 0)]*12, obs=obs, cal=cal,
                   session_timing=context, **times)
    assert plan.timing.first_board_slot_us == plan.board_slots_us[0] == 1_138_000
    assert plan.timing.quantization_ns == -666
    # Completion between the old rounded slot and the real slot is genuinely late.
    with pytest.raises(LatePlan):
        prepare([(0, 0, 0, 0, 0, 0, 0)]*12, obs=obs, cal=cal,
                session_timing=context, started_ns=times['started_ns'], finished_ns=1_139_000_000)


@pytest.mark.parametrize('drift', ['epoch_ns', 'epoch_us', 'session', 'offset', 'delay', 'version', 'validity'])
def test_one_session_cannot_silently_change_epoch_or_calibration(drift):
    obs, cal, context, times = timed_case(1_000_000_000, 3)
    if drift.startswith('epoch'):
        obs = replace(obs, policy_tick_ns=obs.policy_tick_ns+(1 if drift=='epoch_ns' else 1000))
    elif drift == 'offset':cal = replace(cal, board_minus_host_us=1)
    elif drift == 'delay':cal = replace(cal, delay_us=80_001)
    elif drift == 'version':cal = replace(cal, version='different')
    elif drift == 'validity':cal = replace(cal, valid_until_host_ns=9_000_000_000)
    with pytest.raises(ValueError, match='fresh session'):
        prepare([(0, 0, 0, 0, 0, 0, 0)]*12, obs=obs, cal=cal,
                session_timing=context, session=2 if drift=='session' else 1, **times)


def test_source_lease_is_separate_from_first_slot_deadline():
    rows = [(0, 0, 0, 0, 0, 0, 0)]*12
    # Still before the first slot, but too old for the receiver's75ms source lease.
    with pytest.raises(ValueError, match='source expires'):
        prepare(rows, cal=calibration(delay=0), finished_ns=1_101_000_000)
    assert prepare(rows, cal=calibration(delay=0), finished_ns=1_076_000_000)
    with pytest.raises(ValueError, match='source expires'):
        prepare(rows, cal=calibration(delay=0), finished_ns=1_076_000_000, ingress_guard_us=1)


def test_all_suffix_slots_match_compiled_receiver_across_grid_phases(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path/'slot-mapping'
    subprocess.run([shutil.which('c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror', '-pedantic',
        '-I', str(root), str(root/'tests/fixtures/pico_slot_mapping.cpp'), '-o', str(binary)],
        check=True, capture_output=True, text=True)
    operations, expected = [], []
    rows = [(0, 0, 0, 0, 0, 0, 0)]*12
    # Every integer-us phase in the2ms grid, sub-us epochs and all index residues.
    for phase_us in range(2000):
        for residual_ns in (0, 333, 999):
            for index in (0, 1, 2, 5, 8):
                obs, cal, context, times = timed_case(1_000_000_000+1000*phase_us+residual_ns, index)
                plan = prepare(rows, obs=obs, cal=cal, session_timing=context, **times)
                assert plan.timing.first_board_slot_us == plan.board_slots_us[0]
                operations.append(f'{plan.timeline_origin_board_us} {plan.command.start_tick}')
                expected.append(plan.board_slots_us)
    result = subprocess.run([str(binary)], input='\n'.join(operations)+'\n',
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    actual = [tuple(map(int, line.split())) for line in result.stdout.splitlines()]
    assert actual == expected  #30,000 plans,360,000 actual receiver slots


def test_uncertain_effect_calibration_does_not_supply_a_source_clock_interval():
    cal = calibration(offset=1000, uncertainty=1000)
    with pytest.raises(TypeError, match='source_offset_bounds_us'):
        SessionTiming(1, 1_000_000_000, cal)
    context = SessionTiming(1, 1_000_000_000, cal, source_offset_bounds_us=(0,2000))
    # True clock may be at0: the nominal+1000us point would date a fast
    # decision900us into the receiver future. Lower-bound stamping does not.
    plan = prepare([(0,0,0,0,0,0,0)]*12, cal=cal, session_timing=context,
                   finished_ns=1_001_100_000)
    assert plan.command.source_us == 1_001_000
    assert plan.command.source_us <= 1_001_100
    # True clock may instead be at2000: lease age includes full interval width.
    with pytest.raises(ValueError, match='source expires'):
        prepare([(0,0,0,0,0,0,0)]*12, cal=cal, session_timing=context,
                finished_ns=1_075_000_000)


def test_capture_delay_uncertainty_is_separate_from_exact_synthetic_clock():
    cal = calibration(uncertainty=5000)
    context = SessionTiming(1, 1_000_000_000, cal, source_offset_bounds_us=(0,0))
    plan = prepare([(0,0,0,0,0,0,0)]*12, cal=cal, session_timing=context)
    assert plan.command.source_us==1_001_000


@pytest.mark.parametrize('bounds', [(2,1), (True,2), (1,), [-1,1], (1,2)])
def test_source_offset_bounds_are_explicit_ordered_and_consistent(bounds):
    with pytest.raises(ValueError, match='source clock bounds'):
        SessionTiming(1, 1_000_000_000, calibration(), source_offset_bounds_us=bounds)
