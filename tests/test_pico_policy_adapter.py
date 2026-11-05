from dataclasses import replace

import pytest

from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.control.pico_protocol import decode, encode
from trueskate_ai.model2.execution_trace import HistoryEstimate, NEUTRAL
from trueskate_ai.model2.pico_adapter import LatePlan, policy_knots, policy_state, prepare_plan
from test_execution_trace import calibration, observation


def prepare(rows, obs=None, cal=None, **extra):
    args = dict(started_ns=1_001_000_000, finished_ns=1_036_000_000,
                session=1, seq=2, expected_revision=2, max_callback_age_us=10_000)
    args.update(extra)
    return prepare_plan(obs or observation(), rows, NEUTRAL, cal or calibration(), **args)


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
