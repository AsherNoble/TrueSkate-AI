"""A video timing point must not date decision source time in the board future."""
from dataclasses import replace

from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.policy.execution_trace import Calibration, NEUTRAL, Observation
from trueskate_ai.policy.pico_adapter import SessionTiming, prepare_plan
from test_pico_transport import feed, handshake, packets, runtime


def test_interval_source_stamp_is_accepted_where_nominal_point_is_rejected(runtime):
    # Synthetic true board offset0; allowed profile interval[0,2000], nominal1000.
    cal = Calibration('SYNTHETIC-source-clock', 'fixture-1', 80_000, 1000, 1000,
                      0, 10_000_000_000)
    obs = Observation('synthetic-source', 0, 1_009_000_000, 0, 1_010_000_000, 1_010_000_000)
    context = SessionTiming(12345, obs.policy_epoch_ns, cal, source_offset_bounds_us=(0,2000))
    prepared = prepare_plan(obs, [(0,0,0,0,0,0,0)]*12, NEUTRAL, cal,
        started_ns=1_010_000_000, finished_ns=1_010_100_000, session=12345,
        seq=1, expected_revision=1, session_timing=context, max_callback_age_us=10_000)
    setup = handshake(origin_us=context.origin_board_us)
    current = runtime(setup+[feed(prepared.command, 1_010_100)])
    assert current[-1].split()[1:] == ['1','0','12']
    assert packets(current)[-1].kind == motion.Type.ACK
    future = replace(prepared.command, source_us=1_011_000)
    rejected = runtime(setup+[feed(future, 1_010_100)])
    assert rejected[-1].split()[1:] == ['1','0','0']
    reply = packets(rejected)[-1]
    assert reply.kind == motion.Type.STATUS and reply.flags&1
