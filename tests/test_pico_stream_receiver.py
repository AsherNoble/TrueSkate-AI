"""Real Python packets → C++ receiver/queue/USB → Python causal history."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from trueskate_ai.control.pico_protocol import Command, Knot, Type, decode, encode
from trueskate_ai.policy.execution_trace import Completion, Fault, NEUTRAL, ReceiptLedger, Submission
from trueskate_ai.policy.pico_adapter import SessionTiming, prepare_plan
from test_execution_trace import calibration, observation

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def bridge(tmp_path_factory):
    compiler = shutil.which('c++')
    assert compiler, 'C++17 compiler required'
    target = tmp_path_factory.mktemp('pico-receiver')/'bridge'
    result = subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-pedantic',
                             '-I', str(ROOT), str(ROOT/'tests/fixtures/pico_stream_receiver.cpp'),
                             '-o', str(target)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    def run(operations):
        result = subprocess.run([str(target)], input='\n'.join(operations)+'\n',
                                capture_output=True, text=True, timeout=5)
        assert result.returncode == 0, result.stderr
        return [json.loads(line) for line in result.stdout.splitlines()]
    return run


def feed(command, now, budget=512, drain=True):
    packet = encode(command) if isinstance(command, Command) else command
    return f'feed{"" if drain else "_no_drain"} {now} {budget} {packet.hex()}'


def plan_command(seq=2, revision=2, source=1_001_000, tick=11, mask=1):
    return Command(Type.REPLACE, 1, seq, source_us=source, start_tick=tick,
                   expected_revision=revision, knots=(Knot(mask, (3000, 5000, 0, 0, 0, 0)),)*12)


def reserve(seq=1, revision=1, tick=11):
    return Command(Type.RESERVE, 1, seq, expected_revision=revision, frozen_tick=tick)


def replies(rows):
    return [decode(bytes.fromhex(row['hex'])[:-1]) for row in rows if row['type']=='reply']


def states(rows):
    return [row for row in rows if row['type']=='state']


def test_recorded_debug_paused_clock_rejects_future_source_without_weakening_guards(bridge):
    now, origin, source = 2_319_228_185, 2_319_178_722, 2_319_232_268
    replacement = Command(Type.REPLACE, 1, 2, source_us=source, start_tick=10,
                          expected_revision=2, knots=(Knot(0, (0,)*6),)*12)
    prefix = [f'begin 1 {origin} {now}', feed(reserve(tick=10), now)]
    stopped = bridge(prefix + [feed(replacement, now)])
    assert replies(stopped)[-1].flags == 1 and states(stopped)[-1]['queued'] == 0
    assert not any(r['type'] == 'report' for r in stopped)
    running = bridge(prefix + [feed(replacement, source+1000)])
    assert replies(running)[-1].flags == 0 and states(running)[-1]['queued'] == 12


def test_policy_packet_to_native_reports_to_host_history(bridge):
    cal = calibration()
    plan = prepare_plan(observation(), [(1, .3, .5, 0, 0, 0, 0)]*12, NEUTRAL, cal,
                        started_ns=1_001_000_000, finished_ns=1_036_000_000,
                        session=1, seq=2, expected_revision=2,
                        session_timing=SessionTiming(1, observation().policy_epoch_ns, cal, source_offset_bounds_us=(0,0)), max_callback_age_us=10_000)
    rows = bridge([f'begin 1 {plan.timeline_origin_board_us} 1000000',
                   feed(reserve(), 1_000_000), feed(plan.command, 1_036_000),
                   'service 1104000', 'service 1106000',
                   feed(Command(Type.CANCEL, 1, 3), 1_107_000), 'service 1108000',
                   feed(plan.command, 1_109_000), 'service 1110000'])
    reports = [r for r in rows if r['type']=='report']
    assert [r['board_us'] for r in reports] == [1_104_000, 1_106_000, 1_108_000]
    assert [bytes.fromhex(r['hex'])[0] for r in reports] == [3, 3, 2]
    assert [r.kind for r in replies(rows)[:3]] == [Type.ACK]*3
    assert replies(rows)[-1].credit == 0 and not states(rows)[-1]['armed']
    ledger = ReceiptLedger(1)
    for row in rows:
        if row['type'] != 'event' or row['kind'] not in ('submitted', 'completed', 'fault'):
            continue
        # Fixed test telemetry delay; received time stays distinct from board time.
        received = (row['observed_at_board_us']+10_000)*1000
        if row['kind']=='submitted':
            item = Submission(1, row['token'], row['board_us'], row['contacts'])
        elif row['kind']=='fault':
            item = Fault(1, row['board_us'], str(row['fault']))
        else:
            assert row['callback_time_known']
            item = Completion(1, row['token'], row['board_us'], True)
        ledger.append(item, received_at_host_ns=received)
    down = ledger.history_at(1_185_000_000, cal, known_at_host_ns=1_200_000_000, stage='completed')
    lifted = ledger.history_at(1_190_000_000, cal, known_at_host_ns=1_200_000_000, stage='completed')
    assert down.state is None and lifted.state is None
    # A confirmed USB lift does not repair context invalidated by cancellation.
    assert down.context_generation > 0 and lifted.context_generation > 0


def test_packet_fragmentation_budget_and_no_partial_admission(bridge):
    wire = encode(reserve())
    operations = ['begin 1 920000 1000000']
    operations += [feed(wire[i:i+1], 1_000_000, budget=1) for i in range(len(wire))]
    rows = bridge(operations)
    assert len(replies(rows)) == 1 and replies(rows)[0].queue_revision == 2
    assert all(r['used']==1 for r in rows if r['type']=='feed')
    assert all(s['revision']==1 for s in states(rows)[1:-1])
    limited = bridge(['begin 1 920000 1000000', feed(wire, 1_000_000, budget=7)])
    assert [r['used'] for r in limited if r['type']=='feed'] == [7]
    assert not replies(limited)


def test_revision_rejection_duplicate_ack_and_divergent_duplicate(bridge):
    initial = plan_command()
    rows = bridge(['begin 1 920000 1000000', feed(reserve(), 1_000_000),
                   feed(initial, 1_036_000), feed(initial, 1_040_000),
                   feed(plan_command(seq=3, revision=2), 1_041_000)])
    ack = replies(rows)
    assert ack[1] == ack[2] and ack[-1].kind == Type.STATUS
    assert states(rows)[-1]['queued'] == 12 and states(rows)[-1]['revision'] == 3
    assert states(rows)[-1]['source_us'] == 1_001_000
    divergent = bridge(['begin 1 920000 1000000', feed(reserve(), 1_000_000),
                        feed(initial, 1_036_000), feed(plan_command(mask=0), 1_040_000)])
    assert not states(divergent)[-1]['armed']


def test_source_freshness_late_plan_and_no_ack_noise_lease_refresh(bridge):
    rows = bridge(['begin 1 920000 1000000', feed(reserve(), 1_000_000),
                   feed(plan_command(source=900_000), 1_036_000)])
    assert replies(rows)[-1].kind == Type.STATUS and states(rows)[-1]['queued']==0
    late = bridge(['begin 1 840000 1000000', feed(reserve(), 1_000_000),
                   feed(plan_command(), 1_036_000)])
    assert replies(late)[-1].kind == Type.STATUS and not [r for r in late if r['type']=='report']
    expired = bridge(['begin 1 920000 1000000', feed(reserve(), 1_000_000),
                      feed(plan_command(), 1_036_000), feed(plan_command(), 1_151_000)])
    assert not states(expired)[-1]['armed'] and replies(expired)[-1].credit == 0


def test_bad_crc_pipeline_violation_and_unsupported_direction_disarm(bridge):
    bad = bytearray(encode(plan_command())); bad[5] ^= 1
    rows = bridge(['begin 1 920000 1000000', feed(bad, 1_000_000)])
    assert not states(rows)[-1]['armed']
    pipelined = bridge(['begin 1 920000 1000000', feed(reserve(), 1_000_000, drain=False),
                        feed(plan_command(), 1_036_000)])
    assert not states(pipelined)[-1]['armed']
    wrong = bridge(['begin 1 920000 1000000', feed(Command(Type.ACK,1,1),1_000_000)])
    assert not states(wrong)[-1]['armed']


def test_busy_deadline_and_cancel_with_in_flight_down_never_resurrect(bridge):
    rows = bridge(['begin 1 920000 1000000', feed(reserve(),1_000_000),
                   feed(plan_command(),1_036_000), 'busy 1', 'service 1104000',
                   'service 1106000', 'busy 0', 'service 1108000'])
    assert not [r for r in rows if r['type']=='report'] and not states(rows)[-1]['armed']
    pending = bridge(['begin 1 920000 1000000', feed(reserve(),1_000_000),
                      feed(plan_command(),1_036_000), 'delayed 1', 'service 1104000',
                      feed(Command(Type.CANCEL,1,3),1_105_000), 'service 1106000',
                      'complete 1 1107000 1', 'delayed 0', 'service 1108000'])
    assert [bytes.fromhex(r['hex'])[0] for r in pending if r['type']=='report'] == [3,2]


def test_lost_delimiter_oversize_and_old_session_cannot_rearm(bridge):
    rows = bridge(['begin 1 920000 1000000', feed(b'\x01'*300,1_000_000),
                   feed(b'\x00',1_000_000)])
    assert not states(rows)[-1]['armed']
    old = bridge(['begin 2 920000 1000000', feed(Command(Type.CANCEL,1,1),1_000_000)])
    assert states(old)[-1]['armed'] and not replies(old)


def test_source_timestamp_wrap_and_actual_exclusive_frontier(bridge):
    base = 0xffff0000
    src = base + 40_000
    origin = base - 80_000
    rows = bridge([f'begin 1 {origin} {base}', feed(reserve(),base),
                   feed(plan_command(source=src & 0xffffffff),base+70_000)])
    assert replies(rows)[-1].kind == Type.ACK
    assert states(rows)[-1]['source_us'] == src
    # With no explicit future reservation, submission advances the true frozen
    # boundary. Rejection status must not advertise the old cached frontier.
    direct = bridge(['begin 1 920000 1000000',
                     feed(plan_command(seq=1, revision=1),1_036_000), 'service 1104000',
                     feed(plan_command(seq=2, revision=1),1_105_000)])
    assert replies(direct)[-1].committed_until == 12
