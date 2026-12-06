"""Synthetic policy-shaped decisions through actual C++ Runtime/profile/receipts.

No checkpoint, holdout, serial port, phone, hardware timing or learned-policy claim.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

from trueskate_ai.control import pico_link_protocol as link
from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.control.pico_transport import HostSession
from trueskate_ai.policy.execution_trace import Calibration, Fault, NEUTRAL, Observation, freeze_state
from trueskate_ai.policy.pico_adapter import SessionTiming, policy_state, prepare_plan

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def policy_loop_binary(tmp_path_factory):
    binary = tmp_path_factory.mktemp('pico-policy-loop')/'runtime'
    build = subprocess.run([shutil.which('c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
        '-pedantic', '-I', str(ROOT/'tests/fixtures/pico_usb_stubs'), '-I', str(ROOT),
        str(ROOT/'tests/fixtures/pico_policy_loop.cpp'), '-o', str(binary)],
        capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    return binary


class NativeLoop:
    def __init__(self, binary, *, uncertainty_us=100, delay_us=80_000):
        self.process = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, bufsize=1)
        self.host = HostSession(nonce=99)
        self.cal = Calibration('SYNTHETIC-profile-loop', 'fixture-1', delay_us, 0, uncertainty_us,
                               0, 10_000_000_000)
        self.board_us = 1_000_000
        self.seq = 0
        self.raw_events = []
        self.replies = []
        self.mirror = {}  # ACK-confirmed future only; never supplied as actual own-history.
        self.operation('service', self.board_us)
        self.send(self.host.hello(), 1_000_100)
        assert self.host.phase == 'neutral'
        # Independent exact synthetic clock ground truth, not an RTT midpoint.
        self.context = SessionTiming(self.host.session, 1_000_000_000, self.cal,
                                     source_offset_bounds_us=(0,0))
        self.send(self.host.arm(origin_board_us=self.context.origin_board_us, now_host_us=1_000_500), 1_000_600)
        self.operation('service', 1_000_800)
        assert self.host.armed

    def close(self):
        self.process.stdin.close()
        assert self.process.wait(timeout=5) == 0, self.process.stderr.read()

    def operation(self, name, at, data=''):
        assert at >= self.board_us
        self.board_us = at
        self.process.stdin.write(f'{name} {at} {data}\n');self.process.stdin.flush()
        replies = []
        while True:
            row = self.process.stdout.readline().strip()
            assert row, self.process.stderr.read()
            if row.startswith('state '):
                self.native_state = tuple(map(int, row.split()[1:]));break
            assert row.startswith('wire ')
            packet = bytes.fromhex(row.split()[1])[:-1]
            response = self.consume(packet, at)
            try:
                message = link.decode(packet)
            except ValueError:
                replies.append(motion.decode(packet))
            else:
                if message.kind == link.Type.EVENT:self.raw_events.append(message.event)
            if response is not None:
                # Complete this operation before its protocol-generated PING.
                self.auto_response = response
        self.replies.extend(replies)
        if getattr(self, 'auto_response', None) is not None:
            response = self.auto_response;self.auto_response = None
            self.send(response, at+100)
        return replies

    def consume(self, packet, at):
        return self.host.receive(packet, received_at_host_us=at)

    def send(self, packet, at):
        return self.operation('feed', at, packet.hex())

    def advance(self, at):
        for now in range((self.board_us//2000+1)*2000, at+1, 2000):
            self.operation('service', now)

    def command(self, kind, at, **kwargs):
        self.seq += 1
        command = motion.Command(kind, self.host.session, self.seq, **kwargs)
        replies = self.send(self.host.command(command), at)
        assert len(replies) == 1
        return command, replies[0]

    def reserve(self, tick, at):
        return self.command(motion.Type.RESERVE, at, frozen_tick=tick,
                            expected_revision=self.host.revision)[1]

    def install(self, command, reply):
        assert reply.kind == motion.Type.ACK and not reply.flags & 1
        self.mirror = {tick: state for tick, state in self.mirror.items() if tick < command.start_tick}
        for index, knot in enumerate(command.knots):
            self.mirror[command.start_tick+index] = freeze_state(tuple(
                (bool(knot.mask & (1 << finger)), *knot.coords[2*finger:2*finger+2])
                for finger in range(3)))

    def future_at(self, tick):
        earlier = [index for index in self.mirror if index <= tick]
        return self.mirror[max(earlier)] if earlier else NEUTRAL

    def neutral_seed(self, at):
        self.advance(at)
        tick = ((at-self.context.origin_board_us+100_000)*60+999_999)//1_000_000
        reply = self.reserve(tick, at)
        assert reply.kind == motion.Type.ACK and reply.committed_until == tick
        command, reply = self.command(motion.Type.REPLACE, at,
            source_us=at, start_tick=tick, expected_revision=self.host.revision,
            knots=(motion.Knot(0,(0,)*6),)*12)
        self.install(command, reply)

    def observation(self, index):
        tick = self.context.policy_epoch_ns+index*1_000_000_000//60
        return Observation('synthetic-loop', index, tick-1_000_000, index, tick, tick+1_000_000)

    def prepare(self, obs, rows, *, predecessor=None, finished_ns=None):
        return prepare_plan(obs, rows, self.future_at(obs.policy_index+10) if predecessor is None else predecessor,
            self.cal, started_ns=obs.consumed_at_ns,
            finished_ns=finished_ns or obs.policy_tick_ns+36_000_000,
            session=self.host.session, seq=self.seq+1, expected_revision=self.host.revision,
            session_timing=self.context, max_callback_age_us=10_000)

    def send_plan(self, prepared):
        self.advance(prepared.timing.finished_ns//1000)
        self.seq += 1;assert prepared.command.seq == self.seq
        replies = self.send(self.host.command(prepared.command), prepared.timing.finished_ns//1000)
        assert len(replies) == 1
        if replies[0].kind == motion.Type.ACK and not replies[0].flags & 1:
            self.install(prepared.command, replies[0])
        return replies[0]


@pytest.fixture
def loop(policy_loop_binary, request):
    value = NativeLoop(policy_loop_binary, uncertainty_us=getattr(request, 'param', 100))
    try:yield value
    finally:value.close()


def test_startup_needs_receipts_before_model_history(loop):
    history = loop.host.ledger.history_at(1_001_000_000, loop.cal, known_at_host_ns=1_001_000_000)
    assert history.state is None
    with pytest.raises(ValueError, match='fresh observation'):policy_state(history)
    for at in (1_001_000,1_050_000,1_100_000,1_150_000,1_200_000):loop.neutral_seed(at)
    loop.advance(1_216_000)
    history = loop.host.ledger.history_at(1_215_000_000, loop.cal, known_at_host_ns=1_216_000_000, stage='completed')
    assert policy_state(history) == (0.,)*7
    assert loop.host.armed


def planned_rows(first_tick, variant):
    rows=[]
    for tick in range(first_tick, first_tick+12):
        if 29 <= tick <= 32:
            rows.append((1,.3+.01*variant,.5,0,0,0,0))
        elif 35 <= tick <= 37:
            rows.append((0,0,0,1,.6+.01*variant,.6,0))
        elif tick==39:rows.append((0,0,0,0,0,0,1))
        else:rows.append((0,0,0,0,0,0,0))
    return rows


@pytest.mark.parametrize('loop', [0], indirect=True)
def test_replanning_preserves_frozen_prefix_and_receipt_backed_history(loop):
    # Exact synthetic effect/clock ground truth; this is not an inferred live profile.
    for at in (1_001_000,1_050_000,1_100_000,1_150_000,1_200_000,1_250_000):loop.neutral_seed(at)
    frozen = {}
    for variant,index in enumerate((18,21,24,27,30,33)):
        obs=loop.observation(index);started=obs.consumed_at_ns//1000
        loop.advance(started)
        boundary=index+11
        reply=loop.reserve(boundary,started)
        assert reply.kind==motion.Type.ACK and reply.committed_until==boundary
        prefix={tick: state for tick,state in loop.mirror.items() if tick<boundary}
        history_rows=[]
        for frame in range(index-5,index+1):
            tick_ns=loop.context.policy_epoch_ns+frame*1_000_000_000//60
            history=loop.host.ledger.history_at(tick_ns,loop.cal,
                known_at_host_ns=obs.consumed_at_ns,stage='completed')
            policy_state(history)  # six inputs use actual receipts, not admitted future
            history_rows.append(history)
        history=history_rows[-1]
        if index==21:
            assert history.state==NEUTRAL and loop.future_at(boundary-1)[0][0]
        prepared=loop.prepare(obs,planned_rows(boundary,variant))
        assert loop.send_plan(prepared).kind==motion.Type.ACK
        assert {tick: loop.mirror[tick] for tick in prefix}==prefix
        for tick,state in prefix.items():
            assert tick not in frozen or frozen[tick]==state
            frozen[tick]=state
    loop.advance(1_640_000)
    assert loop.host.armed and not loop.host.failed
    actual={event.action_us: freeze_state(tuple((c.down,c.x,c.y) for c in event.contacts))
            for event in loop.raw_events if event.kind==link.EventKind.SUBMITTED and not event.repeat}
    from trueskate_ai.policy.execution_trace import receiver_slot_us
    for tick in range(29,41):
        assert actual[receiver_slot_us(loop.context.origin_board_us,tick)]==loop.mirror[tick]
    assert actual[receiver_slot_us(loop.context.origin_board_us,39)][2][0]
    loop.command(motion.Type.CANCEL,1_640_000);loop.operation('service',1_642_000)
    assert loop.host.phase=='cancelled' and not loop.host.armed


def test_wrong_future_predecessor_is_rejected_without_rewriting_plan_or_renewing_lease(loop):
    for at in (1_001_000,1_050_000,1_100_000,1_150_000,1_200_000,1_250_000):loop.neutral_seed(at)
    held_left = [(1,.05,.6,0,0,0,0)]*12
    for index in (18,21):
        obs=loop.observation(index);started=obs.consumed_at_ns//1000
        loop.advance(started);assert loop.reserve(index+11,started).kind==motion.Type.ACK
        assert loop.send_plan(loop.prepare(obs,held_left)).kind==motion.Type.ACK
    obs=loop.observation(24);started=obs.consumed_at_ns//1000
    loop.advance(started);assert loop.reserve(35,started).kind==motion.Type.ACK
    assert loop.future_at(34)[0]==(True,500,6000)
    diagonal=[(1,.2,.2,0,0,0,0)]*12
    with pytest.raises(ValueError,match='usable'):
        loop.prepare(obs,diagonal)
    before=dict(loop.mirror)
    # Deliberately supply a wrong predecessor to model the missing coordinator
    # bug. The real physical profile must still reject the entire replacement.
    bad=loop.prepare(obs,diagonal,predecessor=NEUTRAL)
    reply=loop.send_plan(bad)
    assert reply.kind==motion.Type.STATUS and reply.flags&1 and reply.credit==1
    assert loop.host.last_command_reply==reply
    assert loop.mirror==before and loop.host.armed
    loop.advance(1_454_000)
    assert loop.host.phase=='stopped' and not loop.host.failed
    faults=[r.receipt for r in loop.host.ledger.events if isinstance(r.receipt,Fault)]
    assert [r.reason for r in faults]==['2']  # invalid plan did not renew the100ms source lease
    assert any(e.kind==link.EventKind.SUBMITTED and e.release and not any(c.down for c in e.contacts)
               for e in loop.raw_events)
    assert any(e.kind==link.EventKind.COMPLETE and e.release for e in loop.raw_events)
    history=loop.host.ledger.history_at(1_454_000_000,loop.cal,known_at_host_ns=1_454_000_000)
    assert history.state is None and 'fresh session' in history.reason


def test_uncertain_frame_at_transition_stays_unknown_even_with_matching_receipts(loop):
    for at in (1_001_000,1_050_000,1_100_000,1_150_000,1_200_000,1_250_000):loop.neutral_seed(at)
    obs=loop.observation(18);loop.advance(obs.consumed_at_ns//1000)
    assert loop.reserve(29,obs.consumed_at_ns//1000).kind==motion.Type.ACK
    assert loop.send_plan(loop.prepare(obs,planned_rows(29,0))).kind==motion.Type.ACK
    # Explicit fresh neutral replacements retain the committed early down while
    # keeping the source watchdog alive until the synthetic effect is observed.
    loop.neutral_seed(1_350_000);loop.neutral_seed(1_400_000);loop.advance(1_490_000)
    history=loop.host.ledger.history_at(1_484_000_000,loop.cal,
                                      known_at_host_ns=1_490_000_000,stage='completed')
    assert loop.host.armed and not loop.host.failed
    assert history.state is None and 'uncertainty crosses' in history.reason
    with pytest.raises(ValueError,match='fresh observation'):policy_state(history)
