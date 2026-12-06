"""Transport-free policy/Pico coordinator. No serial ports, capture or automatic ARM.

One owner services receive/poll while inference runs separately. Returned wire bytes
must be sent by that owner, including CANCEL on failure. No method waits for I/O.
This is an integration candidate, not an enabled live-phone execution path.
"""
from dataclasses import dataclass

from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.control.pico_transport import HostSession
from .execution_trace import Fault, NEUTRAL, Observation, ObservationTrace, State, freeze_state
from .pico_adapter import SessionTiming, policy_state, prepare_plan


def state_row(state: State) -> tuple[float, ...]:
    a, b, spin = freeze_state(state)
    return (float(a[0]), a[1]/10000, a[2]/10000,
            float(b[0]), b[1]/10000, b[2]/10000, float(spin[0]))


@dataclass(frozen=True)
class PolicyInput:
    observations: tuple[Observation, ...]
    own_states: tuple[tuple[float, ...], ...]
    committed_prefix: tuple[tuple[float, ...], ...]
    predecessor: State
    started_ns: int


@dataclass(frozen=True)
class Update:
    wire: bytes | None = None
    inputs: PolicyInput | None = None
    admitted: bool = False
    reason: str | None = None


class PicoCoordinator:
    """One freshly ARMED session, finite model context, one pending admission.

    Accepted future states are never used as evidence for past model inputs.
    Calibration/clock/ingress bounds must be supplied and qualified externally.
    A stopped coordinator cannot restart, even if matching replies later drain.
    """
    def __init__(self, host: HostSession, timing: SessionTiming, *, history_frames=3,
                 lag_frames=10, max_callback_age_us: int, ingress_guard_us: int,
                 reply_timeout_us: int, max_decisions=166, max_source_age_us=75_000,
                 admission_guard_us=4_000):
        if (not host.armed or host.phase != 'armed' or host.session != timing.session or
                host.origin_board_us != timing.origin_board_us or host.revision != 1 or
                host.last_command_reply is not None or host.armed_device_us is None):
            raise ValueError('coordinator requires sole ownership of a freshly bound ARM')
        for name, value, minimum in (
            ('history_frames', history_frames, 1), ('lag_frames', lag_frames, 0),
            ('max_callback_age_us', max_callback_age_us, 0), ('ingress_guard_us', ingress_guard_us, 0),
            ('reply_timeout_us', reply_timeout_us, 1), ('max_decisions', max_decisions, 1),
            ('admission_guard_us', admission_guard_us, 0),
            ('max_source_age_us', max_source_age_us, 0)):
            if type(value) is not int or value < minimum:
                raise ValueError(f'invalid {name}')
        self.host, self.timing = host, timing
        self.history_frames, self.lag_frames = history_frames, lag_frames
        self.max_callback_age_us, self.ingress_guard_us = max_callback_age_us, ingress_guard_us
        self.reply_timeout_us, self.max_source_age_us = reply_timeout_us, max_source_age_us
        self.admission_guard_us = admission_guard_us
        self.max_decisions = max_decisions
        self.phase, self.reason = 'idle', None
        self._seq = self._decisions = 0
        self._pending = self._inputs = self._observations = None
        self._warmup = False
        self._stored_until = 0
        # ARMED proves initial neutral, not historical submissions/completions.
        self._future = {0: NEUTRAL}
        self._trace = ObservationTrace(capacity=max_decisions)
        self._last_observation = None
        self._last_ns = -1

    @property
    def admitted_future(self):
        return tuple(sorted(self._future.items()))

    @property
    def active_input(self):
        return self._inputs if self.phase == 'planning' else None

    def _at(self, tick):
        earlier = [index for index in self._future if index <= tick]
        if not earlier:
            raise ValueError('missing ACK-confirmed predecessor')
        return self._future[max(earlier)]

    def _time(self, now_ns):
        if type(now_ns) is not int or now_ns < self._last_ns:
            raise ValueError('coordinator clock regressed')
        self._last_ns = now_ns

    def stop(self, reason, *, now_ns):
        if self.phase == 'stopped':
            return Update(reason=self.reason)
        self.phase, self.reason = 'stopped', str(reason)
        self._inputs = None
        at = max(now_ns, self._last_ns, 0)
        try:
            self.host.ledger.append(Fault(self.host.session, 0, 'coordinator: '+self.reason),
                                    received_at_host_ns=at)
        except OverflowError:
            pass  # Ledger already invalidates on capacity; never lose CANCEL.
        self._seq += 1
        command = motion.Command(motion.Type.CANCEL, self.host.session, self._seq)
        wire = (self.host.command(command) if self.host.armed and not self.host.failed
                else self.host.cancel_packet(self._seq) if self.host.failed else None)
        return Update(wire=wire, reason=self.reason)

    def _issue(self, command, now_ns):
        self._pending = command
        self._sent_ns = now_ns
        return Update(wire=self.host.command(command))

    def _reserve(self, boundary, now_ns):
        self._seq += 1
        self.phase = 'reserving'
        return self._issue(motion.Command(motion.Type.RESERVE, self.host.session, self._seq,
            frozen_tick=boundary, expected_revision=self.host.revision), now_ns)

    def warmup(self, *, start_tick, now_ns):
        """Explicit bounded neutral plan; repeat only by explicit caller requests.

        This creates real neutral receipt evidence before model own-history is
        available. It does not fabricate neutral history or renew from ACKs.
        """
        try:
            self._time(now_ns)
            if self.phase != 'idle' or self._decisions:
                raise ValueError('neutral warmup only before model decisions, while idle')
            self.timing.calibration.require_valid(now_ns)
            self._warmup = True
            return self._reserve(start_tick, now_ns)
        except (ValueError, OverflowError) as exc:
            return self.stop(exc, now_ns=now_ns)

    def begin(self, observations, *, now_ns):
        try:
            self._time(now_ns)
            if self.phase != 'idle' or not self.host.armed:
                raise ValueError('decision requires an idle armed coordinator')
            if self._decisions >= self.max_decisions:
                raise ValueError('trained context limit reached; fresh session required')
            rows = tuple(observations)
            if len(rows) != self.history_frames:
                raise ValueError('exact checkpoint input chunk required')
            last = rows[-1]
            if self._last_observation is not None and (
                    rows[0].policy_index != self._last_observation.policy_index+1 or
                    rows[0].stream_id != self._last_observation.stream_id):
                raise ValueError('model context requires consecutive chunks in one stream')
            for index, row in enumerate(rows):
                self.timing.require_match(row, self.timing.calibration, self.host.session)
                if (row.stream_id != last.stream_id or row.consumed_at_ns > now_ns or
                        row.policy_index != last.policy_index-len(rows)+1+index):
                    raise ValueError('input frames must be one consecutive consumed chunk')
                before = rows[index-1] if index else self._last_observation
                if before is not None:
                    if (row.source_index < before.source_index or
                            row.source_arrival_ns < before.source_arrival_ns or
                            (row.source_index == before.source_index and
                             (row.source_arrival_ns, row.source_pts_ns, row.source_clock) !=
                             (before.source_arrival_ns, before.source_pts_ns, before.source_clock))):
                        raise ValueError('source identities/timestamps conflict')
            self._trace.record(last)
            self._last_observation = last
            self._observations, self._warmup = rows, False
            return self._reserve(last.policy_index+self.lag_frames+1, now_ns)
        except (ValueError, OverflowError) as exc:
            return self.stop(exc, now_ns=now_ns)

    def receive(self, packet, *, now_ns):
        """A single delimiter-free packet; caller performs bounded framing."""
        try:
            self._time(now_ns)
            response = self.host.receive(packet, received_at_host_us=now_ns//1000)
            if self.phase == 'stopped':
                return Update(reason=self.reason)
            if not self.host.armed:
                return self.stop('device stopped; fresh session required', now_ns=now_ns)
            previous = self.host.last_command_reply
            if self._pending is None or previous is None or previous.seq != self._pending.seq:
                return Update(wire=response)
            if now_ns-self._sent_ns > self.reply_timeout_us*1000:
                raise ValueError('command reply timed out')
            command = self._pending
            if (previous.kind != motion.Type.ACK or previous.credit != 1 or previous.flags & 11 or
                    previous.queue_revision != command.expected_revision+1):
                raise ValueError('command not admitted at expected revision')
            boundary = command.frozen_tick if self.phase == 'reserving' else command.start_tick
            stored = self._stored_until if self.phase == 'reserving' else command.start_tick+len(command.knots)
            if previous.committed_until != boundary or previous.stored_until != stored:
                raise ValueError('ACK frontiers do not match the reserved/replaced suffix')
            self._pending = None
            if self.phase == 'reserving':
                if self._warmup:
                    lower, upper = self.timing.source_offset_bounds_us
                    if upper-lower+self.ingress_guard_us > self.max_source_age_us:
                        raise ValueError('warmup source clock interval exceeds lease')
                    source = now_ns//1000+lower
                    if source < self.host.armed_device_us:
                        raise ValueError('warmup source precedes ARM')
                    self._seq += 1
                    self.phase = 'replacing'
                    return self._issue(motion.Command(motion.Type.REPLACE, self.host.session, self._seq,
                        source_us=source & 0xffffffff, start_tick=boundary,
                        knots=(motion.Knot(0, (0,)*6),)*12, expected_revision=self.host.revision), now_ns)
                cal = self.timing.calibration
                own = tuple(policy_state(self.host.ledger.history_at(row.policy_tick_ns, cal,
                    known_at_host_ns=now_ns, stage='completed')) for row in self._observations)
                last = self._observations[-1]
                if now_ns-last.source_arrival_ns > self.max_callback_age_us*1000:
                    raise ValueError('source callback too old after reservation')
                self._inputs = PolicyInput(self._observations, own,
                    tuple(state_row(self._at(index)) for index in
                          range(last.policy_index+1, boundary)), self._at(boundary-1), now_ns)
                self.phase = 'planning'
                self._decisions += 1
                return Update(inputs=self._inputs)
            # Only a complete, matched, successful reply can update the mirror.
            self._future = {tick: state for tick, state in self._future.items() if tick < boundary}
            for i, knot in enumerate(command.knots):
                self._future[boundary+i] = freeze_state(tuple(
                    (bool(knot.mask & (1 << finger)), *knot.coords[2*finger:2*finger+2])
                    for finger in range(3)))
            oldest = (self._observations[-1].policy_index+1 if self._observations else
                      max(0, (now_ns-self.timing.policy_epoch_ns)*60//1_000_000_000))
            anchor = max(tick for tick in self._future if tick <= oldest)
            self._future = {tick: state for tick, state in self._future.items() if tick >= anchor}
            self._stored_until = stored
            self.phase, self._inputs = 'idle', None
            return Update(admitted=True)
        except (ValueError, OverflowError) as exc:
            return self.stop(exc, now_ns=now_ns)

    def finish(self, inputs: PolicyInput, states, *, now_ns):
        try:
            self._time(now_ns)
            if self.phase != 'planning' or inputs is not self._inputs:
                raise ValueError('stale inference result or no active reservation')
            self._seq += 1
            prepared = prepare_plan(inputs.observations[-1], states, inputs.predecessor,
                self.timing.calibration, started_ns=inputs.started_ns, finished_ns=now_ns,
                session=self.host.session, seq=self._seq, expected_revision=self.host.revision,
                session_timing=self.timing, max_callback_age_us=self.max_callback_age_us,
                lag_frames=self.lag_frames, ingress_guard_us=self.ingress_guard_us,
                admission_guard_us=self.admission_guard_us,
                max_source_age_us=self.max_source_age_us)
            if inputs.started_ns//1000+self.timing.source_offset_bounds_us[0] < self.host.armed_device_us:
                raise ValueError('decision source precedes ARM')
            self.phase = 'replacing'
            return self._issue(prepared.command, now_ns)
        except (ValueError, OverflowError) as exc:
            return self.stop(exc, now_ns=now_ns)

    def poll(self, *, now_ns):
        """Caller must service during inference/I/O; device watchdog is independent."""
        try:
            self._time(now_ns)
            if self.phase == 'stopped':
                return Update(reason=self.reason)
            if not self.host.armed:
                raise ValueError('device stopped; fresh session required')
            if self._pending is not None and now_ns-self._sent_ns > self.reply_timeout_us*1000:
                raise ValueError('command reply timed out')
            if self.phase == 'planning':
                # Test timing/lease with a neutral shape only; never admit it.
                prepare_plan(self._inputs.observations[-1], [(0,)*7], self._inputs.predecessor,
                    self.timing.calibration, started_ns=self._inputs.started_ns, finished_ns=now_ns,
                    session=self.host.session, seq=self._seq+1, expected_revision=self.host.revision,
                    session_timing=self.timing, max_callback_age_us=self.max_callback_age_us,
                    lag_frames=self.lag_frames, ingress_guard_us=self.ingress_guard_us,
                    admission_guard_us=self.admission_guard_us,
                    max_source_age_us=self.max_source_age_us)
            return Update()
        except (ValueError, OverflowError) as exc:
            return self.stop(exc, now_ns=now_ns)
