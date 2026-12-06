"""Bounded host session/clock/receipt state machine; caller owns nonblocking I/O.

Clock bounds include arbitrary link asymmetry. No midpoint is claimed as truth,
no video-effect delay is inferred, and handshakes never resume motion implicitly.
"""
from dataclasses import dataclass
import secrets

from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.control import pico_link_protocol as link
from trueskate_ai.policy.execution_trace import (
    Completion, Fault, NoSubmission, ReceiptLedger, Submission,
)


@dataclass(frozen=True)
class ClockBounds:
    minimum_offset_us: int
    maximum_offset_us: int
    measured_at_host_us: int

    @property
    def width_us(self):
        return self.maximum_offset_us-self.minimum_offset_us

    @classmethod
    def from_exchange(cls, host_tx_us, device_rx_us, device_tx_us, host_rx_us):
        values = (host_tx_us, device_rx_us, device_tx_us, host_rx_us)
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError('nonnegative integer clocks required')
        if host_rx_us < host_tx_us or device_tx_us < device_rx_us:
            raise ValueError('clock exchange order reversed')
        lo, hi = device_tx_us-host_rx_us, device_rx_us-host_tx_us
        if lo > hi:
            raise ValueError('inconsistent clock exchange')
        return cls(lo, hi, host_rx_us)


class HostSession:
    """One fresh handshake and finite episode; faults never resume motion.

    Device stops retain a checked receipt-drain phase. Transport/protocol errors
    latch ``failed`` and reject further input because that stream is untrusted.
    ``last_command_reply`` is the immutable last session/sequence-matched reply,
    not proof of admission: callers must check its seq, ACK/STATUS kind, flags
    and current phase. ``revision`` is an active-session monotonic watermark;
    execution events can advance it but never acknowledge a pending command.
    The reserved CANCEL credit retains at most one earlier motion reply plus
    its own distinct reply; neither can restore authority once stopping begins.
    """
    def __init__(self, *, nonce=None, max_clock_width_us=10_000, capacity=16_384):
        self.nonce = (secrets.randbits(64) or 1) if nonce is None else nonce
        if type(self.nonce) is not int or not 0 < self.nonce < 1 << 64:
            raise ValueError('nonzero uint64 nonce required')
        if type(max_clock_width_us) is not int or max_clock_width_us < 0:
            raise ValueError('explicit nonnegative clock uncertainty allowance required')
        self.max_clock_width_us = max_clock_width_us
        self.capacity = capacity
        self.boot = self.session = 0
        self.clock = None
        self.ledger = None
        self.armed = False
        self.failed = False
        self.phase = 'new'
        self._event_seq = None
        self._last_event = None
        self._pending = None
        self._cancel_pending = None
        self._ping_tx = None
        self._origin = None
        self.revision = None
        self.last_command_reply = None
        self.armed_device_us = None
        self._last_received_us = -1

    @property
    def origin_board_us(self):
        """Requested immutable ARM origin; confirmed when this session is armed."""
        return self._origin

    def hello(self):
        if self.phase != 'new':
            raise ValueError('handshake already started')
        self.phase = 'challenge'
        return link.encode(link.Message(link.Type.HELLO, seq=1, host_nonce=self.nonce))

    def _fault(self, at_us, reason):
        self.failed = True
        self.armed = False
        if self.ledger is not None:
            self.ledger.append(Fault(self.session, 0, reason), received_at_host_ns=at_us*1000)
        raise ValueError(reason)

    def receive(self, packet, *, received_at_host_us):
        """One delimiter-free packet. Return optional response wire bytes (PING)."""
        response, _ = self.receive_decoded(packet, received_at_host_us=received_at_host_us)
        return response

    def receive_decoded(self, packet, *, received_at_host_us):
        """Return (response wire bytes or None, validated link message or command reply)."""
        at = received_at_host_us
        if type(at) is not int or at < self._last_received_us:
            raise ValueError('host receipt clock regressed')
        self._last_received_us = at
        if self.failed:
            raise ValueError('session failed; cancel/release then start a fresh session')
        try:
            message = link.decode(packet)
        except ValueError:
            try:
                reply = motion.decode(packet)
            except ValueError:
                return self._fault(at, 'corrupt or oversized receive frame')
            motion_reply = self._pending is not None and reply.seq == self._pending
            cancel_reply = self._cancel_pending is not None and reply.seq == self._cancel_pending
            if ((not self.armed and self.phase not in ('cancelling', 'cancelled', 'stopped')) or
                    reply.session != self.session or not (motion_reply or cancel_reply) or
                    reply.kind not in (motion.Type.ACK, motion.Type.STATUS)):
                return self._fault(at, 'unexpected command reply')
            if cancel_reply:
                self._cancel_pending = None
            else:
                self._pending = None
            self.last_command_reply = reply
            if self.phase == 'stopped':
                # An already-issued command may be answered after DISARMED.
                # Drain that exact reply, but never regain credit/context or
                # overwrite the first device fault with a host protocol error.
                return None, reply
            if self.phase in ('cancelling', 'cancelled'):
                # CANCEL uses its reserved wire credit without overwriting an
                # already-issued motion command. Both exact replies may drain
                # in either order, but only CANCEL's reply completes the stop.
                if cancel_reply:
                    self.phase = 'cancelled'
                return None, reply
            self.revision = max(self.revision, reply.queue_revision)
            if reply.flags & 2 or not reply.credit:
                return self._fault(at, 'executor disarmed or admission credit lost')
            return None, reply
        return self._receive_link(message, at), message

    def _receive_link(self, message, at):
        if message.kind == link.Type.EVENT:
            return self._event(message, at)
        if message.host_nonce != self.nonce:
            return self._fault(at, 'stale handshake nonce')
        if self.phase == 'challenge' and message.kind == link.Type.CHALLENGE and message.seq == 1:
            self.boot, self.session = message.boot_challenge, message.session
            if not self.boot or not self.session:
                return self._fault(at, 'missing boot challenge/session')
            self._ping_tx = at
            self.phase = 'clock'
            return link.encode(link.Message(link.Type.PING, seq=2, host_nonce=self.nonce,
                                           boot_challenge=self.boot, host_tx_us=at))
        if message.boot_challenge != self.boot:
            return self._fault(at, 'boot generation changed')
        if self.phase == 'clock' and message.kind == link.Type.PONG and message.seq == 2:
            if message.host_tx_us != self._ping_tx:
                return self._fault(at, 'clock echo mismatch')
            self.clock = ClockBounds.from_exchange(self._ping_tx, message.device_rx_us,
                                                   message.device_tx_us, at)
            if self.clock.width_us > self.max_clock_width_us:
                return self._fault(at, 'clock interval too wide for requested profile')
            self.phase = 'neutral'
            return None
        if self.phase == 'arming' and message.kind == link.Type.ARMED and message.seq == 3:
            if message.session != self.session or message.neutral_flags != 3 or message.origin_us != self._origin:
                return self._fault(at, 'ARM lacks confirmed neutral state')
            self.armed_device_us = message.device_us
            self.armed = True
            self.phase = 'armed'
            self.revision = 1
            return None
        return self._fault(at, 'unexpected handshake message')

    def arm(self, *, origin_board_us, now_host_us):
        if self.failed or self.phase != 'neutral' or self.clock is None:
            raise ValueError('fresh clock handshake required before ARM')
        if not 0 <= now_host_us-self.clock.measured_at_host_us <= 1_000_000:
            raise ValueError('clock estimate expired')
        self._origin = origin_board_us
        self.phase = 'arming'
        self.ledger = ReceiptLedger(self.session, capacity=self.capacity)
        return link.encode(link.Message(link.Type.ARM, session=self.session, seq=3,
                           host_nonce=self.nonce, boot_challenge=self.boot, origin_us=origin_board_us))

    def command(self, command):
        if self.failed or not self.armed or command.session != self.session:
            raise ValueError('command requires this armed session')
        if command.kind == motion.Type.CANCEL:
            if self._cancel_pending is not None or command.seq == self._pending:
                raise ValueError('CANCEL requires its own distinct pending sequence')
            self.phase = 'cancelling'
            self._cancel_pending = command.seq
            self.armed = False
            return motion.encode(command)
        if command.kind not in (motion.Type.REPLACE, motion.Type.TIMED_REPLACE,
                                motion.Type.RESERVE) or self._pending is not None:
            raise ValueError('one admission credit; await previous reply')
        self._pending = command.seq
        return motion.encode(command)

    def cancel_packet(self, seq=0):
        """Emergency bypass also available after a receipt/clock fault."""
        if not self.session:
            return None
        self.armed = False
        return motion.encode(motion.Command(motion.Type.CANCEL, self.session, seq))

    def _event(self, message, at):
        if self.ledger is None or message.session != self.session:
            return self._fault(at, 'execution event outside established session')
        if message.event_seq == self._event_seq and message == self._last_event:
            return None
        event = message.event
        if self._event_seq is None:
            if event.kind != 0:  # EventKind::Armed establishes stream origin
                return self._fault(at, 'first execution receipt is not Armed')
        elif message.event_seq != self._event_seq+1:
            return self._fault(at, 'missing/out-of-order execution receipt')
        self._event_seq, self._last_event = message.event_seq, message
        item = None
        if event.kind == 7:  # Submitted
            item = Submission(self.session, event.token, event.timestamp_us,
                              tuple((c.down, c.x, c.y) for c in event.contacts))
        elif event.kind == 8:  # Complete
            if not event.completion_timestamp_known:
                return self._fault(at, 'completion timestamp unknown')
            item = Completion(self.session, event.token, event.timestamp_us, True)
        elif event.kind in (5, 6):
            item = NoSubmission(self.session, event.token, event.timestamp_us, str(event.kind))
        elif event.kind in (10, 11):
            self.armed = False
            # Expected cancellation can still await its ACK. Any other device
            # stop is terminal for this session but its release receipts remain
            # trustworthy while the sequence/CRC/session checks continue to pass.
            if (self.phase not in ('cancelling', 'cancelled') or
                    event.fault != link.Fault.CANCELLED):
                self.phase = 'stopped'
            item = Fault(self.session, event.timestamp_us, str(event.fault))
        if self.armed and self.phase == 'armed':
            # Older generated events can drain after a newer command ACK.
            # Learn submission-induced revisions without regressing or granting
            # admission credit; only its matched ACK/STATUS clears _pending.
            self.revision = max(self.revision, event.revision)
        if item is not None:
            self.ledger.append(item, received_at_host_ns=at*1000)
        return None
