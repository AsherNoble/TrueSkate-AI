#!/usr/bin/env python3
"""Stream the known-good kickflip routine to a phone-attached Pico, once.

The routine is tests/fixtures/pico_replay_reference.ino (20/20 upright on XR2 as
a fixed 2 ms replay). Here it is sampled on the 60 Hz policy grid and sent as
ordinary RESERVE/REPLACE plans, the way Model 2 output would arrive. One fresh
session per attempt. With --reset it first taps the reset icon once and lets the
skater settle; the firmware allows exactly that one control.
On the rig, launch through scripts/ops/gui_run.
"""
import argparse
from collections import deque
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

from trueskate_ai.control import pico_link_protocol as link
from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.control.pico_transport import HostSession
from trueskate_ai.model2.execution_trace import NEUTRAL, Completion, Fault, Submission
from trueskate_ai.model2.pico_adapter import policy_knots

# (onset ms, waypoint ms, x, y), normalised to the screen: three pushes, pop, flick, catch.
ROUTINE = (
    (0, (0, 46, 107, 157), (.8232, .7888, .7580, .8302), (.2530, .3164, .6007, .7222)),
    (402, (0, 41, 102, 157), (.7990, .7640, .7524, .7700), (.2391, .3164, .6124, .7060)),
    (782, (0, 40, 100, 141), (.8450, .8036, .7703, .7811), (.2078, .2776, .5786, .6568)),
    (1100, (0, 59, 108), (.4940, .5148, .5384), (.5137, .7235, .8169)),
    (1317, (0, 78), (.5605, .8318), (.4946, .5314)),
    (1830, (0, 284, 369, 499, 838), (.5158, .5153, .5801, .6542, .6766),
     (.4945, .5247, .4935, .5034, .5341)),
)
NEUTRAL_KNOT = motion.Knot(0, (0,) * 6)
RESET_KNOT = motion.Knot(1, (5000, 692, 0, 0, 0, 0))   # icon centre, 207/414 by 62/896
# One 100 ms tap, then the reference's 5.5 s settle.
RESET_KNOTS = (RESET_KNOT,) * 6 + (NEUTRAL_KNOT,) * 330


def position(ms):
    """The reference sketch's linear interpolation; None while no finger is down."""
    for onset, times, xs, ys in ROUTINE:
        rel = ms - onset
        if not 0 <= rel <= times[-1]:
            continue
        for i in range(len(times) - 1):
            if rel <= times[i + 1]:
                f = (rel - times[i]) / (times[i + 1] - times[i])
                return xs[i] + (xs[i + 1] - xs[i]) * f, ys[i] + (ys[i + 1] - ys[i]) * f
    return None


def routine_knots(phase_ms=0.):
    """One knot per 60 Hz tick; phase shifts the routine against the grid."""
    end = max(onset + times[-1] for onset, times, _, _ in ROUTINE)
    knots, previous = [], NEUTRAL
    for tick in range(int((end + phase_ms) * 60 / 1000) + 2):
        point = position(tick * 1000 / 60 - phase_ms)
        row = (0, 0, 0) if point is None else (1, *point)
        knot = policy_knots([row + (0, 0, 0, 0)], previous)[0]
        knots.append(knot)
        previous = tuple((bool(knot.mask >> i & 1), knot.coords[2 * i], knot.coords[2 * i + 1])
                         for i in range(3))
    return tuple(knots)


def plan_knots(*, phase_ms=0., reset=False, neutral_seconds=0.):
    if neutral_seconds:
        if reset or not 0 < neutral_seconds <= 10:
            raise ValueError('neutral run must be at most 10 seconds and cannot reset')
        return (NEUTRAL_KNOT,) * round(neutral_seconds * 60)
    return (RESET_KNOTS if reset else ()) + routine_knots(phase_ms)


def run(port, *, phase_ms=0., reset=False, lead_ticks=30, evidence_path=None, neutral_seconds=0.,
        knots=None, receipt_sink=None):
    """Stream the routine, or the given knots. Knot i plays at board time
    origin_board_us + (first_tick + i) / 60 s, both returned in the result."""
    if knots is None:
        knots = plan_knots(phase_ms=phase_ms, reset=reset, neutral_seconds=neutral_seconds)
    host = HostSession(capacity=max(16_384, len(knots) * 24))
    outgoing = deque([host.hello()])
    offset = 0
    incoming = bytearray()
    deadline = time.monotonic() + len(knots) / 60 + 5
    armed_at = origin = first_tick = boundary = None
    pending = None
    cancelled = False
    drained_at = 0
    command_seq = decision_source = next_decision = rejected = 0
    commands, replies, events = deque(maxlen=16), deque(maxlen=16), deque(maxlen=16)
    result = {'status': 'failed', 'phase_ms': phase_ms, 'reset': reset, 'neutral_seconds': neutral_seconds}

    def command_wire(command):
        commands.append((time.monotonic_ns() // 1000, command))
        return host.command(command)
    try:
        while time.monotonic() < deadline:
            now = time.monotonic_ns() // 1000
            if outgoing:
                try:
                    n = os.write(port.fileno(), outgoing[0][offset:offset + link.MAX_WIRE])
                except BlockingIOError:
                    n = 0
                offset += n
                if offset == len(outgoing[0]):
                    outgoing.popleft()
                    offset = 0
            try:
                data = os.read(port.fileno(), 1024)
            except BlockingIOError:
                data = b''
            for byte in data:
                if byte:
                    if len(incoming) >= link.MAX_ENCODED:
                        raise ValueError('oversized incoming frame')
                    incoming.append(byte)
                    continue
                if not incoming:
                    continue
                packet = bytes(incoming)
                incoming.clear()
                try:
                    response = host.receive(packet, received_at_host_us=time.monotonic_ns() // 1000)
                except ValueError:
                    result['failed_packet_hex'] = packet.hex()
                    result['failed_packet_bytes'] = len(packet)
                    raise
                if response is not None:
                    outgoing.append(response)
                try:
                    message = link.decode(packet)
                    if message.kind == link.Type.EVENT:
                        events.append(message.event)
                except ValueError:
                    reply = motion.decode(packet)
                    replies.append((time.monotonic_ns() // 1000, reply))
                    if not cancelled and (reply.kind != motion.Type.ACK or reply.flags & 1):
                        rejected += 1
                        raise ValueError(f'{pending} was not admitted (flags {reply.flags})')
                    pending = None
            if host.phase == 'neutral':
                now = time.monotonic_ns() // 1000
                origin = now + host.clock.minimum_offset_us - 50_000
                outgoing.append(host.arm(origin_board_us=origin, now_host_us=now))
                result['clock_interval_width_us'] = host.clock.width_us
            if host.phase == 'armed' and armed_at is None:
                now = time.monotonic_ns() // 1000
                if now + host.clock.minimum_offset_us < host.armed_device_us:
                    time.sleep(.0005)
                    continue
                armed_at = now
            if armed_at is not None and not cancelled and not outgoing and pending is None:
                if not host.armed:
                    faults = [link.Fault(int(row.receipt.reason)).name for row in host.ledger.events
                              if isinstance(row.receipt, Fault)]
                    raise ValueError(f'executor disarmed during the routine: device fault {faults}, '
                                     f'{(now - armed_at) / 1e6:.2f} s after arming, {command_seq} commands')
                done = first_tick is not None and boundary is None and \
                    ((now + host.clock.minimum_offset_us - origin) * 60 // 1_000_000
                     > first_tick + len(knots) + 12)
                if done:
                    command_seq += 1
                    outgoing.append(command_wire(
                        motion.Command(motion.Type.CANCEL, host.session, command_seq)))
                    cancelled = True
                elif boundary is not None:
                    if first_tick is None:
                        first_tick = boundary + lead_ticks
                    plan = tuple(knots[t - first_tick] if 0 <= t - first_tick < len(knots)
                                 else NEUTRAL_KNOT for t in range(boundary, boundary + 12))
                    command_seq += 1
                    outgoing.append(command_wire(motion.Command(
                        motion.Type.REPLACE, host.session, command_seq,
                        source_us=decision_source & 0xffffffff, start_tick=boundary,
                        expected_revision=host.revision, knots=plan)))
                    pending = 'REPLACE'
                    boundary = None
                elif now >= next_decision:
                    decision_source = now + host.clock.minimum_offset_us
                    boundary = ((decision_source - origin + 100_000) * 60 + 999_999) // 1_000_000
                    command_seq += 1
                    outgoing.append(command_wire(motion.Command(
                        motion.Type.RESERVE, host.session, command_seq,
                        expected_revision=host.revision, frozen_tick=boundary)))
                    pending = 'RESERVE'
                    next_decision = now + 50_000
            if cancelled and host.phase == 'cancelled' and not outgoing:
                # Keep reading for the trailing lift receipts before closing.
                drained_at = drained_at or now
                if now - drained_at > 60_000:
                    break
            time.sleep(.0005)
        else:
            raise TimeoutError('routine deadline expired')
        receipts = [row.receipt for row in host.ledger.events]
        submitted = {r.report_id: r for r in receipts if isinstance(r, Submission)}
        completed = {r.report_id for r in receipts if isinstance(r, Completion) and r.success}
        faults = [r.reason for r in receipts if isinstance(r, Fault)]
        down = [r for r in submitted.values() if r.state[0][0]]
        planned = sum(k.mask & 1 for k in knots)
        result.update(
            origin_board_us=origin, first_tick=first_tick,
            submitted=len(submitted), completed=len(completed),
            down_reports=len(down), planned_down_ticks=planned, faults=faults,
            status='passed' if (not host.failed and faults and set(faults) == {'1'} and
                                submitted.keys() == completed and (not down if neutral_seconds else bool(down))) else 'failed')
        return result
    except Exception as exc:
        result.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        cancel = host.cancel_packet()
        if cancel:
            try:
                os.write(port.fileno(), b'\0' + cancel)
            except OSError:
                pass
        if receipt_sink is not None and host.ledger is not None:
            receipt_sink([row.receipt for row in host.ledger.events])
        if evidence_path is not None:
            output = Path(evidence_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            rows = [] if host.ledger is None else [
                {'kind': type(r.receipt).__name__, **asdict(r.receipt),
                 'received_at_host_ns': r.received_at_host_ns} for r in host.ledger.events]
            output.write_text(json.dumps({'phase': host.phase, 'failed': host.failed,
                'summary': result, 'execution_receipts': rows,
                'command_diagnostics': {
                    'clock': asdict(host.clock) if host.clock else None,
                    'origin_board_us': origin, 'armed_board_us': host.armed_device_us,
                    'first_tick': first_tick,
                    'commands': [{'queued_host_us': at, **asdict(c)} for at, c in commands],
                    'replies': [{'received_host_us': at, **asdict(r)} for at, r in replies],
                    'events': [asdict(e) for e in events]}}) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, help='Debug Probe UART serial device')
    parser.add_argument('--baud', type=int, choices=(1000000, 2000000), default=2000000)
    parser.add_argument('--phase-ms', type=float, default=0.,
                        help='shift the routine against the 60 Hz grid, 0 to 16.6 ms')
    parser.add_argument('--reset', action='store_true', help='tap reset once and settle first')
    parser.add_argument('--evidence-output')
    parser.add_argument('--neutral-seconds', type=float, default=0., help='all-up diagnostic, at most 10 seconds; no reset or gameplay')
    args = parser.parse_args()
    import serial  # staged beside the rig's environment; not needed by the offline tests
    if not 0 <= args.phase_ms < 1000 / 60:
        parser.error('phase must be within one 60 Hz tick')
    with serial.Serial(args.port, baudrate=args.baud, timeout=0, write_timeout=0,
                       rtscts=False, dsrdtr=False) as port:
        time.sleep(.1)
        port.reset_input_buffer()
        try:
            print(json.dumps(run(port, phase_ms=args.phase_ms, reset=args.reset,
                                 evidence_path=args.evidence_output, neutral_seconds=args.neutral_seconds), sort_keys=True))
        except Exception as exc:
            print(json.dumps({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}))
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
