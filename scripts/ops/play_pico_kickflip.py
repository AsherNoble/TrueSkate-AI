#!/usr/bin/env python3
"""Stream the known-good kickflip routine to a phone-attached Pico, once.

The routine is tests/fixtures/pico_replay_reference.ino (20/20 upright on XR2 as
a fixed 2 ms replay). Legacy mode samples it on the 60 Hz policy grid. Timed
mode sends the original vertices to the Pico's 2 ms report clock. One fresh
session per attempt. With --reset it first taps the reset icon once and lets the
skater settle; the firmware allows exactly that one control.
On the rig, launch through scripts/ops/gui_run.
"""
import argparse
from collections import deque
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

from trueskate_ai.control import pico_link_protocol as link
from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.control import pico_timed_path as timed
from trueskate_ai.control.pico_transport import HostSession
from trueskate_ai.policy.execution_trace import NEUTRAL, Completion, Fault, Submission
from trueskate_ai.policy.pico_adapter import policy_knots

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


def routine_gestures(phase_ms=0., reset=False):
    """Authored command with the same optional reset and phase as routine_knots."""
    delay = (len(RESET_KNOTS) * 1000 // 60 if reset else 0) + phase_ms
    gestures = [dict(finger=0, onset_ms=delay + onset, times_ms=times, xs=xs, ys=ys)
                for onset, times, xs, ys in ROUTINE]
    if reset:
        gestures.insert(0, dict(finger=0, onset_ms=0, times_ms=[0, 100],
                                xs=[.5, .5], ys=[.0692, .0692]))
    return gestures


def _check_timed_receipts(path, submitted, raw_lifts):
    """Verify all changes against the declared physical schedule including lifts."""
    def active(state):
        return tuple((i, x, y) for i, (down, x, y) in enumerate(state) if down)

    expected = []
    expected_lifts = []
    previous = ()
    for slot in range(path.first_slot_us, path.lift_slot_us + 1, path.report_step_us):
        knot = path.state_at(slot)
        current = tuple((i, *knot.coords[i*2:i*2+2]) for i in range(3) if knot.mask & (1 << i))
        if current != previous:
            expected.append((slot, current))
            expected_lifts.extend((slot, i, x, y) for i, x, y in previous if not knot.mask & (1 << i))
        previous = current
    actual = []
    previous = ()
    for row in submitted.values():
        current = active(row.state)
        if current != previous:
            actual.append((row.board_us, current))
        previous = current
    worst = 0
    if len(actual) != len(expected):
        return dict(matched=False, expected=len(expected), observed=len(actual))
    if len(raw_lifts) != len(expected_lifts):
        return dict(matched=False, reason='missing or extra raw lift')
    for (slot, finger, x, y), raw in zip(expected_lifts, raw_lifts):
        if ((raw['finger'], raw['x'], raw['y']) != (finger, x, y) or
                not 0 <= raw['board_us'] - slot <= 500):
            return dict(matched=False, first_mismatch_slot_us=slot,
                        reason='raw lift differs from final point or lift time')
    for (at, state), (slot, target) in zip(actual, expected):
        delta = at - slot
        if state != target or delta < 0 or delta > 500:
            return dict(matched=False, expected=len(expected), observed=len(actual),
                        first_mismatch_slot_us=slot, timing_error_us=delta)
        worst = max(worst, delta)
    return dict(matched=True, expected=len(expected), observed=len(actual), max_lateness_us=worst)


MAX_TIMED_DURATION_MS = 180_000


def run(port, *, phase_ms=0., reset=False, lead_ticks=30, evidence_path=None, neutral_seconds=0.,
        knots=None, receipt_sink=None, trajectory='legacy', timed_gestures=None, timed_duration_ms=None,
        board_phase_us=None, expected_boot=None, on_timed_origin=None, after_disarm=None,
        report_step_us=timed.STEP_US):
    """Play one finite plan. Legacy knots follow first_tick on the 60 Hz grid.

    timed_gestures use onset_ms relative to the returned gesture_origin_board_us;
    timed_duration_ms covers the whole schedule including its silent tail.
    """
    if trajectory not in ('legacy', 'timed') or not 0 <= phase_ms < 1000 / 60:
        raise ValueError('invalid trajectory mode or phase')
    use_timed = timed_gestures is not None or trajectory == 'timed'
    version = timed.trajectory_version(report_step_us)
    if not use_timed and report_step_us != timed.STEP_US:
        raise ValueError('coarse physical grid requires timed motion')
    if board_phase_us is not None and (not use_timed or type(board_phase_us) is not int
                                       or not 0 <= board_phase_us < report_step_us):
        raise ValueError('board phase requires a timed path and an integer within one report period')
    path = stored_until = None
    if use_timed:
        if knots is not None:
            raise ValueError('timed playback requires the original vertices')
        if neutral_seconds:
            if timed_gestures is not None or reset or not 0 < neutral_seconds <= 10:
                raise ValueError('neutral diagnostic requires only an all-up duration of at most 10 s')
            timed_gestures, timed_duration_ms = [], neutral_seconds * 1000
        if timed_gestures is None:
            timed_gestures = routine_gestures(phase_ms, reset)
        timed_gestures = tuple(timed_gestures)
        source = timed.prepare_gestures(timed_gestures, allow_reset=reset)
        last_us = max((g.times[-1] for g in source), default=0)
        duration_ms = last_us / 1000 + 20 if timed_duration_ms is None else timed_duration_ms
        # Bounded by the longest native recording profile (3 minutes; one minute before 2026-12-08).
        if not math.isfinite(duration_ms) or not 0 < duration_ms <= MAX_TIMED_DURATION_MS or duration_ms * 1000 < last_us:
            raise ValueError('timed playback requires all vertices within the bounded recording length')
        ticks = math.ceil(duration_ms * 60 / 1000)
    else:
        if timed_duration_ms is not None:
            raise ValueError('timed duration requires a timed path')
        if knots is None:
            knots = plan_knots(phase_ms=phase_ms, reset=reset, neutral_seconds=neutral_seconds)
        ticks = len(knots)
    host = HostSession(capacity=max(16_384, ticks * 24))
    outgoing = deque([host.hello()])
    offset = 0
    incoming = bytearray()
    deadline = time.monotonic() + ticks / 60 + 5
    armed_at = origin = first_tick = boundary = None
    pending = None
    cancelled = False
    stop_error = None
    draining_stop = False
    drained_at = 0
    command_seq = decision_source = next_decision = rejected = 0
    commands, replies, events = deque(maxlen=16), deque(maxlen=16), deque(maxlen=16)
    timed_windows = []
    raw_lifts, down_mask = [], 0
    result = {'status': 'failed', 'phase_ms': phase_ms, 'reset': reset, 'neutral_seconds': neutral_seconds}
    if use_timed:
        result['trajectory_version'] = version
        result['report_step_us'] = report_step_us

    def command_wire(command):
        commands.append((time.monotonic_ns() // 1000, command))
        packet = host.command(command)
        if evidence_path is not None and command.kind == motion.Type.TIMED_REPLACE:
            timed_windows.append(command)
        return packet
    try:
        while time.monotonic() < deadline:
            if outgoing and not draining_stop:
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
                    response, message = host.receive_decoded(
                        packet, received_at_host_us=time.monotonic_ns() // 1000)
                except ValueError:
                    result['failed_packet_hex'] = packet.hex()
                    result['failed_packet_bytes'] = len(packet)
                    raise
                if response is not None:
                    outgoing.append(response)
                if isinstance(message, link.Message):
                    if message.kind == link.Type.EVENT:
                        events.append(message.event)
                        if use_timed and message.event.kind == link.EventKind.SUBMITTED:
                            # The policy receipt ledger canonicalizes inactive XY to zero.
                            # Keep the wire evidence for the actual lift report separately.
                            mask = 0
                            for finger, c in enumerate(message.event.contacts):
                                if c.down:
                                    mask |= 1 << finger
                                elif down_mask & (1 << finger):
                                    raw_lifts.append(dict(board_us=message.event.timestamp_us,
                                        report_id=message.event.token, finger=finger, x=c.x, y=c.y))
                            down_mask = mask
                else:
                    reply = message
                    replies.append((time.monotonic_ns() // 1000, reply))
                    if not cancelled and (reply.kind != motion.Type.ACK or reply.flags & 1):
                        rejected += 1
                        error = f'{pending} was not admitted (flags {reply.flags})'
                        if host.phase != 'stopped':
                            raise ValueError(error)
                        stop_error = error
                    pending = None
            if host.phase == 'stopped':
                if not draining_stop:
                    # DISARMED can precede a matched STATUS, then the outstanding
                    # USB completion and the board's safety lift. Receive these
                    # through the normal sequence/CRC checks without writing.
                    draining_stop = True
                    deadline = time.monotonic() + .060
                    if stop_error is None:
                        faults = [link.Fault(int(row.receipt.reason)).name for row in host.ledger.events
                                  if isinstance(row.receipt, Fault)]
                        stop_error = f'executor disarmed during the routine: device fault {faults}'
                time.sleep(.0005)
                continue
            if host.phase == 'neutral':
                result['board_boot_challenge'] = host.boot
                if expected_boot is not None and expected_boot != host.boot:
                    raise ValueError('Pico rebooted since the signed-helper touch anchors')
                now = time.monotonic_ns() // 1000
                origin = now + host.clock.minimum_offset_us - 50_000
                if use_timed:
                    if board_phase_us is not None:
                        origin -= (origin - board_phase_us) % report_step_us
                        result['board_phase_us'] = board_phase_us
                    # First tick is a multiple of three (50 ms). All those choices
                    # preserve the same phase against both the 60 Hz and 2 ms clocks.
                    check = timed.bind_gestures(source, origin + 100_000, report_step_us=report_step_us)
                    check.preflight(origin, ticks + 7)
                    now = time.monotonic_ns() // 1000
                outgoing.append(host.arm(origin_board_us=origin, now_host_us=now))
                result['clock_interval_width_us'] = host.clock.width_us
            if host.phase == 'armed' and armed_at is None:
                now = time.monotonic_ns() // 1000
                if now + host.clock.minimum_offset_us < host.armed_device_us:
                    time.sleep(.0005)
                    continue
                armed_at = now
            if armed_at is not None and not cancelled and not outgoing and pending is None:
                # A receipt burst can take milliseconds to drain. Freeze the source
                # here, when choosing the reservation, and keep it for its replacement.
                now = time.monotonic_ns() // 1000
                if not host.armed:
                    faults = [link.Fault(int(row.receipt.reason)).name for row in host.ledger.events
                              if isinstance(row.receipt, Fault)]
                    raise ValueError(f'executor disarmed during the routine: device fault {faults}, '
                                     f'{(now - armed_at) / 1e6:.2f} s after arming, {command_seq} commands')
                done = first_tick is not None and boundary is None and \
                    ((now + host.clock.minimum_offset_us - origin) * 60 // 1_000_000
                     > first_tick + ticks + 12)
                if done:
                    command_seq += 1
                    outgoing.append(command_wire(
                        motion.Command(motion.Type.CANCEL, host.session, command_seq)))
                    cancelled = True
                elif boundary is not None:
                    if first_tick is None:
                        first_tick = boundary + lead_ticks
                        if use_timed:
                            first_tick = (first_tick + 2) // 3 * 3
                            gesture_origin = origin + first_tick * 1_000_000 // 60
                            result['gesture_origin_board_us'] = gesture_origin
                            path = timed.bind_gestures(source, gesture_origin, report_step_us=report_step_us)
                            if on_timed_origin is not None:
                                # Only a wake-up estimate for the screenshot process. Frame labels
                                # use its independent on-device timestamps and the actual USB receipts.
                                on_timed_origin((gesture_origin - host.clock.minimum_offset_us) / 1e6)
                    command_seq += 1
                    common = dict(source_us=decision_source & 0xffffffff, start_tick=boundary,
                                  expected_revision=host.revision)
                    if use_timed:
                        span, segments = path.packet_window(origin, boundary)
                        command = motion.Command(motion.Type.TIMED_REPLACE, host.session, command_seq,
                                                 span_ticks=span, segments=segments, report_step_us=report_step_us, **common)
                        stored_until = boundary + span
                    else:
                        plan = tuple(knots[t - first_tick] if 0 <= t - first_tick < len(knots)
                                     else NEUTRAL_KNOT for t in range(boundary, boundary + 12))
                        command = motion.Command(motion.Type.REPLACE, host.session, command_seq,
                                                 knots=plan, **common)
                    outgoing.append(command_wire(command))
                    pending = command.kind.name
                    boundary = None
                elif now >= next_decision:
                    decision_source = now + host.clock.minimum_offset_us
                    boundary = ((decision_source - origin + 100_000) * 60 + 999_999) // 1_000_000
                    if use_timed and stored_until is not None and boundary > stored_until:
                        raise ValueError('timed stream missed coverage before reserving next window')
                    command_seq += 1
                    outgoing.append(command_wire(motion.Command(
                        motion.Type.RESERVE, host.session, command_seq,
                        expected_revision=host.revision, frozen_tick=boundary)))
                    pending = 'RESERVE'
                    next_decision = now + (33_000 if use_timed else 50_000)
            if cancelled and host.phase == 'cancelled' and not outgoing:
                # Keep reading for the trailing lift receipts before closing.
                now = time.monotonic_ns() // 1000
                drained_at = drained_at or now
                if now - drained_at > 60_000:
                    if after_disarm is not None:
                        after_disarm()
                    break
            time.sleep(.0005)
        else:
            if draining_stop:
                raise ValueError(stop_error)
            raise TimeoutError('routine deadline expired')
        receipts = [row.receipt for row in host.ledger.events]
        submitted = {r.report_id: r for r in receipts if isinstance(r, Submission)}
        completed = {r.report_id for r in receipts if isinstance(r, Completion) and r.success}
        faults = [r.reason for r in receipts if isinstance(r, Fault)]
        down = [r for r in submitted.values() if r.state[0][0]]
        if use_timed:
            result['timed_receipt_check'] = _check_timed_receipts(path, submitted, raw_lifts)
            geometry_ok = result['timed_receipt_check']['matched']
        else:
            result['planned_down_ticks'] = sum(k.mask & 1 for k in knots)
            geometry_ok = True
        result.update(
            origin_board_us=origin, first_tick=first_tick,
            submitted=len(submitted), completed=len(completed),
            down_reports=len(down), faults=faults,
            status='passed' if (geometry_ok and not host.failed and faults and set(faults) == {'1'} and
                                submitted.keys() == completed and
                                (bool(submitted) if use_timed else
                                 (not down if neutral_seconds else bool(down)))) else 'failed')
        return result
    except Exception as exc:
        result.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        cancel = host.cancel_packet()
        if cancel:
            try:
                # A concurrent foreground stop must not interrupt emergency cleanup.
                cancel_fd = getattr(port, 'cancel_fileno', port.fileno)
                os.write(cancel_fd(), b'\0' + cancel)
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
                **({'raw_lifts': raw_lifts, 'authored_gestures': [
                    dict(finger=g['finger'], onset_ms=float(g['onset_ms']),
                         times_ms=list(map(float, g['times_ms'])), xs=list(map(float, g['xs'])),
                         ys=list(map(float, g['ys']))) for g in timed_gestures],
                    'scheduled_windows': [dict(seq=c.seq, start_tick=c.start_tick,
                                               report_step_us=c.report_step_us, span_ticks=c.span_ticks,
                                               segments=[asdict(s) for s in c.segments])
                                          for c in timed_windows]} if use_timed else {}),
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
    parser.add_argument('--baud', type=int, choices=(1000000, 2000000))
    parser.add_argument('--trajectory', choices=('legacy', 'timed'), default='legacy')
    parser.add_argument('--report-step-us',type=int,choices=tuple(timed.PHYSICAL_VERSIONS),default=timed.STEP_US,
                        help='explicit physical cadence; 5000 requires the opt-in v3 firmware')
    parser.add_argument('--phase-ms', type=float, default=0.,
                        help='shift the routine against the 60 Hz grid, 0 to 16.6 ms')
    parser.add_argument('--reset', action='store_true', help='tap reset once and settle first')
    parser.add_argument('--evidence-output')
    parser.add_argument('--neutral-seconds', type=float, default=0., help='all-up diagnostic, at most 10 seconds; no reset or gameplay')
    args = parser.parse_args()
    import serial  # staged beside the rig's environment; not needed by the offline tests
    if not 0 <= args.phase_ms < 1000 / 60:
        parser.error('phase must be within one 60 Hz tick')
    baud = args.baud or (1000000 if args.trajectory == 'timed' else 2000000)
    with serial.Serial(args.port, baudrate=baud, timeout=0, write_timeout=0,
                       rtscts=False, dsrdtr=False) as port:
        time.sleep(.1)
        port.reset_input_buffer()
        try:
            print(json.dumps(run(port, phase_ms=args.phase_ms, reset=args.reset, trajectory=args.trajectory,
                                 evidence_path=args.evidence_output, neutral_seconds=args.neutral_seconds,
                                 report_step_us=args.report_step_us), sort_keys=True))
        except Exception as exc:
            print(json.dumps({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}))
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
