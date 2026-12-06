#!/usr/bin/env python3
"""Play the policy live on XR2 through the Pico: Wi-Fi MJPEG frames in, USB touches out.

A rough first loop (Explore). It reuses the BLE player's closed-loop Player and
swaps both ends: frames come from WDA's MJPEG stream over Wi-Fi instead of the
USB capture, and the planned touch states go to the Pico as ordinary 60 Hz
RESERVE/REPLACE plans over the Debug Probe. The model is fed the states it
planned, not the Pico's receipts; receipts are only saved. --measure sends a
few short presses instead and reports how long a touch takes to show up in the
frames. The operator judges what the clips show.
Run through scripts/ops/gui_run.
"""
import argparse
from collections import deque
import gc
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import socket
import threading
import time

import cv2
import numpy as np

from trueskate_ai.control import pico_link_protocol as link
from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.control.pico_transport import HostSession
from trueskate_ai.policy.execution_trace import NEUTRAL, Completion, Fault, Submission
from trueskate_ai.policy.pico_adapter import policy_knots

FRAME_S = 1 / 60
NEUTRAL_KNOT = motion.Knot(0, (0,) * 6)
RESET_KNOT = motion.Knot(1, (5000, 692, 0, 0, 0, 0))
UP_ROW = (0, 0, 0, 0, 0, 0, 0)


def load_script(name):
    path = Path(__file__).resolve().parents[1] / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MjpegReader:
    """The capture reader's interface over WDA's MJPEG stream: (arrival_s, index, RGB)."""

    def __init__(self, host, port=9100, keep=600):
        self.address = (host, port)
        self.frames = deque(maxlen=keep)
        self.lock, self.closed, self.error = threading.Lock(), threading.Event(), None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            with socket.create_connection(self.address, timeout=5) as sock:
                sock.sendall(b'GET / HTTP/1.1\r\nHost: xr2\r\n\r\n')
                sock.settimeout(1)
                buffer, index = bytearray(), 0
                while not self.stop.is_set():
                    try:
                        chunk = sock.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buffer.extend(chunk)
                    while True:
                        start = buffer.find(b'\xff\xd8')
                        end = buffer.find(b'\xff\xd9', start + 2) if start >= 0 else -1
                        if end < 0:
                            break
                        arrival = time.monotonic()
                        image = cv2.imdecode(np.frombuffer(bytes(buffer[start:end + 2]), np.uint8),
                                             cv2.IMREAD_COLOR)
                        del buffer[:end + 2]
                        if image is not None:
                            with self.lock:
                                self.frames.append((arrival, index, image[..., ::-1].copy()))
                            index += 1
        except Exception as exc:
            self.error = exc
        finally:
            self.closed.set()

    def latest(self):
        with self.lock:
            return self.frames[-1] if self.frames else None

    def since(self, t_s):
        with self.lock:
            return [f for f in self.frames if f[0] > t_s]


class PicoStream(threading.Thread):
    """One armed session that keeps the Pico's queue filled from state_fn(host_s) -> 7-column row."""

    def __init__(self, port, state_fn, *, lead_us=50_000, capacity=200_000):
        super().__init__(daemon=True)
        self.port, self.state_fn, self.lead_us = port, state_fn, lead_us
        self.host = HostSession(capacity=capacity)
        self.armed, self.stop_event, self.error = threading.Event(), threading.Event(), None
        self.reset_until = 0.
        self.error_at = None
        self.refusals = self.rejected = self.plans = 0
        self.origin = None
        self.sent = {}

    def host_s(self, tick):
        """Host monotonic seconds at which the board plays this tick (middle of the clock interval)."""
        clock = self.host.clock
        board_us = self.origin + tick * 1_000_000 // 60
        return (board_us - (clock.minimum_offset_us + clock.maximum_offset_us) // 2) / 1e6

    def knot(self, tick):
        at = self.host_s(tick)
        previous = self.sent.get(tick - 1, NEUTRAL)
        if at < self.reset_until:
            knot = RESET_KNOT if not previous[0][0] or previous[0][1:] == (5000, 692) else NEUTRAL_KNOT
        else:
            try:
                knot = policy_knots([self.state_fn(at)], previous)[0]
            except ValueError:       # would leave the usable region: lift for that tick
                self.refusals += 1
                knot = NEUTRAL_KNOT
        self.sent[tick] = tuple((bool(knot.mask >> i & 1), knot.coords[2 * i], knot.coords[2 * i + 1])
                                if knot.mask >> i & 1 else (False, 0, 0) for i in range(3))
        return knot

    def run(self):
        host, port = self.host, self.port
        outgoing, offset, incoming = deque([host.hello()]), 0, bytearray()
        pending = boundary = None
        seq = source = next_plan = 0
        cancelled, drained_at = False, 0
        try:
            while True:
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
                    data = os.read(port.fileno(), 4096)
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
                    response = host.receive(packet, received_at_host_us=time.monotonic_ns() // 1000)
                    if response is not None:
                        outgoing.append(response)
                    try:
                        link.decode(packet)
                    except ValueError:
                        reply = motion.decode(packet)
                        if not cancelled and (reply.kind != motion.Type.ACK or reply.flags & 1):
                            self.rejected += 1     # a late plan: the queue keeps what it had
                            boundary = None
                        pending = None
                if host.phase == 'neutral':
                    now = time.monotonic_ns() // 1000
                    self.origin = now + host.clock.minimum_offset_us - 50_000
                    outgoing.append(host.arm(origin_board_us=self.origin, now_host_us=now))
                if host.phase == 'armed' and not self.armed.is_set():
                    if now + host.clock.minimum_offset_us >= host.armed_device_us:
                        self.armed.set()
                if self.armed.is_set() and not cancelled and not outgoing and pending is None:
                    if not host.armed:
                        raise ValueError('executor disarmed')
                    if self.stop_event.is_set():
                        seq += 1
                        outgoing.append(host.command(motion.Command(motion.Type.CANCEL, host.session, seq)))
                        cancelled = True
                    elif boundary is not None:
                        plan = tuple(self.knot(t) for t in range(boundary, boundary + 12))
                        seq += 1
                        outgoing.append(host.command(motion.Command(
                            motion.Type.REPLACE, host.session, seq, source_us=source & 0xffffffff,
                            start_tick=boundary, expected_revision=host.revision, knots=plan)))
                        pending, boundary = 'REPLACE', None
                        self.plans += 1
                    elif now >= next_plan:
                        source = now + host.clock.minimum_offset_us
                        boundary = ((source - self.origin + self.lead_us) * 60 + 999_999) // 1_000_000
                        seq += 1
                        outgoing.append(host.command(motion.Command(
                            motion.Type.RESERVE, host.session, seq,
                            expected_revision=host.revision, frozen_tick=boundary)))
                        pending = 'RESERVE'
                        next_plan = now + 25_000
                if cancelled and host.phase == 'cancelled' and not outgoing:
                    drained_at = drained_at or now
                    if now - drained_at > 60_000:
                        break
                time.sleep(.0005)
        except Exception as exc:
            self.error, self.error_at = exc, time.monotonic()
            cancel = host.cancel_packet()
            if cancel:
                try:
                    os.write(port.fileno(), b'\0' + cancel)
                except OSError:
                    pass

    def reset_tap(self, seconds=.1):
        self.reset_until = time.monotonic() + self.lead_us / 1e6 + .05 + seconds

    def summary(self):
        receipts = [] if self.host.ledger is None else [row.receipt for row in self.host.ledger.events]
        submitted = {r.report_id for r in receipts if isinstance(r, Submission)}
        completed = {r.report_id for r in receipts if isinstance(r, Completion) and r.success}
        return dict(submitted=len(submitted), completed=len(completed & submitted),
                    down_reports=sum(1 for r in receipts if isinstance(r, Submission)
                                     and any(c[0] for c in r.state)),
                    faults=[r.reason for r in receipts if isinstance(r, Fault)],
                    plans=self.plans, rejected_plans=self.rejected, region_refusals=self.refusals,
                    error=None if self.error is None else f'{type(self.error).__name__}: {self.error}')

    def receipts(self):
        return [] if self.host.ledger is None else [
            {'kind': type(r.receipt).__name__, **asdict(r.receipt),
             'received_at_host_ns': r.received_at_host_ns} for r in self.host.ledger.events]


def open_stream(port, state_fn, lead_us):
    time.sleep(.25)                  # let the previous session's last replies arrive, then drop them
    port.reset_input_buffer()
    gc.collect()
    gc.disable()                     # a full collection stalled the Pico thread for 62 ms and tripped its 100 ms watchdog
    stream = PicoStream(port, state_fn, lead_us=lead_us)
    stream.start()
    if not stream.armed.wait(5):
        stream.stop_event.set()
        raise RuntimeError(f'Pico did not arm: {stream.error}')
    return stream


def close_stream(stream):
    stream.stop_event.set()
    stream.join(3)
    gc.enable()
    return stream.summary()


def save_video(frames, path):
    size = (frames[0].shape[1] // 2 * 2 + 2, frames[0].shape[0])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'avc1'), 60, size)
    for frame in frames:
        writer.write(cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_RGB2BGR))
    writer.release()


def stream_stats(reader, seconds=3.):
    start = time.monotonic()
    time.sleep(seconds)
    frames = reader.since(start)
    gaps = [b[0] - a[0] for a, b in zip(frames, frames[1:])]
    return dict(fps=round(len(frames) / seconds, 1), size=list(frames[0][2].shape[1::-1]) if frames else None,
                longest_gap_ms=round(max(gaps, default=0) * 1000),
                median_gap_ms=round(float(np.median(gaps)) * 1000, 1) if gaps else None)


def measure(port, reader, live, lead_us, taps, event, out):
    """Short pushes in the play area; delay = planned touch-down time -> first frame with touch glow."""
    press = {'from': 0., 'to': 0.}

    def state(at):
        if not press['from'] <= at < press['to']:
            return UP_ROW
        f = (at - press['from']) / (press['to'] - press['from'])
        return (1, .80, .27 + .40 * f, 0, 0, 0, 0)

    stream = open_stream(port, state, lead_us)
    delays = []
    try:
        for index in range(taps):
            time.sleep(1.5)
            start = time.monotonic() + lead_us / 1e6 + .1
            press.update({'from': start, 'to': start + .15})
            time.sleep(lead_us / 1e6 + .1 + .8)
            frames = reader.since(start - .1)
            glow = [live.glow_pixels(f[2]) for f in frames]
            base = max(glow[:2], default=0)
            seen = next((f[0] for f, g in zip(frames, glow) if g > base + 15), None)
            delays.append(None if seen is None else round((seen - start) * 1000, 1))
            event('press', index=index, delay_ms=delays[-1], glow_before=base, glow_max=max(glow, default=0),
                  frames=len(frames))
            if index == 0 and frames:
                best = frames[int(np.argmax(glow))][2]
                cv2.imwrite(str(out / 'press-0-max-glow.jpg'), cv2.cvtColor(best, cv2.COLOR_RGB2BGR))
    finally:
        summary = close_stream(stream)
    good = [d for d in delays if d is not None]
    return dict(delays_ms=delays, median_ms=float(np.median(good)) if good else None, pico=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--port', required=True, help='Debug Probe UART serial device')
    parser.add_argument('--baud', type=int, default=1_000_000)
    parser.add_argument('--tunnel-python', required=True)
    parser.add_argument('--phone-ip')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--episode-seconds', type=float, default=6.)
    parser.add_argument('--settle-seconds', type=float, default=3.)
    parser.add_argument('--command-delay', type=float, default=.1,
                        help='seconds from a touch report to its effect showing in the frames')
    parser.add_argument('--lead-ms', type=float, default=50., help='how far ahead plans are queued on the Pico')
    parser.add_argument('--mjpeg-fps', type=int, default=60)
    parser.add_argument('--mjpeg-quality', type=int, default=40)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--measure', type=int, default=0, help='send this many test presses instead of playing')
    args = parser.parse_args()
    if not args.measure and not args.checkpoint:
        parser.error('--checkpoint required unless --measure')
    import serial
    import sys
    sys.setswitchinterval(.001)      # let the Pico thread in between the planner's Python steps
    record = load_script('ops/record_pico_kickflips.py')
    live = load_script('policy/play_chunk_live.py')
    from trueskate_ai.policy.live_guard import gameplay_visible
    args.out.mkdir(parents=True, exist_ok=False)
    log = (args.out / 'events.jsonl').open('a')

    def event(name, **details):
        row = {'event': name, 't': round(time.time(), 3), **details}
        log.write(json.dumps(row) + '\n')
        log.flush()
        print(json.dumps(row), flush=True)

    lead_us = round(args.lead_ms * 1000)
    summary = dict(args={k: str(v) for k, v in vars(args).items()}, episodes=[])
    reader = None
    try:
        if not args.measure:
            import torch
            from trueskate_ai.policy.chunk_player import Player, to_fingers
            from trueskate_ai.policy.plan_policy import load_any
            torch.set_num_threads(2)
            model, meta = load_any(args.checkpoint)
            max_chunks = meta.get('max_chunks')
            chunk = model.cfg.chunk
            if not max_chunks or args.episode_seconds / (chunk * FRAME_S) > max_chunks:
                raise RuntimeError('episode longer than the trained context')
            player = Player(model, meta['lag'], command_delay_s=args.command_delay,
                            max_chunks=max_chunks, seed=args.seed)
        with record.phone_session(args.out, args.tunnel_python, args.phone_ip, event) as (ready, phone, base), \
                serial.Serial(args.port, baudrate=args.baud, timeout=0, write_timeout=0,
                              rtscts=False, dsrdtr=False) as port:
            time.sleep(.1)
            port.reset_input_buffer()
            record.http(base + '/appium/settings', {'settings': {
                'mjpegServerFramerate': args.mjpeg_fps, 'mjpegScalingFactor': 25,
                'mjpegServerScreenshotQuality': args.mjpeg_quality}})
            reader = MjpegReader(ready['host']).start()
            start = time.monotonic()
            while reader.latest() is None:
                if time.monotonic() - start > 10:
                    raise RuntimeError(f'no live video: {reader.error}')
                time.sleep(.05)
            stats = stream_stats(reader)
            event('video', **stats)
            summary['video'] = stats
            if not gameplay_visible(reader.latest()[2]):
                cv2.imwrite(str(args.out / 'not-visible.jpg'), cv2.cvtColor(reader.latest()[2], cv2.COLOR_RGB2BGR))
                raise RuntimeError('True Skate gameplay not on screen; no touches sent')
            if args.measure:
                summary['measure'] = measure(port, reader, live, lead_us, args.measure, event, args.out)
                event('measured', **{k: v for k, v in summary['measure'].items()})
                return 0
            for episode in range(args.episodes):
                player.reset()
                playing = {'on': False}

                def state(at):
                    if not playing['on']:
                        return UP_ROW
                    fingers, spin = to_fingers(player.timeline.at(at + args.command_delay))
                    return (*fingers[0], *fingers[1], int(spin))

                stream = open_stream(port, state, lead_us)
                stop_reason, played_until = None, time.monotonic()
                frames, late, glow, planned_down, ticks = [], 0, 0, 0, []
                try:
                    stream.reset_tap()
                    time.sleep(args.settle_seconds)
                    settled = live.wait_settled(reader)
                    if not live.visible_within(reader, live.RESET_GRACE_S):
                        stop_reason = 'True Skate not on screen after reset'
                    playing['on'] = stop_reason is None
                    begin = time.monotonic()
                    next_tick, last_guard = begin, 0.
                    while playing['on'] and time.monotonic() - begin < args.episode_seconds:
                        now = time.monotonic()
                        if now < next_tick:
                            time.sleep(next_tick - now)
                            continue
                        if now - next_tick > 2 * FRAME_S:
                            late += 1
                            next_tick = now
                        latest = reader.latest()
                        ticks.append((next_tick, len(ticks), latest[2]))
                        frames.append(latest[2])
                        planned_down += player.timeline.at(next_tick)[0] > .5
                        glow += live.glow_pixels(latest[2]) > 15
                        next_tick += FRAME_S
                        if len(ticks) % chunk == 0:
                            player.decide(ticks[-chunk:])
                        if stream.error or not stream.is_alive():
                            stop_reason = f'Pico stream stopped: {stream.error}'
                        elif reader.closed.is_set():
                            stop_reason = f'video closed: {reader.error}'
                        elif now - latest[0] > 1.:
                            stop_reason = 'video stalled for over a second'
                        elif now - last_guard > .25:
                            last_guard = now
                            if not gameplay_visible(latest[2]):
                                stop_reason = 'True Skate not on screen'
                        if not stop_reason and planned_down >= live.DEAD_INPUT_FRAMES and glow == 0:
                            stop_reason = f'no touch glow on {planned_down} planned touch frames'
                        if stop_reason:
                            break
                    played_until = time.monotonic()
                    playing['on'] = False
                    tail = time.monotonic()
                    while time.monotonic() - tail < 2.5:      # keep filming the outcome
                        time.sleep(FRAME_S)
                        frames.append(reader.latest()[2])
                finally:
                    pico = close_stream(stream)
                name = f'episode-{episode:02d}'
                if frames:
                    save_video(frames, args.out / f'{name}.mp4')
                (args.out / f'{name}-decisions.json').write_text(json.dumps(player.decisions))
                (args.out / f'{name}-receipts.json').write_text(json.dumps(stream.receipts()))
                infer = [d['infer_ms'] for d in player.decisions]
                unique = len({id(f) for f in frames})
                row = dict(episode=episode, settled_s=settled, ticks=len(ticks), late_skips=late,
                           decisions=len(player.decisions), repeated_frame_share=round(1 - unique / max(len(frames), 1), 2),
                           planned_down_frames=int(planned_down), glow_frames=int(glow),
                           infer_ms_p50=float(np.median(infer)) if infer else None,
                           infer_ms_max=max(infer, default=None), stop_reason=stop_reason, pico=pico,
                           pico_stopped_after_play_s=None if stream.error_at is None else round(stream.error_at - played_until, 2))
                summary['episodes'].append(row)
                event('episode', **row)
                if stop_reason:
                    break
            return 0
    except Exception as exc:
        event('stopped', error=f'{type(exc).__name__}: {exc}')
        summary['error'] = f'{type(exc).__name__}: {exc}'
        return 1
    finally:
        if reader is not None:
            reader.stop.set()
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=1))
        event('finished')


if __name__ == '__main__':
    raise SystemExit(main())
