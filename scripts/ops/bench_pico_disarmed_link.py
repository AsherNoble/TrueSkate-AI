#!/usr/bin/env python3
"""Bounded HELLO/PING-only bridge diagnostic. Never ARM or send motion.

Host baud may differ from the bridge's Pico-side baud. A clean result does not
establish execution-receipt bandwidth, USB scheduling or phone outcomes.
"""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import secrets
import time

from trueskate_ai.control import pico_link_protocol as link
from trueskate_ai.control.pico_transport import ClockBounds


class Probe:
    """Accept only matching disarmed replies, retaining every byte for evidence."""
    def __init__(self, nonce):
        self.nonce = nonce
        self.receiver = link.Receiver()
        self.boot = None
        self.pending = {}
        self.replies = []
        self.raw = bytearray()
        self.challenge_seen = False
        self.next_seq = 2

    def hello(self):
        return link.encode(link.Message(link.Type.HELLO, seq=1, host_nonce=self.nonce))

    def ping(self, now_us):
        if self.boot is None:
            raise ValueError('challenge required')
        if len(self.pending) >= 32:
            raise ValueError('at most32 pending disarmed pings')
        seq = self.next_seq
        self.next_seq += 1
        self.pending[seq] = now_us
        return link.encode(link.Message(link.Type.PING, seq=seq,
            host_nonce=self.nonce, boot_challenge=self.boot, host_tx_us=now_us))

    def feed(self, data, now_us):
        self.raw.extend(data)
        for result in self.receiver.feed(data):
            if result.error:
                raise ValueError('corrupt response: '+result.error)
            m = result.message
            if m.host_nonce != self.nonce:
                raise ValueError('unexpected nonce')
            if m.kind == link.Type.CHALLENGE:
                if self.challenge_seen or m.seq != 1 or not m.session:
                    raise ValueError('unexpected challenge')
                self.boot = m.boot_challenge
                self.challenge_seen = True
            elif m.kind == link.Type.PONG:
                if (m.session or m.boot_challenge != self.boot or
                    m.seq not in self.pending or m.host_tx_us != self.pending[m.seq]):
                    raise ValueError('unexpected, duplicate or mismatched pong')
                bounds = ClockBounds.from_exchange(m.host_tx_us, m.device_rx_us,
                                                   m.device_tx_us, now_us)
                self.replies.append({'seq':m.seq, 'clock':asdict(bounds),
                    'clock_width_us':bounds.width_us,
                    'eligible_for_existing_10ms_clock_gate':bounds.width_us <= 10_000})
                del self.pending[m.seq]
            else:
                raise ValueError('unexpected response type; no execution authorized')


def validate_clock_progress(replies):
    """Reject a stopped/inconsistent board clock, even if individual RTTs pass.

Over this short preflight, the exchanges must admit a common clock offset.
This is a liveness check, not a long-recording clock-drift calibration.
"""
    if len(replies) < 5:
        raise ValueError('at least five spaced clock replies required')
    clocks = [row['clock'] for row in replies]
    host_span = clocks[-1]['measured_at_host_us'] - clocks[0]['measured_at_host_us']
    if host_span < 50_000:
        raise ValueError('clock-progress check must span at least 50 ms')
    if any(row['clock_width_us'] > 10_000 for row in replies):
        raise ValueError('clock-progress check exceeds existing 10 ms uncertainty gate')
    lo = max(c['minimum_offset_us'] for c in clocks)
    hi = min(c['maximum_offset_us'] for c in clocks)
    board_times = [c['measured_at_host_us'] + c['minimum_offset_us'] for c in clocks]
    if any(b <= a for a, b in zip(board_times, board_times[1:])) or lo > hi:
        raise ValueError('board clock stopped or inconsistent across spaced replies')
    return {'host_span_us': host_span, 'board_span_us': board_times[-1]-board_times[0],
            'offset_intersection_width_us': hi-lo}


def run(port, *, mode, count, output, receive_port=None, require_clock_progress=False):
    if mode not in ('burst', 'paced', 'read-pause') or not 1 <= count <= 320:
        raise ValueError('bounded mode/count required')
    if mode != 'paced' and count > 32:
        raise ValueError('burst must fit32 pending pings')
    if require_clock_progress and (mode != 'paced' or count < 5):
        raise ValueError('clock progress requires at least five paced pings')
    probe = Probe(secrets.randbits(64) or 1)
    began = time.monotonic()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = {'mode':mode,'requested':count,'armed':False,'status':'failed',
               'app_read_pause_s':.25 if mode == 'read-pause' else 0,
               'split_telemetry':receive_port is not None}
    reader=port if receive_port is None else receive_port

    def read():
        data = reader.read(512)
        if data:
            probe.feed(data, time.monotonic_ns()//1000)

    def write(wire):
        # Only these two independently decoded types may reach the wire.
        messages = link.Receiver().feed(wire)
        if (not wire.endswith(b'\0') or not messages or any(r.error or
                r.message.kind not in (link.Type.HELLO,link.Type.PING) for r in messages)):
            raise ValueError('diagnostic cannot send ARM or motion')
        offset = 0
        deadline = time.monotonic()+1
        while offset < len(wire):
            if time.monotonic() > deadline:
                raise TimeoutError('disarmed write timeout')
            n = port.write(wire[offset:offset+32])
            offset += n
            if not n:
                time.sleep(.0005)

    try:
        write(probe.hello())
        deadline = began+2
        while probe.boot is None:
            if time.monotonic() > deadline:
                raise TimeoutError('no disarmed challenge')
            read()
            time.sleep(.0005)
        start = time.monotonic()
        sent = 0
        # Suppress application reads throughout the burst, then another250ms.
        # This is not a claim that the OS stops fetching USB packets.
        pause_until = float('inf') if mode == 'read-pause' else 0
        deadline = start+8
        if mode != 'paced':
            # Coalesce packets without application sleeps or interleaved reads:
            # a paced request/response loop can conceal burst-sensitive loss.
            write(b''.join(probe.ping(time.monotonic_ns()//1000) for _ in range(count)))
            sent = count
            if mode == 'read-pause':
                pause_until = time.monotonic()+.25
        while sent < count or probe.pending:
            now = time.monotonic()
            if now > deadline:
                raise TimeoutError('missing disarmed responses')
            due = mode != 'paced' or now >= start+sent/80
            if sent < count and len(probe.pending) < 32 and due:
                write(probe.ping(time.monotonic_ns()//1000))
                sent += 1
                if sent == count and mode == 'read-pause':
                    pause_until = time.monotonic()+.25
            if now >= pause_until:
                read()
            time.sleep(.0002)
        expected_bytes = 53+60*count
        if len(probe.raw) != expected_bytes:
            raise ValueError('response byte count mismatch')
        if require_clock_progress:
            summary['clock_progress'] = validate_clock_progress(probe.replies)
        summary.update(status='passed',received=len(probe.replies),boot_challenge=probe.boot,
            response_bytes=len(probe.raw),expected_bytes=expected_bytes,
            elapsed_s=round(time.monotonic()-began,4))
        return summary
    except Exception as exc:
        summary['error'] = type(exc).__name__+': '+str(exc)
        raise
    finally:
        output.with_suffix('.bin').write_bytes(probe.raw)
        output.write_text(json.dumps({'summary':summary,'pending':probe.pending,
            'replies':probe.replies},indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',required=True)
    parser.add_argument('--baud',type=int,choices=(115200,2000000),required=True)
    parser.add_argument('--mode',choices=('burst','paced','read-pause'),required=True)
    parser.add_argument('--count',type=int,default=32)
    parser.add_argument('--output',required=True)
    parser.add_argument('--receive-port',help='Mac-only Pico native CDC diagnostic receipt port')
    args = parser.parse_args()
    import serial
    with ExitStack() as stack:
        port=stack.enter_context(serial.Serial(args.port,baudrate=args.baud,timeout=0,write_timeout=0,
                       rtscts=False,dsrdtr=False,exclusive=True))
        receiver=None
        if args.receive_port:
            if args.receive_port==args.port:raise ValueError('split diagnostic needs distinct ports')
            receiver=stack.enter_context(serial.Serial(args.receive_port,baudrate=115200,
                timeout=0,write_timeout=0,rtscts=False,dsrdtr=False,exclusive=True))
        time.sleep(1)
        port.reset_input_buffer()
        if receiver is not None:receiver.reset_input_buffer()
        print(json.dumps(run(port,mode=args.mode,count=args.count,output=args.output,receive_port=receiver)))


if __name__ == '__main__':
    main()
