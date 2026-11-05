#!/usr/bin/env python3
"""Bounded UART clock or all-UP Mac-host bench. Never flashes or launches a model.

Pico USB must be attached to the test Mac, not a phone. ESP32 bridge USB supplies
serial. Default is handshake/clock only; --all-up explicitly arms a short neutral
sequence and cancels. Evidence is stdout JSON; no video-effect delay is inferred.
"""
import argparse
from collections import deque
from dataclasses import asdict
from pathlib import Path
import json
import os
import time

from trueskate_ai.control import pico_link_protocol as link
from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.control.pico_transport import HostSession


def run(port, *, all_up=False, duration=5., evidence_path=None):
    if not 0 < duration <= 10:
        raise ValueError('bench duration must be in (0,10] seconds')
    host=HostSession()
    outgoing=deque([host.hello()]);offset=0
    incoming=bytearray()
    began=time.monotonic();deadline=began+duration
    armed_at=None;cancelled=False;admitted=False
    submitted=completed=0
    result={}
    try:
        while time.monotonic()<deadline:
            now=time.monotonic_ns()//1000
            if outgoing:
                try: n=os.write(port.fileno(),outgoing[0][offset:offset+32])
                except BlockingIOError: n=0
                offset+=n
                if offset==len(outgoing[0]):outgoing.popleft();offset=0
            try:data=os.read(port.fileno(),256)
            except BlockingIOError:data=b''
            for byte in data:
                if byte:
                    if len(incoming)>=link.MAX_ENCODED:
                        raise ValueError('oversized incoming frame; session stopped')
                    incoming.append(byte)
                    continue
                if not incoming:continue
                packet=bytes(incoming);incoming.clear()
                response=host.receive(packet,received_at_host_us=time.monotonic_ns()//1000)
                if response is not None:outgoing.append(response)
                try: message=link.decode(packet)
                except ValueError:
                    reply=motion.decode(packet)
                    if not cancelled and (reply.kind!=motion.Type.ACK or reply.flags & 1):
                        raise ValueError('neutral plan was not admitted')
                    admitted |= reply.kind==motion.Type.ACK and not cancelled
                else:
                    if message.kind==link.Type.EVENT:
                        submitted+=message.event.kind==link.EventKind.SUBMITTED
                        completed+=message.event.kind==link.EventKind.COMPLETE
            if host.phase=='neutral':
                result['clock_offset_interval_us']=[host.clock.minimum_offset_us,host.clock.maximum_offset_us]
                result['clock_interval_width_us']=host.clock.width_us
                if not all_up:break
                # Explicit conservative lower bound; not a measured point estimate.
                now=time.monotonic_ns()//1000
                origin=now+host.clock.minimum_offset_us-50_000
                outgoing.append(host.arm(origin_board_us=origin,now_host_us=now))
            if host.phase=='armed' and armed_at is None:
                now=time.monotonic_ns()//1000
                source=now+host.clock.minimum_offset_us
                # Even the conservative source bound must follow the ARM epoch.
                if source < host.armed_device_us:
                    time.sleep(.0005)
                    continue
                armed_at=now
                plan=motion.Command(motion.Type.REPLACE,host.session,1,source_us=source&0xffffffff,
                    start_tick=6,expected_revision=1,
                    knots=(motion.Knot(0,(0,0,0,0,0,0)),)*5)
                outgoing.append(host.command(plan))
            if armed_at is not None and now-armed_at>=75_000 and not cancelled:
                # No queued plan bytes may follow CANCEL. A partly written packet
                # must complete first; bounded one-credit admission is already sent.
                if outgoing:continue
                outgoing.append(host.command(motion.Command(motion.Type.CANCEL,host.session,2)))
                cancelled=True
            if cancelled and host.phase=='cancelled' and not outgoing and now-armed_at>=120_000:
                break
            time.sleep(.0005)
        else:
            raise TimeoutError('bounded bench deadline expired')
        if all_up and (not admitted or not submitted or submitted!=completed or host.armed):
            raise ValueError('all-UP receipts/admission incomplete')
        result.update(mode='all-up' if all_up else 'clock-only',submitted=submitted,completed=completed,
                      elapsed_s=round(time.monotonic()-began,3),phone_effect_measured=False)
        return result
    finally:
        cancel=host.cancel_packet()
        if cancel:
            # Separate delimiter abandons any partial frame. Watchdog remains the
            # fallback if the OS/link cannot accept cancellation during teardown.
            try:os.write(port.fileno(),b'\0'+cancel)
            except OSError:pass
        if evidence_path is not None:
            output=Path(evidence_path)
            output.parent.mkdir(parents=True,exist_ok=True)
            receipts=[] if host.ledger is None else [
                {'kind':type(r.receipt).__name__,**asdict(r.receipt),
                 'received_at_host_ns':r.received_at_host_ns} for r in host.ledger.events]
            output.write_text(json.dumps({'phase':host.phase,'failed':host.failed,
                'clock':None if host.clock is None else asdict(host.clock),
                'execution_receipts':receipts,'summary':result},indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',required=True,help='ESP32 bridge serial device; Pico USB stays on Mac')
    parser.add_argument('--all-up',action='store_true',help='explicitly arm a short neutral queue; never down contacts')
    parser.add_argument('--duration',type=float,default=5.)
    parser.add_argument('--evidence-output',help='write receipt evidence even if the bounded test fails')
    args=parser.parse_args()
    import serial
    with serial.Serial(args.port,baudrate=2_000_000,timeout=0,write_timeout=0,
                       rtscts=False,dsrdtr=False) as port:
        # ESP32 USB UART adapters can reset the board on port-open. Allow one
        # bounded boot interval, then discard boot-ROM diagnostics before HELLO.
        time.sleep(1.)
        port.reset_input_buffer()
        print(json.dumps(run(port,all_up=args.all_up,duration=args.duration,evidence_path=args.evidence_output),sort_keys=True))


if __name__=='__main__':main()
