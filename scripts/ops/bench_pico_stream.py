#!/usr/bin/env python3
"""Bounded UART clock or all-UP Mac-host bench. Never flashes or launches a model.

Pico USB must be attached to the test Mac, not a phone. ESP32 bridge USB supplies
serial. Default is handshake/clock only; --all-up explicitly arms a short neutral
sequence and cancels. Evidence is stdout JSON; no video-effect delay is inferred.
On the rig, launch through scripts/ops/gui_run: SSH timer coalescing can dominate
clock bounds. Baud must match the bridge host profile; raw receipts do not fit115200.
"""
import argparse
from contextlib import ExitStack
from collections import deque
from dataclasses import asdict
from pathlib import Path
import json
import os
import time

from trueskate_ai.control import pico_link_protocol as link
from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.control.pico_transport import HostSession
from trueskate_ai.policy.execution_trace import Completion, Fault, Submission


def require_all_up_outcome(host, *, admitted, cancelled):
    """Validate device evidence, not just equal wire counters or a cancel ACK."""
    if host.failed or host.armed or host.phase != 'cancelled' or not admitted or not cancelled or host.ledger is None:
        raise ValueError('all-UP admission/cancellation incomplete or session failed')
    receipts = [row.receipt for row in host.ledger.events]
    faults = [row for row in receipts if isinstance(row, Fault)]
    if not faults or any(row.reason != '1' for row in faults):
        raise ValueError('all-UP device fault is not the expected explicit cancellation')
    submitted = {row.report_id: row for row in receipts if isinstance(row, Submission)}
    completed = {row.report_id: row for row in receipts if isinstance(row, Completion)}
    if not submitted or submitted.keys() != completed.keys():
        raise ValueError('all-UP submission/completion identities do not match')
    if any(any(contact[0] for contact in row.state) for row in submitted.values()):
        raise ValueError('all-UP receipt contains a down contact')
    if any(not row.success for row in completed.values()):
        raise ValueError('all-UP transfer did not complete successfully')
    return len(submitted), len(completed)


def run(port, *, all_up=False, duration=5., evidence_path=None, receive_port=None,
        neutral_load_seconds=0.):
    if not 0 < duration <= 10:
        raise ValueError('bench duration must be in (0,10] seconds')
    if neutral_load_seconds and (not all_up or not .1 <= neutral_load_seconds <= 3 or
                                 duration < neutral_load_seconds+1):
        raise ValueError('neutral load needs explicit all-UP,0.1–3s and1s teardown budget')
    host=HostSession()
    outgoing=deque([host.hello()]);offset=0
    incoming=bytearray()
    began=time.monotonic();deadline=began+duration
    armed_at=None;cancelled=False;admitted=False
    submitted=completed=0
    result={'status':'failed'}
    command_seq=0;pending_kind=None;boundary=None;decision_source=0;next_decision=0
    plan_acks=reserve_acks=0
    reader=port if receive_port is None else receive_port
    try:
        while time.monotonic()<deadline:
            now=time.monotonic_ns()//1000
            if outgoing:
                # One bounded packet/credit; do not insert a host sleep between
                # arbitrary32B fragments of a44B clock request. OS short writes
                # still retain their suffix. Firmware separately budgets ingress.
                try: n=os.write(port.fileno(),outgoing[0][offset:offset+link.MAX_WIRE])
                except BlockingIOError: n=0
                offset+=n
                if offset==len(outgoing[0]):outgoing.popleft();offset=0
            try:data=os.read(reader.fileno(),1024)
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
                    if not cancelled and pending_kind==motion.Type.REPLACE:
                        admitted=True;plan_acks+=1
                    elif not cancelled and pending_kind==motion.Type.RESERVE:
                        reserve_acks+=1
                    pending_kind=None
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
                if not neutral_load_seconds:
                    command_seq+=1
                    plan=motion.Command(motion.Type.REPLACE,host.session,command_seq,source_us=source&0xffffffff,
                        start_tick=6,expected_revision=1,
                        knots=(motion.Knot(0,(0,0,0,0,0,0)),)*5)
                    outgoing.append(host.command(plan));pending_kind=motion.Type.REPLACE
            stop_us=round(neutral_load_seconds*1e6) if neutral_load_seconds else 75_000
            if (neutral_load_seconds and armed_at is not None and not cancelled and
                now-armed_at<stop_us and not outgoing and pending_kind is None):
                if not host.armed:raise ValueError('executor disarmed under neutral load')
                if boundary is not None:
                    command_seq+=1
                    plan=motion.Command(motion.Type.REPLACE,host.session,command_seq,
                        source_us=decision_source&0xffffffff,start_tick=boundary,
                        expected_revision=host.revision,
                        knots=(motion.Knot(0,(0,0,0,0,0,0)),)*12)
                    outgoing.append(host.command(plan));pending_kind=motion.Type.REPLACE
                    boundary=None
                elif now>=next_decision:
                    decision_source=now+host.clock.minimum_offset_us
                    boundary=((decision_source-origin+100_000)*60+999_999)//1_000_000
                    command_seq+=1
                    reserve=motion.Command(motion.Type.RESERVE,host.session,command_seq,
                        expected_revision=host.revision,frozen_tick=boundary)
                    outgoing.append(host.command(reserve));pending_kind=motion.Type.RESERVE
                    next_decision=now+50_000
            if armed_at is not None and now-armed_at>=stop_us and not cancelled:
                # No queued plan bytes may follow CANCEL. A partly written packet
                # must complete first; bounded one-credit admission is already sent.
                if outgoing or pending_kind is not None:continue
                command_seq+=1
                outgoing.append(host.command(motion.Command(motion.Type.CANCEL,host.session,command_seq)))
                cancelled=True
            if cancelled and host.phase=='cancelled' and not outgoing and now-armed_at>=stop_us+45_000:
                break
            time.sleep(.0005)
        else:
            raise TimeoutError('bounded bench deadline expired')
        if all_up:
            submitted,completed=require_all_up_outcome(host,admitted=admitted,cancelled=cancelled)
        result.update(mode='all-up' if all_up else 'clock-only',submitted=submitted,completed=completed,
                      elapsed_s=round(time.monotonic()-began,3),phone_effect_measured=False,
                      split_telemetry=receive_port is not None,neutral_load_seconds=neutral_load_seconds,
                      plan_acks=plan_acks,reserve_acks=reserve_acks,status='passed')
        return result
    except Exception as exc:
        result.update(error_type=type(exc).__name__,error=str(exc))
        raise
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
    parser.add_argument('--baud',type=int,choices=(115200,2000000),default=2000000,
                        help='must match bridge host UART;115200 is clock-only until compact firmware exists')
    parser.add_argument('--all-up',action='store_true',help='explicitly arm a short neutral queue; never down contacts')
    parser.add_argument('--duration',type=float,default=5.)
    parser.add_argument('--evidence-output',help='write receipt evidence even if the bounded test fails')
    parser.add_argument('--receive-port',help='Mac-only CDC diagnostic image: native Pico receipt port; commands still use --port')
    parser.add_argument('--neutral-load-seconds',type=float,default=0.,help='with --all-up,0.1–3s of20Hz reserve/replace neutral plans')
    args=parser.parse_args()
    import serial
    with ExitStack() as stack:
        port=stack.enter_context(serial.Serial(args.port,baudrate=args.baud,timeout=0,write_timeout=0,
                       rtscts=False,dsrdtr=False,exclusive=True))
        receiver=None
        if args.receive_port:
            if args.receive_port==args.port:raise ValueError('split diagnostic requires distinct ports')
            receiver=stack.enter_context(serial.Serial(args.receive_port,baudrate=115200,
                timeout=0,write_timeout=0,rtscts=False,dsrdtr=False,exclusive=True))
        # ESP32 USB UART adapters can reset the board on port-open. Allow one
        # bounded boot interval, then discard boot-ROM diagnostics before HELLO.
        time.sleep(1.)
        port.reset_input_buffer()
        if receiver is not None:receiver.reset_input_buffer()
        print(json.dumps(run(port,all_up=args.all_up,duration=args.duration,
            evidence_path=args.evidence_output,receive_port=receiver,
            neutral_load_seconds=args.neutral_load_seconds),sort_keys=True))


if __name__=='__main__':main()
