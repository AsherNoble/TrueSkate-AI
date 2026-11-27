"""Session gate and host consumer across real compiled runtime wire packets."""
from pathlib import Path
import shutil
import subprocess
import struct

import pytest

from trueskate_ai.control import pico_link_protocol as link
from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.control.pico_transport import ClockBounds, HostSession
from trueskate_ai.model2.execution_trace import Completion, Fault, Submission

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    binary=tmp_path_factory.mktemp('pico-runtime')/'runtime'
    build=subprocess.run([shutil.which('c++'),'-std=c++17','-Wall','-Wextra','-Werror','-pedantic',
                          '-I',str(ROOT),str(ROOT/'tests/fixtures/pico_stream_runtime.cpp'),'-o',str(binary)],
                         capture_output=True,text=True)
    assert build.returncode==0,build.stderr
    def run(operations):
        result=subprocess.run([str(binary)],input='\n'.join(operations)+'\n',capture_output=True,text=True,timeout=5)
        assert result.returncode==0,result.stderr
        return result.stdout.splitlines()
    run.binary=binary
    return run

def feed(m,now=1_000_000):
    wire=motion.encode(m) if isinstance(m,motion.Command) else link.encode(m)
    return f'feed {now} {wire.hex()}'

def handshake(neutral=True,arm_time=1_004_000,**arm_kw):
    base=dict(session=12345,seq=3,host_nonce=99,boot_challenge=12345,origin_us=920000)
    base.update(arm_kw)
    return (['neutral 999999'] if neutral else [])+[
        'service 1000000',feed(link.Message(link.Type.HELLO,seq=1,host_nonce=99)),
        feed(link.Message(link.Type.PING,seq=2,host_nonce=99,boot_challenge=12345,host_tx_us=1_001_000),1_002_000),
        feed(link.Message(link.Type.ARM,**base),arm_time),'service '+str(arm_time)]

def packets(rows):
    result=[]
    for row in rows:
        if row.startswith('wire '):
            raw=bytes.fromhex(row.split()[1])[:-1]
            try: result.append(link.decode(raw))
            except ValueError: result.append(motion.decode(raw))
    return result

def test_real_runtime_handshake_reports_and_host_ledger(runtime):
    rows=runtime(handshake()+[
        feed(motion.Command(motion.Type.REPLACE,12345,1,source_us=1_004_000,start_tick=6,
                            expected_revision=1,knots=(motion.Knot(1,(3000,5000,0,0,0,0)),
                                                      motion.Knot(0,(0,0,0,0,0,0)))),1_005_000),
        'service 1020000','service 1022000',
        feed(motion.Command(motion.Type.CANCEL,12345,2),1_023_000),'service 1024000'])
    decoded=packets(rows)
    host=HostSession(nonce=99);host.hello()
    challenge=next(m for m in decoded if m.kind==link.Type.CHALLENGE)
    host.receive(link.encode(challenge)[:-1],received_at_host_us=1_001_000)
    pong=next(m for m in decoded if m.kind==link.Type.PONG)
    host.receive(link.encode(pong)[:-1],received_at_host_us=1_003_000)
    host.arm(origin_board_us=920000,now_host_us=1_003_000)
    armed=next(m for m in decoded if m.kind==link.Type.ARMED)
    host.receive(link.encode(armed)[:-1],received_at_host_us=1_004_100)
    for m in decoded:
        if isinstance(m,link.Message) and m.kind==link.Type.EVENT:
            host.receive(link.encode(m)[:-1],received_at_host_us=max(1_004_100,m.event.timestamp_us+100))
    events=[r.receipt for r in host.ledger.events]
    assert any(isinstance(e,Submission) and e.state[0][0] for e in events)
    assert any(isinstance(e,Completion) for e in events)
    assert any(isinstance(e,Fault) for e in events)
    assert not host.armed

@pytest.mark.parametrize('kw',[{'neutral':False},{'boot_challenge':54321},{'host_nonce':100},
                               {'session':12346},{'arm_time':3_003_000}])
def test_arm_rejects_unconfirmed_or_stale_authority(runtime,kw):
    rows=runtime(handshake(**kw))
    assert not any(m.kind==link.Type.ARMED for m in packets(rows))
    assert rows[-1].split()[1]=='0'

def test_replayed_arm_cannot_rearm_after_cancel(runtime):
    rows=runtime(handshake()+[feed(motion.Command(motion.Type.CANCEL,12345,1),1_005_000),
                            'service 1005000',*handshake()[2:]])
    assert sum(m.kind==link.Type.ARMED for m in packets(rows))==1

def test_stalled_uart_tx_and_rx_overflow_disarm(runtime):
    rows=runtime(handshake()+['holdtx 1005000',
        feed(link.Message(link.Type.PING,seq=9,host_nonce=99,boot_challenge=12345),1_006_000),
        'overflow 1007000','service 1007000'])
    assert rows[-1].split()[1]=='0'
    # Queue an admission reply without draining, then stall beyond20ms.
    # runtime fixture holdtx drains no data; Armed event is enough pending telemetry.
    rows=runtime(handshake()[:-1]+['holdtx 1004000','holdtx 1025000','service 1025000'])
    assert rows[-1].split()[1]=='0'

def test_asymmetric_clock_interval():
    bounds=ClockBounds.from_exchange(1000,6100,6120,1500)
    assert (bounds.minimum_offset_us,bounds.maximum_offset_us)==(4620,5100)
    assert bounds.width_us==480
    with pytest.raises(ValueError):ClockBounds.from_exchange(1000,6100,6120,1001)

def armed_host():
    h=HostSession(nonce=99);h.hello()
    h.receive(link.encode(link.Message(link.Type.CHALLENGE,session=12345,seq=1,host_nonce=99,boot_challenge=12345))[:-1],received_at_host_us=1000)
    h.receive(link.encode(link.Message(link.Type.PONG,seq=2,host_nonce=99,boot_challenge=12345,host_tx_us=1000,device_rx_us=1100,device_tx_us=1100))[:-1],received_at_host_us=1200)
    h.arm(origin_board_us=1000,now_host_us=1200)
    h.receive(link.encode(link.Message(link.Type.ARMED,session=12345,seq=3,host_nonce=99,boot_challenge=12345,origin_us=1000,device_us=1300,neutral_flags=3))[:-1],received_at_host_us=1400)
    return h

def event(kind,seq,token=0,*,fault=link.Fault.NONE,revision=0):
    return link.encode(link.Message(link.Type.EVENT,session=12345,event_seq=seq,
         event=link.Event(kind,session=12345,token=token,timestamp_us=1500,fault=fault,revision=revision)))[:-1]

def test_missing_event_latches_unknown_and_retains_cancel_escape():
    h=armed_host();h.receive(event(link.EventKind.ARMED,1),received_at_host_us=1500)
    with pytest.raises(ValueError,match='missing'):h.receive(event(link.EventKind.COMPLETE,3,1),received_at_host_us=1600)
    assert h.failed and not h.armed
    assert motion.decode(h.cancel_packet()[:-1]).kind==motion.Type.CANCEL
    assert isinstance(h.ledger.events[-1].receipt,Fault)

def test_one_command_credit_and_expired_clock():
    h=armed_host();cmd=motion.Command(motion.Type.RESERVE,12345,1,frozen_tick=10,expected_revision=1)
    h.command(cmd)
    with pytest.raises(ValueError,match='credit'):h.command(cmd)
    reply=motion.Command(motion.Type.ACK,12345,1,queue_revision=2,credit=1)
    h.receive(motion.encode(reply)[:-1],received_at_host_us=1500)
    assert h.revision==2

def test_cancel_ack_is_expected_and_release_receipts_continue():
    h=armed_host();h.receive(event(link.EventKind.ARMED,1),received_at_host_us=1500)
    h.command(motion.Command(motion.Type.CANCEL,12345,9))
    reply=motion.Command(motion.Type.ACK,12345,9,queue_revision=2,credit=0,flags=2)
    h.receive(motion.encode(reply)[:-1],received_at_host_us=1600)
    h.receive(event(link.EventKind.DISARMED,2,fault=link.Fault.CANCELLED),received_at_host_us=1700)
    assert not h.failed and not h.armed and h.phase=='cancelled'


@pytest.mark.parametrize('cancel_first',[False,True])
@pytest.mark.parametrize('old_kind',[motion.Type.ACK,motion.Type.STATUS])
def test_cancel_keeps_one_motion_reply_in_either_order_and_drains_release(cancel_first,old_kind):
    h=armed_host();h.receive(event(link.EventKind.ARMED,1,revision=1),received_at_host_us=1500)
    h.command(motion.Command(motion.Type.RESERVE,12345,7,expected_revision=1,frozen_tick=10))
    h.command(motion.Command(motion.Type.CANCEL,12345,9))
    assert h._pending==7 and h._cancel_pending==9
    old=motion.Command(old_kind,12345,7,queue_revision=999,credit=1,
                       flags=1 if old_kind==motion.Type.STATUS else 0)
    cancel=motion.Command(motion.Type.ACK,12345,9,queue_revision=1000,credit=0,flags=2)
    for index,reply in enumerate([cancel,old] if cancel_first else [old,cancel]):
        h.receive(motion.encode(reply)[:-1],received_at_host_us=1600+100*index)
        assert not h.failed and not h.armed and h.revision==1
        assert h.phase==('cancelled' if cancel_first or index else 'cancelling')
    assert h._pending is None and h._cancel_pending is None
    h.receive(event(link.EventKind.DISARMED,2,fault=link.Fault.CANCELLED),received_at_host_us=1800)
    for seq,kind in ((3,link.EventKind.SUBMITTED),(4,link.EventKind.COMPLETE)):
        receipt=link.Event(kind,session=12345,token=1,timestamp_us=1800+seq,
                           release=True,completion_timestamp_known=kind==link.EventKind.COMPLETE)
        h.receive(link.encode(link.Message(link.Type.EVENT,session=12345,event_seq=seq,event=receipt))[:-1],
                  received_at_host_us=1800+seq*100)
    assert h.phase=='cancelled' and not h.failed and h.ledger.context_generation==1
    assert [type(row.receipt) for row in h.ledger.events]==[Fault,Submission,Completion]
    with pytest.raises(ValueError,match='armed session'):
        h.command(motion.Command(motion.Type.CANCEL,12345,10))
    # Neither exact sequence is reusable after its one pending reply drained.
    with pytest.raises(ValueError,match='unexpected command reply'):
        h.receive(motion.encode(old)[:-1],received_at_host_us=2300)


@pytest.mark.parametrize('cancel_first',[False,True])
@pytest.mark.parametrize('fault_position',[0,1,2])
def test_device_fault_with_two_pending_replies_stays_stopped(cancel_first,fault_position):
    h=armed_host();h.receive(event(link.EventKind.ARMED,1,revision=1),received_at_host_us=1500)
    h.command(motion.Command(motion.Type.RESERVE,12345,7,expected_revision=1,frozen_tick=10))
    h.command(motion.Command(motion.Type.CANCEL,12345,9))
    old=motion.Command(motion.Type.STATUS,12345,7,queue_revision=999,credit=1,flags=1)
    cancel=motion.Command(motion.Type.ACK,12345,9,queue_revision=1000,credit=0,flags=2)
    packets=[motion.encode(reply)[:-1] for reply in ([cancel,old] if cancel_first else [old,cancel])]
    packets.insert(fault_position,event(link.EventKind.DISARMED,2,fault=link.Fault.LATE))
    for index,packet in enumerate(packets):
        h.receive(packet,received_at_host_us=1600+100*index)
        assert not h.armed and not h.failed and h.revision==1
        if index>=fault_position:assert h.phase=='stopped'
    assert h._pending is None and h._cancel_pending is None
    assert [r.receipt.reason for r in h.ledger.events if isinstance(r.receipt,Fault)]==['4']


def test_cancel_rejects_ambiguous_sequence_before_changing_authority():
    h=armed_host()
    h.command(motion.Command(motion.Type.RESERVE,12345,7,expected_revision=1,frozen_tick=10))
    with pytest.raises(ValueError,match='distinct pending sequence'):
        h.command(motion.Command(motion.Type.CANCEL,12345,7))
    assert h.armed and not h.failed and h.phase=='armed' and h._pending==7 and h._cancel_pending is None
    h.command(motion.Command(motion.Type.CANCEL,12345,9))
    with pytest.raises(ValueError,match='armed session'):
        h.command(motion.Command(motion.Type.CANCEL,12345,10))
    assert h._pending==7 and h._cancel_pending==9
    unmatched=motion.Command(motion.Type.ACK,12345,10,queue_revision=999,credit=1)
    with pytest.raises(ValueError,match='unexpected command reply'):
        h.receive(motion.encode(unmatched)[:-1],received_at_host_us=1500)
    assert h.failed and not h.armed


def test_arm_origin_is_read_only_and_matches_confirmed_handshake():
    assert HostSession(nonce=99).origin_board_us is None
    h=armed_host()
    assert h.origin_board_us==1000 and h.armed
    with pytest.raises(AttributeError):h.origin_board_us=1001


def test_forged_initial_receipt_and_stale_handshake_are_rejected():
    h=armed_host()
    with pytest.raises(ValueError,match='first execution'):
        h.receive(event(link.EventKind.SUBMITTED,8,1),received_at_host_us=1500)
    h=HostSession(nonce=99);h.hello()
    forged=link.Message(link.Type.CHALLENGE,session=12345,seq=1,host_nonce=100,boot_challenge=12345)
    with pytest.raises(ValueError,match='nonce'):
        h.receive(link.encode(forged)[:-1],received_at_host_us=1000)


def test_clock_expiry_and_uncertainty_cap():
    h=HostSession(nonce=99,max_clock_width_us=5);h.hello()
    h.receive(link.encode(link.Message(link.Type.CHALLENGE,session=12345,seq=1,host_nonce=99,boot_challenge=12345))[:-1],received_at_host_us=1000)
    pong=link.Message(link.Type.PONG,seq=2,host_nonce=99,boot_challenge=12345,
                      host_tx_us=1000,device_rx_us=1100,device_tx_us=1100)
    with pytest.raises(ValueError,match='too wide'):
        h.receive(link.encode(pong)[:-1],received_at_host_us=1200)
    h=armed_host();h.phase='neutral'
    with pytest.raises(ValueError,match='expired'):
        h.arm(origin_board_us=1000,now_host_us=1_001_201)


def test_runtime_fragmentation_and_corruption_stop_future_downs(runtime):
    command=motion.encode(motion.Command(motion.Type.REPLACE,12345,1,source_us=1_004_000,start_tick=6,
                          expected_revision=1,knots=(motion.Knot(1,(3000,5000,0,0,0,0)),)))
    rows=runtime(handshake()+[f'feed 1005000 {b:02x}' for b in command])
    assert rows[-1].split()[1:] == ['1','0','1']
    bad=bytearray(command);bad[10]^=4
    rows=runtime(handshake()+[f'feed 1005000 {command.hex()}',f'feed 1006000 {bad.hex()}',
                            'service 1020000'])
    assert rows[-1].split()[1]=='0'


@pytest.mark.parametrize('invalid',['mask','coordinate','type'])
def test_runtime_rejects_semantic_invalid_commands_even_with_valid_crc(runtime,invalid):
    command=motion.Command(motion.Type.REPLACE,12345,1,source_us=1_004_000,start_tick=6,
        expected_revision=1,knots=(motion.Knot(1,(3000,5000,0,0,0,0)),)*12)
    raw=bytearray(motion._cobs_decode(motion.encode(command)[:-1])[:-4])
    if invalid=='mask':raw[27]=8
    elif invalid=='coordinate':raw[28:30]=struct.pack('<H',10001)
    else:raw[1]=99
    wire=motion._cobs_encode(raw+struct.pack('<I',motion.crc32c(raw)))+b'\0'
    rows=runtime(handshake()+[f'feed 1005000 {wire.hex()}','service 1020000'])
    assert rows[-1].split()[1]=='0'
    assert not any(m.kind==link.Type.EVENT and m.event.kind==link.EventKind.SUBMITTED and
                   any(c.down for c in m.event.contacts) for m in packets(rows))


def test_runtime_direct_decoded_path_retains_session_revision_and_duplicate_rules(runtime):
    plan=motion.Command(motion.Type.REPLACE,12345,1,source_us=1_004_000,start_tick=6,
        expected_revision=1,knots=(motion.Knot(1,(3000,5000,0,0,0,0)),)*12)
    # A byte-identical retransmission replays its ACK, never a second admission.
    rows=runtime(handshake()+[feed(plan,1_005_000),feed(plan,1_006_000),'service 1006000'])
    decoded=packets(rows)
    assert rows[-1].split()[1:]==['1','0','12']
    assert sum(m.kind==link.Type.EVENT and m.event.kind==link.EventKind.ADMITTED
               for m in decoded)==1
    assert sum(isinstance(m,motion.Command) and m.kind==motion.Type.ACK for m in decoded)==2
    from dataclasses import replace
    rows=runtime(handshake()+[feed(replace(plan,session=54321),1_005_000)])
    assert rows[-1].split()[1:]==['1','0','0']  # stale session ignored
    rows=runtime(handshake()+[feed(replace(plan,expected_revision=99),1_005_000)])
    assert rows[-1].split()[1:]==['1','0','0']
    assert any(isinstance(m,motion.Command) and m.kind==motion.Type.STATUS and m.flags&1
               for m in packets(rows))


@pytest.mark.parametrize('split,load_seconds', [(False,0.),(True,0.),(True,.3)])
def test_bench_driver_against_native_runtime_with_partial_writes(runtime,monkeypatch,tmp_path,split,load_seconds):
    import importlib.util
    spec=importlib.util.spec_from_file_location('bench_pico_stream',ROOT/'scripts/ops/bench_pico_stream.py')
    bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)
    class Clock:
        us=1_000_000
        def monotonic_ns(self):
            self.us+=1
            return self.us*1000
        def monotonic(self):return self.monotonic_ns()/1e9
        def sleep(self,seconds):self.us+=round(seconds*1e6)
    clock=Clock()
    process=subprocess.Popen([str(runtime.binary)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    pending=bytearray();tx=bytearray();last_service=clock.us+5000
    def operation(line):
        process.stdin.write(line+'\n');process.stdin.flush()
        while True:
            row=process.stdout.readline()
            assert row, 'native endpoint exited'
            if row.startswith('wire '):pending.extend(bytes.fromhex(row.split()[1]))
            if row.startswith('state '):break
    operation('neutral 1000000')
    operation('service 1000000')
    def service_until():
        nonlocal last_service
        target=clock.us+5000
        while last_service+100<=target:
            last_service+=100;operation(f'service {last_service}')
    fd=98765
    receive_fd=98766 if split else fd
    original_read,original_write=bench.os.read,bench.os.write
    def write(number,data):
        if number!=fd:return original_write(number,data)
        service_until()
        # Deliberate partial POSIX writes, not packet-atomic delivery.
        data=data[:7];tx.extend(data)
        while 0 in tx:
            stop=tx.index(0);packet=bytes(tx[:stop+1]);del tx[:stop+1]
            if len(packet)>1:operation(f'feed {clock.us+5000} {packet.hex()}')
        return len(data)
    def read(number,size):
        if number!=receive_fd:return original_read(number,size)
        service_until()
        result=bytes(pending[:size]);del pending[:size]
        return result
    monkeypatch.setattr(bench.time,'monotonic',clock.monotonic)
    monkeypatch.setattr(bench.time,'monotonic_ns',clock.monotonic_ns)
    monkeypatch.setattr(bench.time,'sleep',clock.sleep)
    monkeypatch.setattr(bench.os,'read',read)
    monkeypatch.setattr(bench.os,'write',write)
    class Port:
        def fileno(self):return fd
    class Receiver:
        def fileno(self):return receive_fd
    try:
        result=bench.run(Port(),all_up=True,evidence_path=tmp_path/'receipts.json',
                         receive_port=Receiver() if split else None,
                         neutral_load_seconds=load_seconds)
        assert result['submitted']>=10 and result['submitted']==result['completed']
        assert result['phone_effect_measured'] is False
        assert result['split_telemetry'] is split
        if load_seconds:
            assert result['submitted']>60
            assert result['reserve_acks']>=4 and result['plan_acks']>=4
        import json
        saved=json.loads((tmp_path/'receipts.json').read_text())
        assert saved['phase']=='cancelled' and not saved['failed']
        assert sum(r['kind']=='Submission' for r in saved['execution_receipts'])==result['submitted']
        assert all(not c[0] for row in saved['execution_receipts'] if row['kind']=='Submission'
                   for c in row['state'])
    finally:
        process.stdin.close();process.wait(timeout=5)


def test_device_late_keeps_pending_status_and_release_receipts(runtime):
    """Actual Runtime wire: Late precedes an in-flight reply and eventual lift."""
    from trueskate_ai.model2.execution_trace import Calibration
    plan=motion.Command(motion.Type.REPLACE,12345,1,source_us=1_004_000,start_tick=6,
        expected_revision=1,knots=(motion.Knot(1,(3000,5000,0,0,0,0)),
                                 motion.Knot(0,(0,0,0,0,0,0))))
    reserve=motion.Command(motion.Type.RESERVE,12345,2,expected_revision=2,frozen_tick=10)
    decoded=packets(runtime(handshake()+[
        feed(plan,1_005_000),'service 1020000','busy 1038000',
        'service 1038501',feed(reserve,1_038_600),'ready 1038700','service 1038700']))
    fault_index=next(i for i,m in enumerate(decoded) if isinstance(m,link.Message) and
                     m.kind==link.Type.EVENT and m.event.kind==link.EventKind.DISARMED)
    status_index=next(i for i,m in enumerate(decoded) if isinstance(m,motion.Command) and m.seq==2)
    release_index=next(i for i,m in enumerate(decoded) if isinstance(m,link.Message) and
                       m.kind==link.Type.EVENT and m.event.kind==link.EventKind.SUBMITTED and m.event.release)
    assert fault_index<status_index<release_index
    h=armed_host();h.command(plan)
    for index,message in enumerate(decoded):
        if isinstance(message,motion.Command):
            h.receive(motion.encode(message)[:-1],received_at_host_us=2_000_000+index)
            if message.seq==1:h.command(reserve)  # pending before device Late arrives
        elif message.kind==link.Type.EVENT:
            h.receive(link.encode(message)[:-1],received_at_host_us=2_000_000+index)
    receipts=[row.receipt for row in h.ledger.events]
    faults=[row for row in receipts if isinstance(row,Fault)]
    assert len(faults)==1 and faults[0].reason=='4' and faults[0].board_us==1_038_501
    assert any(isinstance(row,Submission) and row.report_id==2 and not any(c[0] for c in row.state)
               for row in receipts)
    assert any(isinstance(row,Completion) and row.report_id==2 and row.success for row in receipts)
    assert h.phase=='stopped' and not h.armed and not h.failed and h._pending is None
    assert h.ledger.context_generation==1
    cal=Calibration('SYNTHETIC','stopped-fixture',0,0,0,0,10_000_000_000)
    history=h.ledger.history_at(2_100_000_000,cal,known_at_host_ns=2_100_000_000)
    assert history.state is None and 'fresh session' in history.reason
    with pytest.raises(ValueError,match='armed session'):h.command(reserve)
    with pytest.raises(ValueError,match='fresh clock'):h.arm(origin_board_us=1000,now_host_us=2_100_000)
    assert motion.decode(h.cancel_packet()[:-1]).kind==motion.Type.CANCEL


@pytest.mark.parametrize('reply_kind',[motion.Type.ACK,motion.Type.STATUS])
def test_stopped_session_drains_only_matched_pending_reply_without_new_authority(reply_kind):
    h=armed_host();h.receive(event(link.EventKind.ARMED,1),received_at_host_us=1500)
    request=motion.Command(motion.Type.RESERVE,12345,7,expected_revision=1,frozen_tick=10)
    h.command(request)
    h.receive(event(link.EventKind.DISARMED,2,fault=link.Fault.LATE),received_at_host_us=1600)
    revision=h.revision
    # This reply may have been encoded before the fault. Its credit/revision
    # cannot revive the stopped session even if the bytes claim armed state.
    reply=motion.Command(reply_kind,12345,7,queue_revision=999,credit=1)
    h.receive(motion.encode(reply)[:-1],received_at_host_us=1700)
    assert h.phase=='stopped' and not h.armed and not h.failed and h.revision==revision
    assert h._pending is None
    assert [r.receipt.reason for r in h.ledger.events if isinstance(r.receipt,Fault)]==['4']
    with pytest.raises(ValueError,match='armed session'):h.command(request)
    # A second reply is no longer matched; it is still a protocol fault.
    with pytest.raises(ValueError,match='unexpected command reply'):
        h.receive(motion.encode(reply)[:-1],received_at_host_us=1800)
    assert h.failed and not h.armed


@pytest.mark.parametrize('failure',['corrupt','wrong_session','wrong_seq','event_gap'])
def test_stopped_session_keeps_protocol_integrity_checks(failure):
    h=armed_host();h.receive(event(link.EventKind.ARMED,1),received_at_host_us=1500)
    h.command(motion.Command(motion.Type.RESERVE,12345,7,expected_revision=1,frozen_tick=10))
    h.receive(event(link.EventKind.DISARMED,2,fault=link.Fault.LATE),received_at_host_us=1600)
    if failure=='event_gap':
        packet=event(link.EventKind.COMPLETE,4,1)
    else:
        reply=motion.Command(motion.Type.ACK,12346 if failure=='wrong_session' else 12345,
                             8 if failure=='wrong_seq' else 7,queue_revision=2,credit=0,flags=2)
        packet=motion.encode(reply)[:-1]
        if failure=='corrupt':packet=packet[:-1]+bytes([packet[-1]^1])
    with pytest.raises(ValueError):h.receive(packet,received_at_host_us=1700)
    assert h.failed and not h.armed and h.ledger.context_generation==1
    assert [r.receipt.reason for r in h.ledger.events if isinstance(r.receipt,Fault)][0]=='4'


@pytest.mark.parametrize('ack_first',[False,True])
def test_non_cancel_device_fault_during_cancel_never_becomes_normal_cancel(ack_first):
    h=armed_host();h.receive(event(link.EventKind.ARMED,1),received_at_host_us=1500)
    h.command(motion.Command(motion.Type.CANCEL,12345,9))
    ack=motion.encode(motion.Command(motion.Type.ACK,12345,9,queue_revision=2,credit=0,flags=2))[:-1]
    fault=event(link.EventKind.DISARMED,2,fault=link.Fault.LATE)
    for index,packet in enumerate([ack,fault] if ack_first else [fault,ack]):
        h.receive(packet,received_at_host_us=1600+index*100)
    assert h.phase=='stopped' and not h.armed and not h.failed
    assert [r.receipt.reason for r in h.ledger.events if isinstance(r.receipt,Fault)]==['4']


def test_runtime_revision_race_rejection_is_exposed_and_retry_uses_current_revision(runtime):
    plan=motion.Command(motion.Type.REPLACE,12345,1,source_us=1_004_000,start_tick=6,
        expected_revision=1,knots=(motion.Knot(1,(3000,5000,0,0,0,0)),
                                 motion.Knot(0,(0,0,0,0,0,0))))
    stale=motion.Command(motion.Type.RESERVE,12345,2,expected_revision=2,frozen_tick=11)
    retry=motion.Command(motion.Type.RESERVE,12345,3,expected_revision=3,frozen_tick=11)
    decoded=packets(runtime(handshake()+[feed(plan,1_005_000),'service 1020000',
        feed(stale,1_020_200),feed(retry,1_020_400),'service 1020400']))
    h=armed_host();assert h.last_command_reply is None;h.command(plan)
    rejected=False
    for index,message in enumerate(decoded):
        if isinstance(message,motion.Command):
            pending=h._pending
            h.receive(motion.encode(message)[:-1],received_at_host_us=2_000_000+index)
            assert h.last_command_reply==message and h._pending is None
            if message.seq==1:
                assert h.revision==2
                assert h.command(stale)==motion.encode(stale)
            elif message.seq==2:
                assert pending==2 and message.kind==motion.Type.STATUS and message.flags&1
                assert h.revision==3 and h.armed  # refusal is visible, never a successful reservation
                assert h.command(retry)==motion.encode(retry)
                rejected=True
            else:
                assert rejected and message.kind==motion.Type.ACK and message.flags==0
                assert h.revision==4 and message.committed_until==11 and message.stored_until==8
                assert message.device_us==1_020_400 and message.credit==1
        elif message.kind==link.Type.EVENT:
            pending=h._pending
            h.receive(link.encode(message)[:-1],received_at_host_us=2_000_000+index)
            assert h._pending==pending  # physical events never grant command credit
            if message.event.kind==link.EventKind.SUBMITTED:
                assert message.event.revision==3 and h.revision==3 and pending==2
    with pytest.raises(AttributeError):h.last_command_reply.credit=0


def test_active_revision_never_regresses_on_older_generated_event_or_reply():
    h=armed_host();h.receive(event(link.EventKind.ARMED,1,revision=1),received_at_host_us=1500)
    h.command(motion.Command(motion.Type.RESERVE,12345,7,expected_revision=1,frozen_tick=11))
    reply=motion.Command(motion.Type.ACK,12345,7,queue_revision=10,credit=1,committed_until=11)
    h.receive(motion.encode(reply)[:-1],received_at_host_us=1600)
    h.receive(event(link.EventKind.ADMITTED,2,revision=2),received_at_host_us=1700)
    assert h.revision==10 and h.last_command_reply==reply
    h.command(motion.Command(motion.Type.RESERVE,12345,8,expected_revision=10,frozen_tick=14))
    h.receive(event(link.EventKind.RESERVED,3,revision=11),received_at_host_us=1800)
    assert h.revision==11 and h._pending==8
    with pytest.raises(ValueError,match='credit'):
        h.command(motion.Command(motion.Type.RESERVE,12345,9,expected_revision=11,frozen_tick=17))
    older=motion.Command(motion.Type.STATUS,12345,8,queue_revision=10,credit=1,flags=1)
    h.receive(motion.encode(older)[:-1],received_at_host_us=1900)
    assert h.revision==11 and h.last_command_reply==older and h._pending is None


def test_stopped_reply_and_release_event_are_visible_without_changing_revision_authority():
    h=armed_host();h.receive(event(link.EventKind.ARMED,1,revision=1),received_at_host_us=1500)
    h.command(motion.Command(motion.Type.RESERVE,12345,7,expected_revision=1,frozen_tick=11))
    h.receive(event(link.EventKind.DISARMED,2,fault=link.Fault.LATE,revision=99),received_at_host_us=1600)
    reply=motion.Command(motion.Type.STATUS,12345,7,queue_revision=100,credit=1,flags=1)
    h.receive(motion.encode(reply)[:-1],received_at_host_us=1700)
    h.receive(event(link.EventKind.SUBMITTED,3,1,revision=101),received_at_host_us=1800)
    assert h.last_command_reply==reply and h.revision==1
    assert h.phase=='stopped' and not h.armed and not h.failed
    assert h.ledger.context_generation==1
