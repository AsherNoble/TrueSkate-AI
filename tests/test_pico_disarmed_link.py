"""The physical diagnostic must never authorize execution or accept false replies."""
import importlib.util
from pathlib import Path

import pytest
from trueskate_ai.control import pico_link_protocol as p

spec = importlib.util.spec_from_file_location('disarmed_bench',
    Path(__file__).resolve().parents[1]/'scripts/ops/bench_pico_disarmed_link.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def ready():
    probe = bench.Probe(99)
    assert p.decode(probe.hello()[:-1]).kind == p.Type.HELLO
    probe.feed(p.encode(p.Message(p.Type.CHALLENGE,session=9,seq=1,
        host_nonce=99,boot_challenge=7)),100)
    return probe


def pong(seq=2, nonce=99, tx=200):
    return p.encode(p.Message(p.Type.PONG,seq=seq,host_nonce=nonce,
        boot_challenge=7,host_tx_us=tx,device_rx_us=300,device_tx_us=310))


def test_matching_fragmented_pongs_and_exact_clock_evidence():
    probe = ready()
    assert p.decode(probe.ping(200)[:-1]).kind == p.Type.PING
    wire = pong()
    for b in wire:
        probe.feed(bytes([b]),400)
    assert not probe.pending
    assert probe.replies[0]['clock_width_us'] == 190
    assert probe.replies[0]['eligible_for_existing_10ms_clock_gate']
    with pytest.raises(ValueError,match='duplicate'):
        probe.feed(wire,401)


def test_clock_progress_rejects_debug_paused_timer_despite_fast_replies():
    from dataclasses import asdict
    from trueskate_ai.control.pico_transport import ClockBounds
    frozen, running = [], []
    for i in range(8):
        host = 1_000_000 + i * 12_500
        for rows, board in [(frozen, 2_319_228_185), (running, 2_319_228_185+i*12_500)]:
            bounds = ClockBounds.from_exchange(host, board, board, host+3000)
            rows.append({'clock': asdict(bounds), 'clock_width_us': bounds.width_us})
    assert all(row['clock_width_us'] < 10_000 for row in frozen)
    with pytest.raises(ValueError, match='stopped or inconsistent'):
        bench.validate_clock_progress(frozen)
    assert bench.validate_clock_progress(running)['board_span_us'] == 87_500


def test_clock_progress_cannot_be_satisfied_by_a_short_burst():
    rows = [{'clock': {'minimum_offset_us': 0, 'maximum_offset_us': 10,
                      'measured_at_host_us': i}, 'clock_width_us': 10} for i in range(8)]
    with pytest.raises(ValueError, match='50 ms'):
        bench.validate_clock_progress(rows)


@pytest.mark.parametrize('wire',[pong(nonce=98),pong(seq=3),pong(tx=201),
    p.encode(p.Message(p.Type.ARMED,session=9,host_nonce=99,boot_challenge=7))])
def test_stale_unmatched_and_execution_responses_rejected(wire):
    probe=ready();probe.ping(200)
    with pytest.raises(ValueError):probe.feed(wire,400)


def test_capacity_corruption_and_slow_clock_not_hidden():
    probe=ready()
    for _ in range(32):probe.ping(200)
    with pytest.raises(ValueError,match='32'):probe.ping(200)
    probe.feed(pong(),20_400)
    assert not probe.replies[-1]['eligible_for_existing_10ms_clock_gate']
    wire=bytearray(pong(seq=3));wire[-3]^=1
    with pytest.raises(ValueError,match='corrupt'):probe.feed(wire,20_401)


@pytest.mark.parametrize('split',[False,True])
def test_actual_bench_partial_io_only_sends_hello_and_ping(tmp_path,split):
    class Port:
        def __init__(self):
            self.rx=p.Receiver();self.output=bytearray();self.types=[]

        def write(self,data):
            n=min(7,len(data))
            for result in self.rx.feed(data[:n]):
                assert result.error is None
                m=result.message;self.types.append(m.kind)
                assert m.kind in (p.Type.HELLO,p.Type.PING)
                if m.kind == p.Type.HELLO:
                    response=p.Message(p.Type.CHALLENGE,session=9,seq=1,
                        host_nonce=m.host_nonce,boot_challenge=7)
                else:
                    now=bench.time.monotonic_ns()//1000
                    response=p.Message(p.Type.PONG,seq=m.seq,host_nonce=m.host_nonce,
                        boot_challenge=7,host_tx_us=m.host_tx_us,
                        device_rx_us=now,device_tx_us=now)
                self.output.extend(p.encode(response))
            return n

        def read(self,size):
            data=bytes(self.output[:5]);del self.output[:5]
            return data

    port=Port()
    class Reader:
        def read(self,size):return Port.read(port,size)
    if split:
        def forbidden_read(size):raise AssertionError('sender must not receive split telemetry')
        port.read=forbidden_read
    result=bench.run(port,mode='burst',count=4,output=tmp_path/'probe.json',
                     receive_port=Reader() if split else None)
    assert result['status']=='passed' and result['armed'] is False
    assert result['response_bytes']==53+4*60
    assert port.types==[p.Type.HELLO]+[p.Type.PING]*4
    assert result['split_telemetry'] is split
