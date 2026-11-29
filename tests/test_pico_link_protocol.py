"""Portable link codec interoperability: no serial ports, clocks or live authority."""
import dataclasses
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from trueskate_ai.control import pico_link_protocol as p
from trueskate_ai.control.pico_protocol import Command, Type as MotionType, encode as motion_packet

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cpp(tmp_path_factory):
    compiler = shutil.which("c++")
    assert compiler, "native C++17 compiler required"
    binary = tmp_path_factory.mktemp("pico_link_protocol") / "codec"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT), str(ROOT / "tests/fixtures/pico_link_protocol.cpp"), "-o", str(binary)], check=True, text=True, capture_output=True)
    return binary


def native(cpp, chunks):
    result = subprocess.run([str(cpp)], input="\n".join(c.hex() for c in chunks)+"\n", text=True, capture_output=True, check=True)
    return [line for line in result.stdout.splitlines() if line != "."]


def event(**updates):
    return dataclasses.replace(p.Event(p.EventKind.COMPLETE, p.Fault.TRANSFER_FAILED, timestamp_us=0xffffffffffffffff, action_us=0xfffffffffffffffe, session=9, revision=0xfffffffffffffffd, token=0xffffffff, release=True, repeat=True, omitted=0xfffffffffffffffc, contacts=(p.Contact(True,0,10000), p.Contact(False,9999,1), p.Contact(True,5000,2500)), completion_timestamp_known=True), **updates)


def samples():
    return [
        p.Message(p.Type.HELLO, host_nonce=2),
        p.Message(p.Type.CHALLENGE, session=9, seq=7, host_nonce=2, boot_challenge=3, device_rx_us=0xfffffffffffffffe, device_tx_us=0xffffffffffffffff, neutral_flags=3),
        p.Message(p.Type.PING, host_nonce=2, boot_challenge=3, host_tx_us=0xffffffffffffffff),
        p.Message(p.Type.PONG, host_nonce=2, boot_challenge=3, host_tx_us=0xffffffffffffffff, device_rx_us=5, device_tx_us=6),
        p.Message(p.Type.ARM, session=9, seq=7, host_nonce=2, boot_challenge=3, origin_us=10000),
        p.Message(p.Type.ARMED, session=9, seq=7, host_nonce=2, boot_challenge=3, origin_us=10000, device_us=5000, neutral_flags=3),
        p.Message(p.Type.NEUTRAL, session=9, host_nonce=2, boot_challenge=3, device_us=3000, neutral_flags=3),
        p.Message(p.Type.EVENT, session=9, seq=7, event_seq=0xfffffffffffffffe, event=event()),
    ]


def semantic_packet(raw):
    return p._cobs_encode(raw + struct.pack("<I", p.crc32c(raw))) + b"\0"


def assert_both(cpp, stream, expected):
    got = p.Receiver().feed(stream)
    assert [("F" if r.error else "M "+p.packet(r.message).hex()) for r in got] == expected
    assert native(cpp,[stream]) == expected


def test_native_and_python_generation(cpp):
    generated = subprocess.check_output([str(cpp),"samples"],text=True).splitlines()
    expected = [samples()[1], samples()[-1]]
    for line, message in zip(generated,expected,strict=True):
        assert line == "M "+p.packet(message).hex()
        assert p.decode(bytes.fromhex(line[2:])[:-1]) == message
    for message in samples():
        wire = p.encode(message)
        assert p.decode(wire[:-1]) == message
        assert_both(cpp, wire,["M "+wire.hex()])
    assert [len(p.packet(m)) for m in samples()] == [28,53,44,60,44,53,45,80]
    # Stable HELLO layout, with the existing14-byte common envelope.
    assert p._cobs_decode(p.packet(samples()[0])[:-1])[:-4].hex() == "01100000000000000000000000000200000000000000"


def test_all_fragmentations_and_budget(cpp):
    for message in samples():
        wire = p.packet(message)
        for split in range(len(wire)+1):
            rx = p.Receiver()
            assert rx.feed(wire[:split])+rx.feed(wire[split:]) == [p.Result(message)]
            assert native(cpp,[wire[:split],wire[split:]]) == ["M "+wire.hex()]
        rx = p.Receiver()
        assert rx.feed(wire,0) == []
        assert rx.feed(wire,len(wire)-1) == []
        assert rx.feed(wire[-1:],1) == [p.Result(message)]
        assert native(cpp,[bytes([b]) for b in wire]) == ["M "+wire.hex()]


def test_all_event_kinds_faults_and_unknown_completion_time(cpp):
    for kind in p.EventKind:
        for fault in p.Fault:
            for known in (False,True):
                receipt = event(kind=kind, fault=fault, completion_timestamp_known=known)
                message = p.Message(p.Type.EVENT,9,event_seq=1,event=receipt)
                wire = p.packet(message)
                assert p.decode(wire[:-1]) == message
                assert_both(cpp,wire,["M "+wire.hex()])
    # Before-arm faults are representable, without inventing an armed session.
    receipt = p.Event(p.EventKind.DISARMED, p.Fault.DISCONNECTED, session=0)
    message = p.Message(p.Type.EVENT,event_seq=1,event=receipt)
    assert_both(cpp,p.packet(message),["M "+p.packet(message).hex()])


def test_corruptions_and_semantic_faults(cpp):
    wire = p.packet(samples()[-1])
    raw = p._cobs_decode(wire[:-1])
    corrupt = []
    for index in range(len(raw)):
        for bit in range(8):
            bad = bytearray(raw); bad[index] ^= 1 << bit
            framed = p._cobs_encode(bad)+b"\0"
            assert p.Receiver().feed(framed)[0].error
            corrupt.append(framed)
    assert native(cpp,corrupt) == ["F"]*len(corrupt)
    variants = []
    for index,value in [(0,2),(1,99),(22,255),(23,255),(24,8),(61,8)]:
        bad = bytearray(raw[:-4]); bad[index] = value; variants.append(bytes(bad))
    bad = bytearray(raw[:-4]); bad[14:22] = bytes(8); variants.append(bytes(bad))
    bad = bytearray(raw[:-4]); bad[62:64] = struct.pack("<H",10001); variants.append(bytes(bad))
    variants.extend([raw[:-5],raw[:-4]+b"\0"])
    # Nonces/challenges and armed-session shape checked even with validCRC.
    for message,offset,size in [(samples()[0],14,8),(samples()[1],14,8),(samples()[1],22,8),(samples()[4],2,8)]:
        bad=bytearray(p._cobs_decode(p.packet(message)[:-1])[:-4]); bad[offset:offset+size]=bytes(size); variants.append(bytes(bad))
    neutral = bytearray(p._cobs_decode(p.packet(samples()[6])[:-1])[:-4]); neutral[-1]=16; variants.append(bytes(neutral))
    for invalid in variants:
        assert_both(cpp,semantic_packet(invalid),["F"])
    # Distinct envelope types must never be mistaken for live motion commands.
    assert_both(cpp,motion_packet(Command(MotionType.CANCEL,1,1)),["F"])


def test_resync_and_fixed_storage(cpp):
    wire=p.packet(samples()[-1]); expected="M "+wire.hex()
    assert_both(cpp,b"\0\0"+wire,[expected])
    # Two merged80-byte packets fit storage but still fail exactlength/CRC.
    assert_both(cpp,wire[:-1]+wire+wire,["F",expected])
    assert_both(cpp,b"\x03\x01\0"+wire,["F",expected])
    receiver=p.Receiver()
    assert receiver.feed(b"\x01"*100000) == []
    assert len(receiver._storage) == p.MAX_ENCODED
    assert receiver.feed(wire[:-1]) == []
    assert receiver.feed(b"\0") == [p.Result(error="oversize")]
    assert receiver.feed(wire) == [p.Result(samples()[-1])]
    assert_both(cpp,b"\x01"*100000+wire+wire,["F",expected])


@pytest.mark.parametrize("make",[
    lambda:p.Message(p.Type.HELLO), lambda:p.Message(p.Type.HELLO,session=1,host_nonce=1),
    lambda:p.Message(p.Type.CHALLENGE,host_nonce=1,boot_challenge=1),
    lambda:p.Message(p.Type.PING,host_nonce=1), lambda:p.Message(p.Type.ARM,host_nonce=1,boot_challenge=1),
    lambda:p.Message(p.Type.HELLO,host_nonce=1,origin_us=1),
    lambda:p.Message(p.Type.EVENT,session=9,event_seq=0,event=event()),
    lambda:p.Message(p.Type.EVENT,session=8,event_seq=1,event=event()),
    lambda:p.Message(p.Type.EVENT,session=9,event_seq=True,event=event()),
    lambda:p.Message(16.0,host_nonce=1), lambda:p.Contact(True,True,0),
    lambda:event(repeat=1), lambda:event(fault=99),lambda:event(contacts=[]),
    lambda:dataclasses.replace(samples()[0],event=event()),
])
def test_invalid_values(make):
    with pytest.raises(p.ProtocolError): make()


def test_frozen_values_and_throughput():
    contacts=[p.Contact(),p.Contact(),p.Contact()]
    receipt=event(contacts=contacts); contacts.clear()
    assert len(receipt.contacts)==3
    with pytest.raises(dataclasses.FrozenInstanceError): receipt.timestamp_us=0
    assert p.EVENT_WIRE*1000 == 80000
    assert 80000/(2000000/10) == .4
