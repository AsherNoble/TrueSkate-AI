"""Offline wire-contract tests, including the actual portable C++ receiver."""
import dataclasses
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from trueskate_ai.control import pico_protocol as p

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cpp(tmp_path_factory):
    compiler = shutil.which("c++")
    assert compiler, "A native C++17 compiler is required for protocol interoperability"
    binary = tmp_path_factory.mktemp("pico_protocol") / "codec"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT), str(ROOT / "tests/fixtures/pico_stream_protocol.cpp"), "-o", str(binary)], check=True, capture_output=True, text=True)
    return binary


def run_cpp(cpp, chunks):
    result = subprocess.run([str(cpp)], input="\n".join(chunk.hex() for chunk in chunks) + "\n", text=True, capture_output=True, check=True)
    return [line for line in result.stdout.splitlines() if line != "."]


def command(n=12):
    return p.Command(p.Type.REPLACE, 0x0123456789abcdef, 0xfffffffe, 0xfffffff0, 123456, tuple(p.Knot(i % 8, (0, 10000, i, 9999, 5000, 2500)) for i in range(n)), expected_revision=0xfffffffd)


def semantic_packet(raw):
    return p._cobs_encode(raw + struct.pack("<I", p.crc32c(raw))) + b"\0"


def assert_both(cpp, stream, expected):
    got = p.Receiver().feed(stream)
    assert [("F" if r.error else "C " + p.encode(r.command).hex()) for r in got] == expected
    assert run_cpp(cpp, [stream]) == expected


def test_known_crc_and_golden(cpp):
    assert p.crc32c(b"123456789") == 0xe3069283
    assert subprocess.check_output([str(cpp), "crc"], text=True).strip() == "e3069283"
    cancel = p.Command(p.Type.CANCEL, 1, 0)
    # Pinned v1 CANCEL vector; CRC implementation also checked against the standard vector.
    assert p.encode(cancel).hex() == "0401020101010101010101010101054dc6b97200"
    for c in [command(), command(1), cancel, p.Command(p.Type.ACK, 2, 3, device_us=4, committed_until=5, stored_until=6, credit=1, flags=15, queue_revision=0xfffffffc), p.Command(p.Type.STATUS, 2, 3, queue_revision=5), p.Command(p.Type.RESERVE, 2, 3, frozen_tick=0xffffffff, expected_revision=0xfffffffd)]:
        wire = p.encode(c)
        assert p.decode(wire[:-1]) == c
        assert_both(cpp, wire, ["C " + wire.hex()])
    assert len(p.encode(command())) == 189
    assert len(p.encode(cancel)) == 20
    assert len(p.encode(p.Command(p.Type.RESERVE, 1, 1))) == 28
    assert len(p.encode(p.Command(p.Type.ACK, 1, 1))) == 38


def test_timed_motion_keeps_v1_control_envelope(cpp):
    segment = p.TimedSegment(12, -1000, 25000, 3510, 4800, 6500, 5600)
    full = p.Command(p.Type.TIMED_REPLACE, 99, 6, source_us=1234, start_tick=30,
                     expected_revision=7, span_ticks=6, segments=(segment,) * 9)
    packet = p.encode(full)
    assert len(packet) == 187 <= p.MAX_WIRE
    assert p.decode(packet[:-1]) == full
    assert_both(cpp, packet, ['C ' + packet.hex()])
    raw = bytearray(p._cobs_decode(packet[:-1])[:-4])
    for offset, value in ((0, 1), (1, p.Type.REPLACE), (26, 0), (26, 7), (27, 10), (28, 3), (28, 16)):
        bad = raw.copy()
        bad[offset] = value
        assert_both(cpp, semantic_packet(bad), ['F'])
    empty = dataclasses.replace(full, segments=())
    assert_both(cpp, p.encode(empty), ['C ' + p.encode(empty).hex()])


def test_crc_table_matches_independent_bitwise_python_across_prefixes(cpp):
    def bitwise_crc32c(raw):
        crc = 0xffffffff
        for byte in raw:
            crc ^= byte
            for _ in range(8):
                crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
        return crc ^ 0xffffffff

    data=bytes((i*37+(i>>8)*17)&255 for i in range(4096))
    lengths=[*range(257),511,1024,4096]
    native=subprocess.check_output([str(cpp),'crc-prefixes'],text=True).splitlines()
    expected = [bitwise_crc32c(data[:n]) for n in lengths]
    assert [int(value,16) for value in native] == expected
    assert [p.crc32c(data[:n]) for n in lengths] == expected


def test_every_fragmentation_and_budget(cpp):
    wire = p.encode(command())
    # Every two-piece split and the maximally fragmented one-byte stream.
    for cut in range(len(wire) + 1):
        receiver = p.Receiver()
        assert receiver.feed(wire[:cut]) + receiver.feed(wire[cut:]) == [p.Result(command())]
        assert run_cpp(cpp, [wire[:cut], wire[cut:]]) == ["C " + wire.hex()]
    receiver = p.Receiver()
    events = []
    for byte in wire:
        events += receiver.feed(bytes([byte]))
    assert events == [p.Result(command())]
    assert run_cpp(cpp, [bytes([byte]) for byte in wire]) == ["C " + wire.hex()]
    receiver = p.Receiver()
    assert receiver.feed(wire, 0) == []
    assert receiver.feed(wire, len(wire) - 1) == []
    assert receiver.feed(wire[-1:], 1) == [p.Result(command())]


def test_corruption_and_delimiter_loss(cpp):
    wire = p.encode(command())
    corrupt_streams = []
    # Every single decoded bit, retaining legal COBS framing but wrong CRC.
    raw = p._cobs_decode(wire[:-1])
    for pos in range(len(raw)):
        for bit in range(8):
            bad = bytearray(raw)
            bad[pos] ^= 1 << bit
            bad_wire = p._cobs_encode(bad) + b"\0"
            assert p.Receiver().feed(bad_wire)[0].error
            corrupt_streams.append(bad_wire)
    assert run_cpp(cpp, corrupt_streams) == ["F"] * len(corrupt_streams)
    # Missing delimiter merges packets and must never emit either command.
    assert_both(cpp, wire[:-1] + wire + wire, ["F", "C " + wire.hex()])
    assert_both(cpp, b"\0\0" + wire, ["C " + wire.hex()])
    assert_both(cpp, b"\x03\x01\0" + wire, ["F", "C " + wire.hex()])


def test_semantic_rejections_with_valid_crc(cpp):
    raw = bytearray(p._cobs_decode(p.encode(command(1))[:-1])[:-4])
    variants = []
    for index, value in [(0, 2), (1, 99), (26, 0), (26, 13), (27, 8)]:
        bad = raw.copy(); bad[index] = value; variants.append(bytes(bad))
    bad = raw.copy(); bad[2:10] = bytes(8); variants.append(bytes(bad))
    bad = raw.copy(); bad[28:30] = struct.pack("<H", 10001); variants.append(bytes(bad))
    variants.extend([bytes(raw[:-1]), bytes(raw) + b"\x01"])
    ack = bytearray(p._cobs_decode(p.encode(p.Command(p.Type.ACK, 1, 1))[:-1])[:-4])
    for index, value in [(30, 2), (31, 16)]:
        bad = ack.copy(); bad[index] = value; variants.append(bytes(bad))
    for bad in variants:
        assert_both(cpp, semantic_packet(bad), ["F"])


def test_oversize_discards_until_delimiter(cpp):
    wire = p.encode(command(1))
    receiver = p.Receiver()
    assert receiver.feed(b"\x01" * 100000) == []
    assert len(receiver._encoded) == p.MAX_ENCODED
    assert receiver.feed(wire[:-1]) == []
    assert receiver.feed(b"\0") == [p.Result(error="oversize")]
    assert receiver.feed(wire) == [p.Result(command(1))]
    assert_both(cpp, b"\x01" * 100000 + wire + wire, ["F", "C " + wire.hex()])


@pytest.mark.parametrize("make", [
    lambda: p.Knot(True, (0,) * 6), lambda: p.Knot(0, (True,) * 6),
    lambda: p.Knot(0, (10001,) * 6), lambda: p.Knot(8, (0,) * 6),
    lambda: p.Command(p.Type.CANCEL, 0, 1), lambda: p.Command(True, 1, 1),
    lambda: p.Command(p.Type.REPLACE, 1, 1), lambda: dataclasses.replace(command(), seq=True),
    lambda: dataclasses.replace(command(), credit=1),
    lambda: dataclasses.replace(command(), frozen_tick=1),
    lambda: p.Command(p.Type.CANCEL, 1, 1, expected_revision=1),
    lambda: p.Command(p.Type.ACK, 1, 1, expected_revision=1),
    lambda: p.Command(p.Type.RESERVE, 1, 1, queue_revision=1),
    lambda: p.Command(p.Type.RESERVE, 1, 1, source_us=1),
    lambda: p.Command(p.Type.RESERVE, 1, 1, frozen_tick=True),
    lambda: p.Command(1.0, 1, 1),
    lambda: p.Command(p.Type.RESERVE, 1, 1, expected_revision=0x100000000),
])
def test_python_rejects_invalid_values(make):
    with pytest.raises(p.ProtocolError):
        make()


def test_deeply_immutable_python_values():
    coordinates = [0] * 6
    knot = p.Knot(1, coordinates)
    coordinates[0] = 9999
    knots = [knot]
    cmd = p.Command(p.Type.REPLACE, 1, 0, knots=knots)
    knots.clear()
    assert cmd.knots == (p.Knot(1, (0,) * 6),)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cmd.seq = 2


def test_reservation_layout_and_invalid_lengths(cpp):
    reserve = p.Command(p.Type.RESERVE, 1, 2, frozen_tick=3, expected_revision=4)
    wire = p.encode(reserve)
    raw = p._cobs_decode(wire[:-1])[:-4]
    assert raw.hex() == "01050100000000000000020000000300000004000000"
    for cut in range(len(wire) + 1):
        assert run_cpp(cpp, [wire[:cut], wire[cut:]]) == ["C " + wire.hex()]
    for invalid in (raw[:-1], raw + b"\x00"):
        assert_both(cpp, semantic_packet(invalid), ["F"])
    replacement = p._cobs_decode(p.encode(command(1))[:-1])
    assert struct.unpack_from("<I", replacement, 22)[0] == 0xfffffffd
    assert replacement[26] == 1
    ack = p.Command(p.Type.ACK, 1, 2, queue_revision=0xffffffff)
    assert struct.unpack_from("<I", p._cobs_decode(p.encode(ack)[:-1]), 26)[0] == 0xffffffff


def test_revised_wire_budgets():
    # 8N1, one outstanding maximum data packet followed by reserved CANCEL.
    assert p.MAX_WIRE + len(p.encode(p.Command(p.Type.CANCEL, 1, 1))) == 209
    assert p.MAX_WIRE * 20 == 3780
    assert 209 < 256
    for baud, cancel_ms in [(115200, 18.1423611111), (230400, 9.0711805556), (460800, 4.5355902778)]:
        assert 209 * 10 * 1000 / baud == pytest.approx(cancel_ms)
    assert 3780 / (115200 / 10) == pytest.approx(0.328125)
