"""Pico stream framing for policy knots (v1) and timed path segments (v2).

The receiver reports an overlong frame only at its delimiter, after discarding
its remainder. Clock, lease, sequence and admission policy belong to the executor.

Unreleased v1 includes revision-checked REPLACE/RESERVE: maximum wire sizes
are REPLACE189, CANCEL20, ACK/STATUS38, RESERVE28 bytes. One maximum data
packet plus reserved CANCEL is209 bytes, within256 usable RX bytes.
TIMED_REPLACE carries up to nine 17-byte source segments in a 187-byte packet.
"""
from dataclasses import dataclass
from enum import IntEnum
import struct

VERSION = 1
TIMED_VERSION = 2
TIMED_VERSIONS = {2000: TIMED_VERSION, 5000: 3}
MAX_KNOTS = 12
MAX_SEGMENTS = 9
MAX_SPAN_TICKS = 6
MAX_RAW = 187
MAX_ENCODED = 188
MAX_WIRE = 189


class Type(IntEnum):
    REPLACE = 1
    CANCEL = 2
    ACK = 3
    STATUS = 4
    RESERVE = 5
    TIMED_REPLACE = 6


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class Knot:
    mask: int
    coords: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "coords", tuple(self.coords))
        _uint(self.mask, 7, "mask")
        if len(self.coords) != 6:
            raise ProtocolError("six coordinates required")
        for value in self.coords:
            _uint(value, 10000, "coordinate")


@dataclass(frozen=True)
class TimedSegment:
    """One original linear segment, in microseconds relative to the window start."""
    flags: int
    t0_us: int
    t1_us: int
    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self):
        _uint(self.flags, 15, "segment flags")
        if self.flags & 3 == 3:
            raise ProtocolError("unknown finger")
        if any(type(t) is not int or abs(t) > 1_800_000_000 for t in (self.t0_us, self.t1_us)):
            raise ProtocolError("invalid relative segment time")
        if self.t0_us >= self.t1_us:
            raise ProtocolError("segment must have positive duration")
        for value in (self.x0, self.y0, self.x1, self.y1):
            _uint(value, 10000, "coordinate")


@dataclass(frozen=True)
class Command:
    kind: Type
    session: int
    seq: int
    source_us: int = 0
    start_tick: int = 0
    knots: tuple[Knot, ...] = ()
    device_us: int = 0
    committed_until: int = 0
    stored_until: int = 0
    credit: int = 0
    flags: int = 0
    expected_revision: int = 0
    queue_revision: int = 0
    frozen_tick: int = 0
    span_ticks: int = 0
    segments: tuple[TimedSegment, ...] = ()
    report_step_us: int = 2000

    def __post_init__(self):
        if type(self.kind) not in (int, Type):
            raise ProtocolError("unknown type")
        try:
            object.__setattr__(self, "kind", Type(self.kind))
        except (ValueError, TypeError) as exc:
            raise ProtocolError("unknown type") from exc
        object.__setattr__(self, "knots", tuple(self.knots))
        object.__setattr__(self, "segments", tuple(self.segments))
        _uint(self.span_ticks, MAX_SPAN_TICKS, "span_ticks")
        _uint(self.session, (1 << 64) - 1, "session")
        if not self.session:
            raise ProtocolError("zero session")
        for name in ("seq", "source_us", "start_tick", "device_us", "committed_until", "stored_until", "expected_revision", "queue_revision", "frozen_tick"):
            _uint(getattr(self, name), 0xffffffff, name)
        _uint(self.credit, 1, "credit")
        # V1 only defines flags bits 0..3 (fault/disarmed/USB-busy/release-pending).
        _uint(self.flags, 15, "flags")
        allowed = {
            Type.REPLACE: {"source_us", "start_tick", "expected_revision"},
            Type.TIMED_REPLACE: {"source_us", "start_tick", "expected_revision"},
            Type.RESERVE: {"frozen_tick", "expected_revision"},
            Type.ACK: {"device_us", "committed_until", "stored_until", "queue_revision", "credit", "flags"},
            Type.STATUS: {"device_us", "committed_until", "stored_until", "queue_revision", "credit", "flags"},
            Type.CANCEL: set(),
        }[self.kind]
        for name in ("source_us", "start_tick", "expected_revision", "queue_revision", "frozen_tick", "device_us", "committed_until", "stored_until", "credit", "flags"):
            if name not in allowed and getattr(self, name):
                raise ProtocolError(f"unexpected {name}")
        if self.kind == Type.REPLACE:
            if not 1 <= len(self.knots) <= MAX_KNOTS or not all(isinstance(k, Knot) for k in self.knots):
                raise ProtocolError("invalid knots")
        elif self.knots:
            raise ProtocolError("unexpected knots")
        if type(self.report_step_us) is not int or self.report_step_us not in TIMED_VERSIONS:
            raise ProtocolError("unsupported physical report grid")
        if self.kind != Type.TIMED_REPLACE and self.report_step_us != 2000:
            raise ProtocolError("physical grid is only defined for timed motion")
        if self.kind == Type.TIMED_REPLACE:
            if not self.span_ticks or len(self.segments) > MAX_SEGMENTS or not all(
                    isinstance(s, TimedSegment) for s in self.segments):
                raise ProtocolError("invalid timed window")
        elif self.span_ticks or self.segments:
            raise ProtocolError("unexpected timed window")


def _uint(value, maximum, name):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ProtocolError(f"invalid {name}")


def _crc32c_byte(value):
    for _ in range(8):
        value = (value >> 1) ^ (0x82f63b78 if value & 1 else 0)
    return value


_CRC32C_TABLE = tuple(_crc32c_byte(value) for value in range(256))


def crc32c(data: bytes) -> int:
    crc = 0xffffffff
    for byte in data:
        crc = (crc >> 8) ^ _CRC32C_TABLE[(crc ^ byte) & 0xff]
    return crc ^ 0xffffffff


def _cobs_encode(raw: bytes) -> bytes:
    out = bytearray([0])
    code_index, code = 0, 1
    for byte in raw:
        if byte == 0:
            out[code_index] = code
            code_index, code = len(out), 1
            out.append(0)
        else:
            out.append(byte)
            code += 1
            if code == 255:
                out[code_index] = code
                code_index, code = len(out), 1
                out.append(0)
    out[code_index] = code
    return bytes(out)


def _cobs_decode(encoded: bytes) -> bytes:
    if not encoded or len(encoded) > MAX_ENCODED:
        raise ProtocolError("invalid encoded length")
    raw = bytearray()
    pos = 0
    while pos < len(encoded):
        code = encoded[pos]
        pos += 1
        if not code or pos + code - 1 > len(encoded):
            raise ProtocolError("invalid COBS")
        block = encoded[pos:pos + code - 1]
        if 0 in block:
            raise ProtocolError("embedded delimiter")
        raw.extend(block)
        pos += code - 1
        if code != 255 and pos < len(encoded):
            raw.append(0)
        if len(raw) > MAX_RAW:
            raise ProtocolError("decoded length exceeded")
    return bytes(raw)


def encode(command: Command) -> bytes:
    if not isinstance(command, Command):
        raise ProtocolError("Command required")
    version = TIMED_VERSIONS[command.report_step_us] if command.kind == Type.TIMED_REPLACE else VERSION
    raw = bytearray(struct.pack("<BBQI", version, command.kind, command.session, command.seq))
    if command.kind == Type.REPLACE:
        raw.extend(struct.pack("<IIIB", command.source_us, command.start_tick, command.expected_revision, len(command.knots)))
        for knot in command.knots:
            raw.extend(struct.pack("<B6H", knot.mask, *knot.coords))
    elif command.kind == Type.TIMED_REPLACE:
        raw.extend(struct.pack("<IIIBB", command.source_us, command.start_tick, command.expected_revision,
                               command.span_ticks, len(command.segments)))
        for s in command.segments:
            raw.extend(struct.pack("<Bii4H", s.flags, s.t0_us, s.t1_us, s.x0, s.y0, s.x1, s.y1))
    elif command.kind == Type.RESERVE:
        raw.extend(struct.pack("<II", command.frozen_tick, command.expected_revision))
    elif command.kind in (Type.ACK, Type.STATUS):
        raw.extend(struct.pack("<IIIIBB", command.device_us, command.committed_until, command.stored_until, command.queue_revision, command.credit, command.flags))
    raw.extend(struct.pack("<I", crc32c(raw)))
    return _cobs_encode(raw) + b"\0"


def decode(encoded: bytes) -> Command:
    """Decode one packet, excluding its zero delimiter."""
    raw = _cobs_decode(encoded)
    if len(raw) < 18 or crc32c(raw[:-4]) != struct.unpack_from("<I", raw, len(raw) - 4)[0]:
        raise ProtocolError("length or CRC")
    version, kind, session, seq = struct.unpack_from("<BBQI", raw)
    if kind == Type.TIMED_REPLACE:
        if version not in TIMED_VERSIONS.values() or len(raw) < 32:
            raise ProtocolError("invalid timed version/length")
        source, start, revision, span, count = struct.unpack_from("<IIIBB", raw, 14)
        if count > MAX_SEGMENTS or len(raw) != 32 + count * 17:
            raise ProtocolError("timed length/count")
        segments = tuple(TimedSegment(*fields) for fields in struct.iter_unpack("<Bii4H", raw[28:-4]))
        return Command(Type.TIMED_REPLACE, session, seq, source_us=source, start_tick=start,
                       expected_revision=revision, span_ticks=span, segments=segments,
                       report_step_us=next(step for step, code in TIMED_VERSIONS.items() if code == version))
    if version != VERSION:
        raise ProtocolError("unknown version")
    if kind == Type.REPLACE:
        if len(raw) < 31:
            raise ProtocolError("short replace")
        source_us, start_tick, expected_revision, count = struct.unpack_from("<IIIB", raw, 14)
        if not 1 <= count <= MAX_KNOTS or len(raw) != 31 + count * 13:
            raise ProtocolError("replace length/count")
        knots = []
        for pos in range(27, 27 + count * 13, 13):
            mask, *coords = struct.unpack_from("<B6H", raw, pos)
            knots.append(Knot(mask, tuple(coords)))
        return Command(Type.REPLACE, session, seq, source_us, start_tick, tuple(knots), expected_revision=expected_revision)
    if kind == Type.CANCEL and len(raw) == 18:
        return Command(Type.CANCEL, session, seq)
    if kind == Type.RESERVE and len(raw) == 26:
        frozen_tick, expected_revision = struct.unpack_from("<II", raw, 14)
        return Command(Type.RESERVE, session, seq, frozen_tick=frozen_tick, expected_revision=expected_revision)
    if kind in (Type.ACK, Type.STATUS) and len(raw) == 36:
        device_us, committed, stored, queue_revision, credit, flags = struct.unpack_from("<IIIIBB", raw, 14)
        return Command(Type(kind), session, seq, device_us=device_us, committed_until=committed, stored_until=stored, queue_revision=queue_revision, credit=credit, flags=flags)
    raise ProtocolError("unknown type or invalid length")


@dataclass(frozen=True)
class Result:
    command: Command | None = None
    error: str | None = None


class Receiver:
    def __init__(self):
        self._encoded = bytearray(MAX_ENCODED)
        self._size = 0
        self._overflow = False

    def feed(self, data: bytes, budget: int | None = None) -> list[Result]:
        """Consume at most budget bytes; caller retains data[budget:] when bounded."""
        if budget is None:
            budget = len(data)
        _uint(budget, 0xffffffff, "budget")
        results = []
        for byte in memoryview(data)[:budget]:
            if byte:
                if self._size == MAX_ENCODED:
                    self._overflow = True
                elif not self._overflow:
                    self._encoded[self._size] = byte
                    self._size += 1
                continue
            if self._overflow:
                results.append(Result(error="oversize"))
            elif self._size:
                try:
                    results.append(Result(command=decode(bytes(self._encoded[:self._size]))))
                except ProtocolError as exc:
                    results.append(Result(error=str(exc)))
            # Empty delimiters are harmless synchronization padding.
            self._size = 0
            self._overflow = False
        return results
