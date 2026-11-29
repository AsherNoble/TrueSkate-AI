"""Experimental link v1: framing only, no handshake/arming session behavior.

Distinct types16+ share the motion protocol's version/header and CRC32C. Times
are extended monotonic uint64 microseconds. Event timestamp uncertainty is
preserved, never replaced by serial receipt time. At500Hz, Submitted+Complete
is1000 EVENT packets/s *80B =80KB/s (40% of2Mbaud8N1); other telemetry adds load.
"""
from dataclasses import dataclass
from enum import IntEnum
import struct

from .pico_protocol import ProtocolError, VERSION, crc32c

MAX_RAW = 254
MAX_ENCODED = 255
MAX_WIRE = 256
EVENT_WIRE = 80


class Type(IntEnum):
    HELLO = 16
    CHALLENGE = 17
    PING = 18
    PONG = 19
    ARM = 20
    ARMED = 21
    EVENT = 22
    NEUTRAL = 23


class EventKind(IntEnum):
    ARMED = 0
    RESERVED = 1
    ADMITTED = 2
    REJECTED_PLAN = 3
    SUBMIT_STARTED = 4
    BUSY = 5
    SUBMISSION_REJECTED = 6
    SUBMITTED = 7
    COMPLETE = 8
    REPEAT_OMITTED = 9
    UNCERTAIN_FAILURE = 10
    DISARMED = 11


class Fault(IntEnum):
    NONE = 0
    CANCELLED = 1
    WATCHDOG = 2
    UNDERRUN = 3
    LATE = 4
    REJECTED = 5
    TRANSFER_FAILED = 6
    COMPLETION_PROTOCOL = 7
    TELEMETRY_OVERFLOW = 8
    CLOCK_REVERSED = 9
    DISCONNECTED = 10


# Explicit neutral evidence; stateful handler must require exactly3 before ARM.
SUBMITTED_NEUTRAL = 1
COMPLETED_NEUTRAL = 2
RELEASE_PENDING = 4
IN_FLIGHT = 8


def _uint(value, bits, name):
    if type(value) is not int or not 0 <= value < (1 << bits):
        raise ProtocolError(f"invalid {name}")


def _enum(value, enum):
    if type(value) not in (int, enum):
        raise ProtocolError("invalid enum")
    try:
        return enum(value)
    except ValueError as exc:
        raise ProtocolError("unknown enum") from exc


@dataclass(frozen=True)
class Contact:
    down: bool = False
    x: int = 0
    y: int = 0

    def __post_init__(self):
        if type(self.down) is not bool:
            raise ProtocolError("invalid down flag")
        for value in (self.x, self.y):
            _uint(value, 16, "coordinate")
            if value > 10000:
                raise ProtocolError("coordinate exceeds10000")


@dataclass(frozen=True)
class Event:
    kind: EventKind
    fault: Fault = Fault.NONE
    timestamp_us: int = 0
    action_us: int = 0
    session: int = 0
    revision: int = 0
    token: int = 0
    release: bool = False
    repeat: bool = False
    omitted: int = 0
    contacts: tuple[Contact, ...] = (Contact(), Contact(), Contact())
    completion_timestamp_known: bool = False

    def __post_init__(self):
        object.__setattr__(self, "kind", _enum(self.kind, EventKind))
        object.__setattr__(self, "fault", _enum(self.fault, Fault))
        for name in ("timestamp_us", "action_us", "session", "revision", "omitted"):
            _uint(getattr(self, name), 64, name)
        _uint(self.token, 32, "token")
        for value in (self.release, self.repeat, self.completion_timestamp_known):
            if type(value) is not bool:
                raise ProtocolError("invalid event flag")
        object.__setattr__(self, "contacts", tuple(self.contacts))
        if len(self.contacts) != 3 or not all(isinstance(c, Contact) for c in self.contacts):
            raise ProtocolError("three contacts required")


_SCHEMAS = {
    Type.HELLO: ("<Q", ("host_nonce",)),
    Type.CHALLENGE: ("<QQQQB", ("boot_challenge", "host_nonce", "device_rx_us", "device_tx_us", "neutral_flags")),
    Type.PING: ("<QQQ", ("boot_challenge", "host_nonce", "host_tx_us")),
    Type.PONG: ("<QQQQQ", ("boot_challenge", "host_nonce", "host_tx_us", "device_rx_us", "device_tx_us")),
    Type.ARM: ("<QQQ", ("boot_challenge", "host_nonce", "origin_us")),
    Type.ARMED: ("<QQQQB", ("boot_challenge", "host_nonce", "origin_us", "device_us", "neutral_flags")),
    Type.NEUTRAL: ("<QQQB", ("boot_challenge", "host_nonce", "device_us", "neutral_flags")),
}
_FIELDS = ("host_nonce", "boot_challenge", "host_tx_us", "device_rx_us", "device_tx_us", "origin_us", "device_us", "neutral_flags", "event_seq")


@dataclass(frozen=True)
class Message:
    kind: Type
    session: int = 0
    seq: int = 0
    host_nonce: int = 0
    boot_challenge: int = 0
    host_tx_us: int = 0
    device_rx_us: int = 0
    device_tx_us: int = 0
    origin_us: int = 0
    device_us: int = 0
    neutral_flags: int = 0
    event_seq: int = 0
    event: Event | None = None

    def __post_init__(self):
        object.__setattr__(self, "kind", _enum(self.kind, Type))
        _uint(self.session, 64, "session")
        _uint(self.seq, 32, "seq")
        for name in _FIELDS:
            _uint(getattr(self, name), 8 if name == "neutral_flags" else 64, name)
        if self.neutral_flags & ~15:
            raise ProtocolError("reserved neutral flags")
        allowed = {"event_seq"} if self.kind == Type.EVENT else set(_SCHEMAS[self.kind][1])
        if any(getattr(self, name) for name in _FIELDS if name not in allowed):
            raise ProtocolError("irrelevant fields")
        if "host_nonce" in allowed and not self.host_nonce:
            raise ProtocolError("zero host nonce")
        if "boot_challenge" in allowed and not self.boot_challenge:
            raise ProtocolError("zero boot challenge")
        if self.kind == Type.HELLO and self.session:
            raise ProtocolError("prearm session must be zero")
        if self.kind in (Type.CHALLENGE, Type.ARM, Type.ARMED, Type.NEUTRAL) and not self.session:
            raise ProtocolError("zero armed session")
        if self.kind == Type.EVENT:
            if not self.event_seq or not isinstance(self.event, Event) or self.event.session != self.session:
                raise ProtocolError("invalid event envelope")
        elif self.event is not None:
            raise ProtocolError("irrelevant event")


def _cobs_encode(raw):
    out = bytearray([0]); code_at = 0; code = 1
    for byte in raw:
        if not byte:
            out[code_at] = code; code_at = len(out); out.append(0); code = 1
        else:
            out.append(byte); code += 1
            if code == 255:
                out[code_at] = code; code_at = len(out); out.append(0); code = 1
    out[code_at] = code
    return bytes(out)


def _cobs_decode(encoded):
    if not encoded or len(encoded) > MAX_ENCODED:
        raise ProtocolError("encoded length")
    out = bytearray(); pos = 0
    while pos < len(encoded):
        code = encoded[pos]; pos += 1
        if not code or pos + code - 1 > len(encoded):
            raise ProtocolError("COBS")
        block = encoded[pos:pos + code - 1]
        if 0 in block:
            raise ProtocolError("embedded delimiter")
        out.extend(block); pos += code - 1
        if code != 255 and pos < len(encoded):
            out.append(0)
        if len(out) > MAX_RAW:
            raise ProtocolError("decoded length")
    return bytes(out)


def encode(message: Message) -> bytes:
    if not isinstance(message, Message):
        raise ProtocolError("Message required")
    raw = bytearray(struct.pack("<BBQI", VERSION, message.kind, message.session, message.seq))
    if message.kind == Type.EVENT:
        e = message.event
        flags = int(e.release) | (int(e.repeat) << 1) | (int(e.completion_timestamp_known) << 2)
        raw.extend(struct.pack("<QBBBQQQIQ", message.event_seq, e.kind, e.fault, flags, e.timestamp_us, e.action_us, e.revision, e.token, e.omitted))
        mask = sum(int(c.down) << i for i, c in enumerate(e.contacts))
        raw.extend(struct.pack("<B6H", mask, *(v for c in e.contacts for v in (c.x, c.y))))
    else:
        fmt, names = _SCHEMAS[message.kind]
        raw.extend(struct.pack(fmt, *(getattr(message, name) for name in names)))
    raw.extend(struct.pack("<I", crc32c(raw)))
    wire = _cobs_encode(raw) + b"\0"
    if len(wire) > MAX_WIRE:
        raise ProtocolError("wire length")
    return wire


packet = encode


def decode(encoded: bytes) -> Message:
    """One encoded packet WITHOUT trailing zero; never mutate session state."""
    raw = _cobs_decode(encoded)
    if len(raw) < 18 or crc32c(raw[:-4]) != struct.unpack_from("<I", raw, len(raw)-4)[0]:
        raise ProtocolError("length or CRC")
    version, kind, session, seq = struct.unpack_from("<BBQI", raw)
    if version != VERSION:
        raise ProtocolError("version")
    kind = _enum(kind, Type)
    if kind == Type.EVENT:
        if len(raw) != 78:
            raise ProtocolError("event length")
        event_seq, ek, fault, flags, timestamp, action, revision, token, omitted = struct.unpack_from("<QBBBQQQIQ", raw, 14)
        if flags & ~7:
            raise ProtocolError("event reserved flags")
        mask, *coords = struct.unpack_from("<B6H", raw, 61)
        if mask & ~7:
            raise ProtocolError("contact reserved bits")
        contacts = tuple(Contact(bool(mask & (1 << i)), *coords[i*2:i*2+2]) for i in range(3))
        event = Event(ek, fault, timestamp, action, session, revision, token, bool(flags & 1), bool(flags & 2), omitted, contacts, bool(flags & 4))
        return Message(kind, session, seq, event_seq=event_seq, event=event)
    fmt, names = _SCHEMAS[kind]
    if len(raw) != 18 + struct.calcsize(fmt):
        raise ProtocolError("payload length")
    return Message(kind, session, seq, **dict(zip(names, struct.unpack_from(fmt, raw, 14))))


@dataclass(frozen=True)
class Result:
    message: Message | None = None
    error: str | None = None


class Receiver:
    def __init__(self):
        self._storage = bytearray(MAX_ENCODED)
        self._size = 0
        self._overflow = False

    def feed(self, data: bytes, budget: int | None = None) -> list[Result]:
        """Consume min(len(data),budget); caller retains the unconsumed suffix."""
        if budget is None:
            budget = len(data)
        _uint(budget, 32, "budget")
        results = []
        for byte in memoryview(data)[:budget]:
            if byte:
                if self._size == MAX_ENCODED:
                    self._overflow = True
                elif not self._overflow:
                    self._storage[self._size] = byte; self._size += 1
                continue
            if self._overflow:
                results.append(Result(error="oversize"))
            elif self._size:
                try:
                    results.append(Result(message=decode(bytes(self._storage[:self._size]))))
                except ProtocolError as exc:
                    results.append(Result(error=str(exc)))
            self._size = 0; self._overflow = False
        return results
