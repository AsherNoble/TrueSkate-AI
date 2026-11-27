"""OFFLINE receipt compression experiment. Not a Runtime/HostSession wire format.

PYTHONPATH=src python scripts/analysis/audit_pico_receipt_bandwidth.py

Stateful blocks carry <=10ms of receipt arrivals, not rounded event times.
A gap/CRC fault latches the decoder until an EXPLICIT reset(session), which a
real adapter would permit only after a fresh validated handshake. No transport,
firmware or session authority is provided here. ACK traffic is budgeted separately.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import random
import struct
from trueskate_ai.control import pico_link_protocol as p

VERSION, BLOCK_TYPE = 1, 24
MAX_RAW, MAX_WIRE, MAX_BATCH_US = 254, 256, 10000
HEADER = struct.Struct("<BBQIQBB")  # version,type,session,blockseq,firsteventseq,count,reset
PAYLOAD_MAX = MAX_RAW - HEADER.size - 4
_FULL = 128


class AuditError(ValueError):
    pass


def _varint(value: int) -> bytes:
    if not 0 <= value < 1 << 65:
        raise AuditError("varint width")
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128); value >>= 7
    out.append(value)
    return bytes(out)


def _signed(value: int) -> bytes:
    return _varint(2 * value if value >= 0 else -2 * value - 1)


def _read(data: bytes, at: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if at >= len(data):
            raise AuditError("truncated varint")
        byte = data[at]; at += 1
        value |= (byte & 127) << shift
        if not byte & 128:
            if value >= 1 << 65 or (shift and byte == 0):
                raise AuditError("noncanonical or oversized varint")
            return value, at
    raise AuditError("oversized varint")


def _read_signed(data: bytes, at: int) -> tuple[int, int]:
    value, at = _read(data, at)
    return (value >> 1) if not value & 1 else -(value >> 1) - 1, at


def _state(contacts: tuple[p.Contact, ...]) -> bytes:
    # Three down bits plus six14-bit exact0..10000 coordinates =87bits.
    bits = sum(int(c.down) << i for i, c in enumerate(contacts))
    shift = 3
    for contact in contacts:
        for coordinate in (contact.x, contact.y):
            bits |= coordinate << shift; shift += 14
    return bits.to_bytes(11, "little")


def _unstate(data: bytes) -> tuple[p.Contact, ...]:
    if len(data) != 11:
        raise AuditError("truncated state")
    bits = int.from_bytes(data, "little")
    if bits >> 87:
        raise AuditError("nonzero state padding")
    mask, shift, values = bits & 7, 3, []
    for _ in range(6):
        values.append((bits >> shift) & 16383); shift += 14
    return tuple(p.Contact(bool(mask & (1 << i)), *values[i*2:i*2+2]) for i in range(3))


def _base(context: dict, kind: p.EventKind) -> p.Message | None:
    # Exactly ONE latest Submitted is available: current executor has <=1
    # outstanding accepted report. Complete may interleave with control events.
    return context.get(p.EventKind.SUBMITTED if kind == p.EventKind.COMPLETE else kind)


def _token(base: p.Message, kind: p.EventKind) -> int:
    return base.event.token + (kind == p.EventKind.SUBMITTED)


def _check(message: p.Message):
    if message.kind != p.Type.EVENT or not message.session or message.event.kind == p.EventKind.SUBMIT_STARTED:
        raise AuditError("only currently forwarded Runtime Events are in scope")


def _row(message: p.Message, context: dict) -> bytes:
    _check(message)
    event = message.event
    base = _base(context, event.kind)
    if base is None:
        return bytes([_FULL]) + p.encode(message)
    prior = base.event
    flags = int(event.release) | (int(event.repeat) << 1) | (int(event.completion_timestamp_known) << 2)
    opcode = int(event.kind) | (flags << 4)
    mask = 0; fields = bytearray()
    for bit, name, previous in [(0,"action_us",prior.action_us),(1,"revision",prior.revision),(2,"token",_token(base,event.kind))]:
        value = getattr(event, name)
        if value != previous:
            mask |= 1 << bit; fields.extend(_signed(value - previous))
    if event.contacts != prior.contacts:
        mask |= 8; fields.extend(_state(event.contacts))
    for bit, value, previous in [(4,int(event.fault),int(prior.fault)),(5,event.omitted,prior.omitted),(6,message.seq,base.seq)]:
        if value != previous:
            mask |= 1 << bit; fields.extend(_signed(value - previous))
    row = bytes([opcode,mask]) + _signed(event.timestamp_us-prior.timestamp_us) + fields
    return row if len(row) < 81 else bytes([_FULL]) + p.encode(message)


def _decode_row(data: bytes, at: int, context: dict, session: int, event_seq: int):
    if at >= len(data):
        raise AuditError("missing row")
    opcode=data[at]; at+=1
    if opcode == _FULL:
        if at+80 > len(data) or data[at+79] != 0:
            raise AuditError("truncated full Event")
        message=p.decode(data[at:at+79]); at+=80
        if message.session != session or message.event_seq != event_seq:
            raise AuditError("full Event identity mismatch")
    else:
        if opcode & 128 or at >= len(data):
            raise AuditError("invalid row opcode")
        kind=p.EventKind(opcode & 15); flags=opcode >> 4
        base=_base(context,kind)
        if base is None:
            raise AuditError("missing context")
        mask=data[at]; at+=1
        if mask & 128:
            raise AuditError("reserved field mask")
        delta,at=_read_signed(data,at)
        prior=base.event
        changes={"timestamp_us":prior.timestamp_us+delta,"action_us":prior.action_us,"revision":prior.revision,"token":_token(base,kind)}
        for bit,name in [(0,"action_us"),(1,"revision"),(2,"token")]:
            if mask & (1 << bit):
                delta,at=_read_signed(data,at); changes[name]+=delta
        contacts=prior.contacts
        if mask & 8:
            contacts=_unstate(data[at:at+11]); at+=11
        fault,omitted,seq=int(prior.fault),prior.omitted,base.seq
        for bit,name in [(4,"fault"),(5,"omitted"),(6,"seq")]:
            if mask & (1 << bit):
                delta,at=_read_signed(data,at)
                if name=="fault": fault+=delta
                elif name=="omitted": omitted+=delta
                else: seq+=delta
        event=p.Event(kind, fault, session=session, **changes, contacts=contacts, omitted=omitted, release=bool(flags&1), repeat=bool(flags&2), completion_timestamp_known=bool(flags&4))
        message=p.Message(p.Type.EVENT,session,seq,event_seq=event_seq,event=event)
    _check(message)
    context[message.event.kind]=message
    return message,at


@dataclass(frozen=True)
class Block:
    wire: bytes
    opened_us: int
    emitted_us: int
    events: int


class Encoder:
    def __init__(self, session: int):
        if type(session) is not int or not 0 < session < 1 << 64:
            raise AuditError("invalid session")
        self.session=session; self.context={}; self.block_seq=0; self.last_event=None
        self.payload=bytearray(); self.count=0; self.first_event=0; self.opened=0; self.last_arrival=0

    def flush(self, now_us: int) -> Block | None:
        if now_us < self.last_arrival:
            raise AuditError("arrival clock reversed")
        if not self.count: return None
        if now_us-self.opened > MAX_BATCH_US:
            raise AuditError("caller missed10ms flush deadline")
        if self.block_seq >= 1 << 32:
            raise AuditError("block sequence exhausted")
        raw=HEADER.pack(VERSION,BLOCK_TYPE,self.session,self.block_seq,self.first_event,self.count,int(self.block_seq==0))+self.payload
        raw+=struct.pack("<I",p.crc32c(raw))
        wire=p._cobs_encode(raw)+b"\0"
        if len(wire)>MAX_WIRE: raise AuditError("wire capacity")
        block=Block(wire,self.opened,now_us,self.count)
        self.block_seq+=1; self.payload.clear(); self.count=0
        return block

    def push(self, message: p.Message, arrival_us: int) -> list[Block]:
        _check(message)
        if message.session != self.session or (self.last_event is not None and message.event_seq != self.last_event+1):
            raise AuditError("input session/event gap")
        if arrival_us < self.last_arrival:
            raise AuditError("arrival clock reversed")
        result=[]
        if self.count and arrival_us-self.opened >= MAX_BATCH_US:
            # Never backdate an emission if the caller forgot its timer poll.
            block=self.flush(arrival_us)
            result.append(block)
        row=_row(message,self.context)
        if self.count and (len(self.payload)+len(row)>PAYLOAD_MAX or self.count==255):
            result.append(self.flush(arrival_us))
        if not self.count:
            self.opened=arrival_us; self.first_event=message.event_seq
        self.payload.extend(row); self.count+=1
        self.context[message.event.kind]=message
        self.last_event=message.event_seq; self.last_arrival=arrival_us
        return result


class Decoder:
    def __init__(self, session: int): self.reset(session)

    def reset(self, session: int):
        """Explicit external fresh-handshake boundary, never invoked by a packet."""
        if type(session) is not int or not 0 < session < 1 << 64: raise AuditError("invalid session")
        if getattr(self,"session",None)==session:
            raise AuditError("reset requires a fresh externally validated session")
        self.session=session; self.context={}; self.expected_block=0; self.next_event=None; self.latched=False

    def decode(self, wire: bytes) -> tuple[p.Message,...]:
        if self.latched: raise AuditError("decoder latched; explicit reset required")
        try:
            if not wire or wire[-1]!=0 or len(wire)>MAX_WIRE: raise AuditError("wire shape")
            raw=p._cobs_decode(wire[:-1])
            if len(raw)<HEADER.size+4 or p.crc32c(raw[:-4]) != struct.unpack_from("<I",raw,len(raw)-4)[0]: raise AuditError("CRC/length")
            version,kind,session,block_seq,first,count,flags=HEADER.unpack_from(raw)
            if version!=VERSION or kind!=BLOCK_TYPE or session!=self.session or block_seq!=self.expected_block or not count or flags!=int(block_seq==0): raise AuditError("block identity/gap/reset")
            if self.next_event is not None and first!=self.next_event: raise AuditError("event gap")
            if first==0 or first+count-1 >= 1 << 64: raise AuditError("event sequence range")
            context=dict(self.context); out=[]; at=HEADER.size; payload=raw[:-4]
            for index in range(count):
                message,at=_decode_row(payload,at,context,session,first+index); out.append(message)
            if at!=len(payload): raise AuditError("trailing bytes")
            self.context=context; self.expected_block+=1; self.next_event=first+count
            return tuple(out)
        except (ValueError,TypeError,struct.error,IndexError) as exc:
            self.latched=True
            raise AuditError(str(exc)) from exc


def profile(name: str, seconds: int=6):
    """Declared synthetic load, not a hardware timing measurement."""
    rng=random.Random(7); session=123; seq=0; revision=1; previous_frame=-1
    events=[]
    def add(kind,t,**fields):
        nonlocal seq
        seq+=1
        events.append((p.Message(p.Type.EVENT,session,event_seq=seq,event=p.Event(kind,timestamp_us=t,session=session,revision=revision,**fields)),t))
    add(p.EventKind.ARMED,0)
    for token,t in enumerate(range(2000,seconds*1000000+1,2000),1):
        if t%50000==0:
            revision+=1; add(p.EventKind.RESERVED,t-60)
            revision+=1; add(p.EventKind.ADMITTED,t-30)
        frame=int(t*60//1000000)
        if name=="pathological": frame=token
        changed=frame!=previous_frame; previous_frame=frame
        action=t if name=="pathological" else ((frame*1000000+60*2000-1)//(60*2000))*2000
        if changed: revision+=1
        if name=="all_up": contacts=(p.Contact(),)*3
        elif name=="moving60": contacts=tuple(p.Contact(True,(frame*137+i*991)%10001,(frame*211+i*1237)%10001) for i in range(3))
        elif name=="pathological": contacts=tuple(p.Contact(bool(rng.randrange(2)),rng.randrange(10001),rng.randrange(10001)) for _ in range(3))
        else: raise AuditError("unknown profile")
        fields=dict(action_us=action,token=token,contacts=contacts,repeat=not changed)
        add(p.EventKind.SUBMITTED,t,**fields)
        add(p.EventKind.COMPLETE,t+150,completion_timestamp_known=True,**fields)
    return events


def audit(name: str, seconds: int=6) -> dict:
    arrivals=profile(name,seconds); encoder=Encoder(123); blocks=[]
    for message,t in arrivals: blocks.extend(encoder.push(message,t))
    final=encoder.flush(arrivals[-1][1])
    if final: blocks.append(final)
    decoder=Decoder(123); decoded=[]
    for block in blocks: decoded.extend(decoder.decode(block.wire))
    if decoded != [m for m,_ in arrivals]: raise AssertionError("lossy roundtrip")
    #20Hz RESERVE +20Hz REPLACE replies, each38 wire bytes, full duplex.
    ack_bytes=40*38*seconds
    total=sum(len(b.wire) for b in blocks)+ack_bytes
    # FIFO wire serializer; conservatively cluster each RESERVE/REPLACE's
    # two38B ACKs into one76B burst every50ms. Receipts appear atflush.
    # Queue timestamps/size model physical8N1 only, no OS/USB latency assertion.
    traffic=[(b.emitted_us,len(b.wire)) for b in blocks]
    traffic.extend((t,76) for t in range(50000,seconds*1000000+1,50000))
    free_at=0.0; peak_delay=0.0
    for at,size in sorted(traffic):
        free_at=max(free_at,float(at))+size*10000000/115200
        peak_delay=max(peak_delay,free_at-at)
    return dict(profile=name,seconds=seconds,events=len(arrivals),blocks=len(blocks),max_block_bytes=max(len(b.wire) for b in blocks),max_batch_us=max(b.emitted_us-b.opened_us for b in blocks),receipt_bytes=sum(len(b.wire) for b in blocks),ack_bytes=ack_bytes,total_bytes_per_second=round(total/seconds,3),line_load=round(total/seconds/11520,5),serialization_queue_peak_ms=round(peak_delay/1000,3),roundtrip_exact=True)


if __name__=="__main__":
    print(json.dumps([audit(name) for name in ("all_up","moving60","pathological")],indent=2))
