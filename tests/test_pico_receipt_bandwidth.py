"""Isolated exact-compression audit; does not change Runtime or HostSession."""
import dataclasses
import struct
import pytest
from scripts.analysis import audit_pico_receipt_bandwidth as a
from trueskate_ai.control import pico_link_protocol as p


def encode(messages,session=123):
    encoder=a.Encoder(session); blocks=[]
    for index,message in enumerate(messages): blocks.extend(encoder.push(message,index))
    final=encoder.flush(len(messages))
    if final: blocks.append(final)
    return blocks


def messages(count=50,session=123):
    return [p.Message(p.Type.EVENT,session,seq=i*17,event_seq=i+1,event=p.Event(p.EventKind.SUBMITTED if i%2==0 else p.EventKind.COMPLETE,timestamp_us=i*1000,session=session,token=i//2+1,completion_timestamp_known=bool(i%2))) for i in range(count)]


def reframe(raw):
    return p._cobs_encode(raw+struct.pack("<I",p.crc32c(raw)))+b"\0"


@pytest.mark.parametrize("profile",["all_up","moving60","pathological"])
def test_exact_profiles_and_measured_capacity(profile):
    result=a.audit(profile)
    assert result["roundtrip_exact"]
    assert result["events"]==6241  #6000 receipts+240 control events+Armed
    assert result["ack_bytes"]==40*38*6
    assert result["max_batch_us"]<=10000
    assert result["max_block_bytes"]<=256
    if profile=="pathological":
        assert result["line_load"]>1.3
    else:
        assert result["line_load"]<.86


def test_every_forwarded_kind_all_fields_and_extreme_deltas():
    receipts=[]
    kinds=[k for k in p.EventKind if k!=p.EventKind.SUBMIT_STARTED]
    for i in range(100):
        kind=kinds[i%len(kinds)]
        event=p.Event(kind,p.Fault(i%len(p.Fault)),timestamp_us=(1<<64)-1 if i%2 else 0,action_us=(1<<64)-1 if i%3 else 0,session=123,revision=(1<<64)-1-i,token=(1<<32)-1 if i%2 else 0,release=bool(i%2),repeat=bool(i%3),omitted=(1<<64)-1 if i%3 else 0,contacts=tuple(p.Contact(bool(i%2),10000 if (i+j)%2 else 0,9999 if i%3 else 1) for j in range(3)),completion_timestamp_known=bool(i%2))
        receipts.append(p.Message(p.Type.EVENT,123,(1<<32)-1-i,event_seq=i+1,event=event))
    blocks=encode(receipts); decoder=a.Decoder(123)
    assert [m for block in blocks for m in decoder.decode(block.wire)]==receipts
    assert all(len(block.wire)<=256 for block in blocks)
    assert {m.event.kind for m in receipts}==set(kinds)


def test_latched_gap_duplicate_reorder_and_fresh_reset():
    encoder=a.Encoder(123); blocks=[]
    for m in messages():
        blocks.extend(encoder.push(m,m.event.timestamp_us))
    blocks.append(encoder.flush(49000))
    assert len(blocks)>=4
    for bad_index in (0,1):
        decoder=a.Decoder(123)
        if bad_index: decoder.decode(blocks[0].wire)
        with pytest.raises(a.AuditError): decoder.decode(blocks[bad_index+1].wire)
        assert decoder.latched
        with pytest.raises(a.AuditError): decoder.decode(blocks[bad_index].wire)
        with pytest.raises(a.AuditError): decoder.reset(123)
        decoder.reset(456)
        fresh=encode(messages(1,456),456)[0]
        assert decoder.decode(fresh.wire)==tuple(messages(1,456))
    decoder=a.Decoder(123); decoder.decode(blocks[0].wire)
    with pytest.raises(a.AuditError): decoder.decode(blocks[0].wire)
    assert decoder.latched


def test_crc_corruption_latches_every_bit():
    block=encode(messages(3))[0]
    raw=p._cobs_decode(block.wire[:-1])
    for index in range(len(raw)):
        for bit in range(8):
            bad=bytearray(raw); bad[index]^=1<<bit
            wire=p._cobs_encode(bad)+b"\0"
            decoder=a.Decoder(123)
            with pytest.raises(a.AuditError): decoder.decode(wire)
            assert decoder.latched and not decoder.context


def test_bad_row_with_valid_crc_is_atomic_and_latched():
    block=encode(messages(3))[0]
    raw=p._cobs_decode(block.wire[:-1])[:-4]
    # First full row is81B; poison the next row after a valid message.
    bad=bytearray(raw); bad[a.HEADER.size+81]=255
    decoder=a.Decoder(123)
    with pytest.raises(a.AuditError): decoder.decode(reframe(bad))
    assert decoder.context=={} and decoder.expected_block==0 and decoder.latched
    with pytest.raises(a.AuditError): decoder.decode(block.wire)


def test_reset_flag_trailing_bytes_and_wrong_session_rejected():
    blocks=encode(messages(40))
    for mutate in (lambda b:b+b"\x01",lambda b:b[:2]+(456).to_bytes(8,"little")+b[10:],lambda b:b[:a.HEADER.size-1]+b"\x02"+b[a.HEADER.size:]):
        raw=p._cobs_decode(blocks[0].wire[:-1])[:-4]
        decoder=a.Decoder(123)
        with pytest.raises(a.AuditError): decoder.decode(reframe(mutate(raw)))
        assert decoder.latched


def test_input_gaps_irrelevant_kinds_and_deadline_are_explicit_errors():
    encoder=a.Encoder(123); values=messages(3)
    encoder.push(values[0],0)
    with pytest.raises(a.AuditError): encoder.push(values[2],1)
    with pytest.raises(a.AuditError): encoder.push(values[1],10001)
    assert encoder.flush(10000).emitted_us==10000
    encoder.push(values[1],10001)
    with pytest.raises(a.AuditError): encoder.flush(20002)
    with pytest.raises(a.AuditError): a.Encoder(123).push(dataclasses.replace(values[0],event=dataclasses.replace(values[0].event,kind=p.EventKind.SUBMIT_STARTED)),0)
    with pytest.raises(a.AuditError): a.Encoder(123).push(dataclasses.replace(values[0],session=0,event=dataclasses.replace(values[0].event,session=0)),0)


def test_complete_reference_survives_intervening_control_event():
    submitted=messages(1)[0]
    control=p.Message(p.Type.EVENT,123,77,event_seq=2,event=p.Event(p.EventKind.RESERVED,session=123,timestamp_us=200,revision=4))
    complete=p.Message(p.Type.EVENT,123,seq=99,event_seq=3,event=dataclasses.replace(submitted.event,kind=p.EventKind.COMPLETE,timestamp_us=150,revision=5,completion_timestamp_known=False))
    values=[submitted,control,complete]
    decoder=a.Decoder(123)
    assert [m for block in encode(values) for m in decoder.decode(block.wire)]==values


def test_packed_up_coordinates_and_nonzero_padding():
    state=(p.Contact(False,10000,9999),p.Contact(True,1234,5678),p.Contact(False,0,10000))
    assert len(a._state(state))==11 and a._unstate(a._state(state))==state
    bad=bytearray(a._state(state));bad[-1]|=128
    with pytest.raises(a.AuditError): a._unstate(bad)
    for value in (0,1,(1<<64)-1):
        encoded=a._signed(value)
        assert a._read_signed(encoded,0)==(value,len(encoded))
        encoded=a._signed(-value)
        assert a._read_signed(encoded,0)==(-value,len(encoded))
