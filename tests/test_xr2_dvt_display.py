import asyncio
import io
import json
from pathlib import Path
import struct
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'ops'))
from xr2_timed_paths.frame_witness import display_events as ev, dvt_display


ON_GLASS, REPEAT, LAYER = (0x31800000 | code << 2 for code in (0xd1, 0xd2, 0xc8))
HANDLER = 0x31ca0000 | 0x51 << 2
CODES = {ON_GLASS: 'IOMFB_V2_SWAP_ON_GLASS', REPEAT: 'IOMFB_V2_SWAP_REPEAT',
         LAYER: 'IOMFB_V2_SWAP_PROGRAM_RGBLAYER0', HANDLER: 'CA_CLIENT_METAL_PRESENTED_HANDLER'}
BEFORE = dict(numer=1, denom=1, mach_absolute_time=1)
AFTER = {**BEFORE, 'mach_absolute_time': 10**9}


def header():
    data = bytearray(4096)
    data[:4] = ev.V2_MAGIC
    struct.pack_into('<I', data, 4, 2)
    struct.pack_into('<I', data, 20, 1)
    ev.THREAD.pack_into(data, 288, 100, 5, b'True Skate')
    ev.THREAD.pack_into(data, 320, 200, 6, b'unrelated')
    return bytes(data)


def record(stamp, code, a, b, c=0, d=0, thread=0):
    return ev.EVENT.pack(stamp, a, b, c, d, thread, code, 0, 0)


def seconds(value):
    return struct.unpack('<Q', struct.pack('<d', value))[0]


def test_device_game_time_and_physical_flip_survive_filter():
    stream = io.BytesIO()
    writer = ev.ScopedTrace(stream, CODES)
    writer.write(header())
    for i in range(6):
        stamp = 100000000 + 16666666*i
        physical = (1 << 33) + stamp
        writer.write(record(stamp+50000, ON_GLASS if i != 3 else REPEAT, i, 0, physical >> 32, physical & 0xffffffff))
        writer.write(record(stamp, LAYER, i, 20+i%3))
        writer.write(record(stamp+1000000, HANDLER, 10+i, 2, seconds(stamp/1e9), thread=100))
        writer.write(record(stamp, HANDLER, 1001, 2, seconds(stamp/1e9), thread=200))
        writer.write(record(stamp, 0x11111111, 7, 3))
    raw = stream.getvalue()
    assert writer.kept == 18 and writer.omitted == 12 and b'unrelated' not in raw
    report = ev.decode(raw, CODES, BEFORE, AFTER)
    assert report['training_admission'] is False and len(report['pairs']) == 6
    assert report['pairs'][3]['repeat'] and report['pairs'][3]['layer0_surface_id'] == 20
    assert report['pairs'][2]['kernel_delivery_ms'] == pytest.approx(.05)
    assert report['payload_minus_game_clock_s'] == pytest.approx((1 << 33)/1e9)
    assert report['heldout_max_residual_ms'] < .000001


def test_ambiguous_or_zero_time_does_not_count():
    event = record(100000000, ON_GLASS, 1, 0, 1, 1)
    valid = record(102000000, HANDLER, 10, 2, seconds(.100), thread=100)
    zero = record(100000000, HANDLER, 0, 0)
    report = ev.decode(header()+event+valid+valid+zero, CODES, BEFORE, AFTER)
    assert report['pairs'] == [] and len(report['game_presented']) == 2
    assert report['heldout_max_residual_ms'] is None
    with pytest.raises(ValueError, match='Mach clock'):
        ev.decode(header(), CODES, BEFORE, {**AFTER, 'denom':3})
    with pytest.raises(ValueError, match='header'):
        ev.ScopedTrace(io.BytesIO(), CODES).write(b'bad')


def test_header_word_size_tolerates_stale_bytes_but_not_32_bit():
    stale = bytearray(header())
    stale[20:24] = b'st00'
    event = record(100000000, ON_GLASS, 1, 0, 1, 1)
    assert ev.decode(bytes(stale)+event, CODES, BEFORE, AFTER)['on_glass']
    narrow = bytearray(header())
    struct.pack_into('<I', narrow, 20, 0)
    with pytest.raises(ValueError, match='word size'):
        ev.decode(bytes(narrow)+event, CODES, BEFORE, AFTER)


def test_ownership_and_native_triggers(tmp_path):
    run = tmp_path/'native'; run.mkdir()
    (run/'capture-control').mkdir()
    receipt = dict(address='::1', port=1234)
    (run/'capture-control'/'observer-rsd.json').write_text(json.dumps(receipt))
    (run/'push-response.json').write_text('{}')
    (run/'game-coast-opening.png').write_bytes(b'fixture')
    assert asyncio.run(dvt_display.owned_coast(run)) == receipt
    (tmp_path/'PAUSE').touch()
    with pytest.raises(RuntimeError, match='paused or stopped'):
        asyncio.run(dvt_display.owned_coast(run))


def test_helper_opt_in_dynamic_thread_and_loss():
    h = bytearray(header())
    ev.THREAD.pack_into(h, 320, 200, 6, b'TouchTimeline')
    callbacks = []
    out = io.BytesIO()
    sink = ev.ScopedTrace(out, CODES, helper=True,
                          on_ready=lambda trace: callbacks.append((len(trace.game_threads), len(trace.helper_threads))))
    sink.write(h)
    sink.write(record(100, ev.TRACE_NEW_THREAD, 201, 6))
    own = record(100000010, HANDLER, 3, 2, seconds(.1), thread=201)
    sink.write(own)
    sink.write(record(100000011, ev.TRACE_END_THREAD, 201, 0))
    sink.write(own)
    sink.write(record(100000012, ev.TRACE_LOST_EVENTS, 0, 0))
    result = ev.decode(out.getvalue(), CODES, BEFORE, AFTER)
    assert callbacks == [(1, 1)]
    assert len(result['helper_presented']) == 1 and not result['game_presented']
    assert result['event_counts']['TRACE_LOST_EVENTS'] == sink.lost_records == 1
    assert sink.omitted == 1

    game_only = io.BytesIO()
    second = ev.ScopedTrace(game_only, CODES)
    second.write(h)
    second.write(record(100000010, HANDLER, 3, 2, seconds(.1), thread=200))
    assert second.kept == 0 and b'TouchTimeline' not in game_only.getvalue()


def test_switch_handshake_atomic_and_uuid_bound(tmp_path):
    from xr2_timed_paths.frame_witness.dvt_transition import save_ready
    path = tmp_path/'observer-ready.json'
    ready = dict(recording_uuid='12345678-0000-4000-8000-000000000001', trace_started_host_s=1000)
    save_ready(path, ready)
    assert json.loads(path.read_text()) == ready
    assert not path.with_suffix('.pending').exists()
    with pytest.raises(FileExistsError):
        save_ready(path, {'recording_uuid':'different'})


def test_hid_latency_uses_payloads_from_same_physical_swap():
    hid = 0x3180031c
    stamps = dict(CODES)
    stamps[hid] = 'IOMFB_V2_SWAP_PROGRAM_EXT2'
    full = header() + record(2000000, hid, 4, 2, 500000) + record(3000000, ON_GLASS, 4, 0, 2, 1500000)
    report = ev.decode(full, stamps, BEFORE, AFTER)
    assert report['on_glass'][0]['hid_to_on_glass_ms'] == pytest.approx(1)
    other = ev.decode(header() + record(2000000, hid, 7, 2, 500000) + record(3000000, ON_GLASS, 4, 0, 2, 1500000),
                      stamps, BEFORE, AFTER)
    assert 'hid_to_on_glass_ms' not in other['on_glass'][0]


def test_input_to_driver_stages_require_ordered_events_and_independent_clock_offset():
    hid, queue, program = 0x3180031c, 0x31800300, 0x31800314
    codes = {**CODES, hid:'IOMFB_V2_SWAP_PROGRAM_EXT2', queue:'IOMFB_V2_SWAP_QUEUE', program:'IOMFB_V2_SWAP_PROGRAM'}
    raw = header()
    for i in range(6):
        stamp = 100000000 + 16666666*i
        physical = (1 << 33) + stamp
        raw += record(stamp, ON_GLASS, i, 0, physical >> 32, physical & 0xffffffff)
        raw += record(stamp+1000000, HANDLER, 1+i, 2, seconds(stamp/1e9), thread=100)
        h = physical - 5000000
        raw += record(stamp-2000000, hid, i, h >> 32, h & 0xffffffff)
        raw += record(stamp-2000000, queue, i, 0) + record(stamp-1000000, program, i, 0)
    r = ev.decode(raw, codes, BEFORE, AFTER)['on_glass'][2]
    assert [r[k] for k in ['hid_to_queue_ms','queue_to_program_ms','program_to_on_glass_ms']] == pytest.approx([3,1,1])


def test_stock_observer_reserves_one_second_for_stop():
    from xr2_timed_paths.frame_witness.dvt_transition import capture_duration
    assert [capture_duration(n) for n in [4,33,52,59,119,179]] == [4,33,52,59,119,179]
    for bad in [True,3,180,52.5]:
        with pytest.raises(ValueError, match='stop allowance'):
            capture_duration(bad)
