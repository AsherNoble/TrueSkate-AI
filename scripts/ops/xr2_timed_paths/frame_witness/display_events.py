"""Retain scoped raw Instruments display events and decode their device clocks."""
import math
import re
import struct
from bisect import bisect_left
from collections import Counter
from statistics import median


V2_MAGIC = bytes.fromhex('0002aa55')
THREAD_MAP_OFFSET = 288
THREAD = struct.Struct('<QI20s')
EVENT = struct.Struct('<QQQQQQIIQ')
DISPLAY_CLASSES = {0x3180, 0x8520}
CA_CLASS = 0x31CA
CA_EVENTS = {
    'CA_CLIENT_METAL_PRESENTED_HANDLER', 'CA_METAL_PRESENT_REQUEST',
    'CA_METAL_LAYER_COMPOSITED', 'CA_IMAGEQUEUE_SAMPLE_IOSURFACE', 'CA_SERVER_SWAP_LAYER',
}
RULE = re.compile(
    r'\((?:agx-display|desktop-display|ca)-event-knowledge '
    r'\(class (0x[0-9a-f]+)\) \(subclass (0x[0-9a-f]+)\) '
    r'\(code (0x[0-9a-f]+)\) \(event-type ([a-z0-9_]+)\)', re.I)
GAME_NAMES = {b'true skate', b'trueskate'}
HELPER_NAME = b'touchtimeline'
TRACE_LOST_EVENTS = 0x07020008
TRACE_NEW_THREAD = 0x07000004
TRACE_END_THREAD = 0x0700000c


def instrument_codes(rule_directory):
    codes = {}
    for path in rule_directory.glob('*.clp'):
        for cls, subclass, code, name in RULE.findall(path.read_text()):
            category = int(cls, 16) << 8 | int(subclass, 16)
            if category in DISPLAY_CLASSES or (category == CA_CLASS and name in CA_EVENTS):
                codes[(category << 16) | (int(code, 16) << 2)] = name
    required = {'IOMFB_V2_SWAP_ON_GLASS', 'IOMFB_V2_SWAP_REPEAT', 'IOMFB_V2_SWAP_PROGRAM_RGBLAYER0',
                'CA_METAL_PRESENT_REQUEST', 'CA_CLIENT_METAL_PRESENTED_HANDLER'}
    if not required <= set(codes.values()):
        raise ValueError('installed Instruments package lacks required display event definitions')
    return codes


def header_bounds(data):
    if len(data) < THREAD_MAP_OFFSET or data[:4] != V2_MAGIC:
        raise ValueError('expected 64-bit ktrace v2 header')
    count = struct.unpack_from('<I', data, 4)[0]
    # Zero marks 32-bit records. XR2's instruments service can leave stale
    # bytes from an earlier reply in this field while the rest of the header
    # and the 64-byte records stay valid (seen 2026-12-15), so only zero fails.
    if struct.unpack_from('<I', data, 20)[0] == 0:
        raise ValueError('unsupported ktrace word size')
    end = -(-(THREAD_MAP_OFFSET + THREAD.size * count) // 4096) * 4096
    if end > len(data):
        raise ValueError('truncated ktrace thread map')
    return count, end


class ScopedTrace:
    def __init__(self, file, codes, *, helper=False, on_ready=None):
        self.file = file
        self.codes = codes
        self.helper = helper
        self.on_ready = on_ready
        self.pids = {}
        self.helper_threads = set()
        self.lost_records = 0
        self.game_threads = set()
        self.saw_header = False
        self.kept = 0
        self.omitted = 0

    def write(self, data):
        if not self.saw_header:
            count, end = header_bounds(data)
            header = bytearray(data[:end])
            for i in range(count):
                offset = THREAD_MAP_OFFSET + THREAD.size * i
                tid, pid, name = THREAD.unpack_from(header, offset)
                name = name.partition(b"\0")[0].lower()
                if name in GAME_NAMES:
                    self.game_threads.add(tid)
                    self.pids[pid] = self.game_threads
                elif self.helper and name == HELPER_NAME:
                    self.helper_threads.add(tid)
                    self.pids[pid] = self.helper_threads
                else:
                    header[offset:offset + THREAD.size] = bytes(THREAD.size)
            self.file.write(header)
            self.saw_header = True
            if self.on_ready:
                self.on_ready(self)
            data = data[end:]
        if len(data) % EVENT.size:
            raise ValueError('misaligned ktrace records')
        retained = bytearray()
        for offset in range(0, len(data), EVENT.size):
            event = EVENT.unpack_from(data, offset)
            raw_id = event[6] & ~3
            scoped = event[5] in self.game_threads or event[5] in self.helper_threads
            keep = raw_id in self.codes and (raw_id >> 16 != CA_CLASS or scoped)
            if raw_id == TRACE_LOST_EVENTS:
                self.lost_records += 1
                keep = True
            elif raw_id == TRACE_NEW_THREAD and event[2] in self.pids:
                self.pids[event[2]].add(event[1])
                keep = True
            elif raw_id == TRACE_END_THREAD and (event[1] in self.game_threads or event[1] in self.helper_threads):
                self.game_threads.discard(event[1])
                self.helper_threads.discard(event[1])
                keep = True
            if keep:
                retained.extend(data[offset:offset + EVENT.size])
                self.kept += 1
            else:
                self.omitted += 1
        if self.file.tell() + len(retained) > 32 * 1024 * 1024:
            raise ValueError('trace size exceeds four-second diagnostic limit')
        self.file.write(retained)

    def flush(self):
        self.file.flush()


def media_seconds(bits):
    return struct.unpack('<d', struct.pack('<Q', bits))[0]


def decode(raw, codes, before, after):
    """Both clocks are retained. A callback time alone cannot identify movie pixels."""
    count, start = header_bounds(raw)
    threads, pids = {}, {}
    for i in range(count):
        tid, pid, name = THREAD.unpack_from(raw, THREAD_MAP_OFFSET+i*THREAD.size)
        name = name.partition(b'\0')[0].lower()
        if name in GAME_NAMES or name == HELPER_NAME:
            owner = 'game' if name in GAME_NAMES else 'helper'
            threads[tid] = pids[pid] = owner
    if ((before['numer'], before['denom']) != (after['numer'], after['denom'])
            or min(before['numer'], before['denom']) <= 0
            or after['mach_absolute_time'] <= before['mach_absolute_time']):
        raise ValueError('discontinuous device Mach clock')
    tick = before['numer'] / before['denom'] / 1e9
    counts = Counter()
    glass, presented, helper_presented, surfaces, composited, requests = [], [], [], {}, [], []
    hid_payloads, driver_times = {}, {}
    layer_events = {'IOMFB_V2_SWAP_PROGRAM_RGBLAYER0': 'rgb0', 'IOMFB_V2_SWAP_PROGRAM_RGBLAYER1': 'rgb1',
                    'IOMFB_V2_SWAP_PROGRAM_YUVLAYER': 'yuv'}
    for stamp, a, b, c, d, thread, raw_id, _, _ in EVENT.iter_unpack(raw[start:]):
        event_id = raw_id & ~3
        if event_id == TRACE_NEW_THREAD and b in pids:
            threads[a] = pids[b]
            continue
        if event_id == TRACE_END_THREAD:
            threads.pop(a, None)
            continue
        if event_id == TRACE_LOST_EVENTS:
            counts['TRACE_LOST_EVENTS'] += 1
            continue
        name = codes[event_id]
        counts[name] += 1
        if name in ('IOMFB_V2_SWAP_ON_GLASS', 'IOMFB_V2_SWAP_REPEAT'):
            glass.append(dict(trace_ticks=stamp, payload_ticks=(c & 0xffffffff) << 32 | (d & 0xffffffff),
                              swap_id=a, repeat=name.endswith('_REPEAT')))
        elif name in ('IOMFB_V2_SWAP_QUEUE', 'IOMFB_V2_SWAP_PROGRAM'):
            stage = 'queue_ticks' if name.endswith('_QUEUE') else 'program_ticks'
            driver_times.setdefault(a, {}).setdefault(stage, set()).add(stamp)
        elif name == 'IOMFB_V2_SWAP_PROGRAM_EXT2':
            hid = (b & 0xffffffff) << 32 | (c & 0xffffffff)
            if hid:
                hid_payloads.setdefault(a, set()).add(hid)
        elif name in layer_events:
            surfaces.setdefault(a, {}).setdefault(layer_events[name], set()).add(b)
        elif name == 'CA_METAL_PRESENT_REQUEST':
            requests.append(dict(trace_ticks=stamp, surface_id=a, requested_time_bits=b, delay_bits=c,
                                 owner=threads.get(thread)))
        elif name == 'CA_METAL_LAYER_COMPOSITED':
            composited.append(dict(trace_ticks=stamp, surface_id=a, arg2=b, arg3=c, owner=threads.get(thread)))
        elif name == 'CA_CLIENT_METAL_PRESENTED_HANDLER' and a:
            seconds = media_seconds(c)
            owner = threads.get(thread)
            if b == 2 and math.isfinite(seconds) and seconds > 0 and owner:
                target = presented if owner == 'game' else helper_presented
                target.append(dict(trace_ticks=stamp, drawable_id=a, at_time_s=seconds,
                                      status=b, thread=thread))
    for row in glass:
        actual = surfaces.get(row['swap_id'], {})
        row['layers'] = {k: next(iter(ids)) for k, ids in actual.items() if len(ids) == 1}
        row['layer0_surface_id'] = row['layers'].get('rgb0')
        for stage, values in driver_times.get(row['swap_id'], {}).items():
            if len(values) == 1:
                row[stage] = next(iter(values))
        hid = hid_payloads.get(row['swap_id'], set())
        if len(hid) == 1:
            row['hid_payload_ticks'] = next(iter(hid))
            row['hid_to_on_glass_ms'] = (row['payload_ticks'] - row['hid_payload_ticks']) * tick * 1000

    # Pair reported drawable presentation to the independently timed kernel event. Reject
    # duplicated or ambiguous pairing. The payload can use a different (continuous) clock.
    glass.sort(key=lambda x: x['trace_ticks'])
    stamps = [x['trace_ticks'] * tick for x in glass]
    used = Counter()
    candidates = []
    for row in presented:
        i = bisect_left(stamps, row['at_time_s'] - .005)
        j = bisect_left(stamps, row['at_time_s'] + .005)
        if j == i + 1:
            candidates.append((row, i))
            used[i] += 1
    pairs = []
    for row, i in candidates:
        if used[i] != 1:
            continue
        swap = glass[i]
        pairs.append(dict(drawable_id=row['drawable_id'], swap_id=swap['swap_id'],
                          layer0_surface_id=swap['layer0_surface_id'], at_time_s=row['at_time_s'],
                          payload_ticks=swap['payload_ticks'], repeat=swap['repeat'],
                          kernel_delivery_ms=1000 * (stamps[i] - row['at_time_s'])))
    offsets = [r['payload_ticks'] * tick - r['at_time_s'] for r in pairs]
    offset = median(offsets[::2]) if len(offsets) >= 4 else None
    if offset is not None:
        for row in glass:
            if row['repeat'] or not {'hid_payload_ticks', 'queue_ticks', 'program_ticks'} <= row.keys():
                continue
            hid_s = row['hid_payload_ticks'] * tick - offset
            glass_s = row['payload_ticks'] * tick - offset
            queue_s, program_s = row['queue_ticks'] * tick, row['program_ticks'] * tick
            if hid_s <= queue_s <= program_s <= glass_s:
                row['hid_to_queue_ms'] = 1000 * (queue_s - hid_s)
                row['queue_to_program_ms'] = 1000 * (program_s - queue_s)
                row['program_to_on_glass_ms'] = 1000 * (glass_s - program_s)
    return dict(schema='xr2-game-display-events-v1', training_admission=False, event_counts=dict(counts),
                timebase_before=before, timebase_after=after, on_glass=glass, game_presented=presented, helper_presented=helper_presented,
                composited=composited, present_requests=requests, pairs=pairs, payload_minus_game_clock_s=offset,
                heldout_max_residual_ms=max(abs(v-offset) * 1000 for v in offsets[1::2]) if offset is not None else None)
