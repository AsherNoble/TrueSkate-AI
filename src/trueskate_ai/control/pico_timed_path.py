"""Compile authored touch paths for the Pico's board-global 2 ms report clock."""
from bisect import bisect_left
from dataclasses import dataclass
import math

from trueskate_ai.control import pico_protocol as wire
from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.data.usable_region import path_is_usable
from trueskate_ai.model2.execution_trace import receiver_slot_us

VERSION = 'timed-vertices-midpoint-nearest-v2'
STEP_US = 2000
FIRST, LAST = 4, 8
RESET_POINT = (5000, 692)
SPIN_HID = tuple(round(value * 10000) for value in SPIN_POINT)


def _nearest_slot(t):
    return ((t + STEP_US // 2) // STEP_US) * STEP_US


def _hid(value):
    if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('finite normalized coordinate required')
    return round(value * 10000)


def _microseconds(ms):
    if isinstance(ms, bool) or not math.isfinite(ms) or not 0 <= ms <= 1_800_000:
        raise ValueError('nonnegative milliseconds within a session required')
    return round(ms * 1000)


@dataclass(frozen=True)
class SourceGesture:
    finger: int
    times: tuple[int, ...]
    xy: tuple[tuple[int, int], ...]
    reset: bool


def prepare_gestures(gestures, *, allow_reset=False):
    """Check the authored geometry before arming. Return times relative to one origin."""
    result = []
    for g in gestures:
        finger = g['finger']
        if type(finger) is not int or finger not in (0, 1, 2):
            raise ValueError('finger must be 0, 1, or the spin contact 2')
        onset = _microseconds(g['onset_ms'])
        times = tuple(onset + _microseconds(t) for t in g['times_ms'])
        points = tuple(zip(g['xs'], g['ys'], strict=True))
        if len(times) < 2 or len(times) != len(points) or times[0] != onset or any(
                a >= b for a, b in zip(times, times[1:])):
            raise ValueError('timed gesture requires increasing vertex times starting at zero')
        xy = tuple((_hid(x), _hid(y)) for x, y in points)
        reset = allow_reset and finger == 0 and all(p == RESET_POINT for p in xy)
        if finger == 2:
            if any(p != SPIN_HID for p in xy):
                raise ValueError('spin must remain at the dedicated spin point')
        elif not reset and (not path_is_usable(points) or
                            not path_is_usable([(x / 10000, y / 10000) for x, y in xy])):
            raise ValueError('authored path leaves the operator-approved region')
        result.append(SourceGesture(finger, times, xy, reset))
    return tuple(result)


@dataclass(frozen=True)
class Segment:
    flags: int
    t0: int
    t1: int
    start_slot: int
    end_slot: int
    start_xy: tuple[int, int]
    end_xy: tuple[int, int]

    def relative_to(self, start):
        return wire.TimedSegment(self.flags, self.t0 - start, self.t1 - start,
                                 *self.start_xy, *self.end_xy)

    def xy_at(self, slot):
        if slot == self.start_slot:
            return self.start_xy
        if slot == self.end_slot:
            return self.end_xy
        elapsed = slot + STEP_US // 2 - self.t0
        duration = self.t1 - self.t0

        def axis(start, end):
            # Nearest integer, ties to even; all numerators are nonnegative.
            value, rem = divmod(start * duration + (end - start) * elapsed, duration)
            return value + int(rem * 2 > duration or (rem * 2 == duration and value % 2))

        return tuple(axis(a, b) for a, b in zip(self.start_xy, self.end_xy))


@dataclass(frozen=True)
class TimedPath:
    gestures: tuple[SourceGesture, ...]
    segments: tuple[tuple[Segment, ...], ...]
    end_slots: tuple[tuple[int, ...], ...]
    first_slot_us: int
    lift_slot_us: int

    def _intersecting(self, first, end):
        for spans, ends in zip(self.segments, self.end_slots):
            idx = bisect_left(ends, first)
            while idx < len(spans) and spans[idx].start_slot < end:
                yield spans[idx]
                idx += 1

    def window(self, first_slot_us, end_slot_us):
        """Sparse original segments for a half-open board-grid window."""
        if first_slot_us % STEP_US or end_slot_us % STEP_US or end_slot_us <= first_slot_us:
            raise ValueError('expected a positive, board-aligned window')
        segments = tuple(s.relative_to(first_slot_us)
                         for s in self._intersecting(first_slot_us, end_slot_us))
        if len(segments) > wire.MAX_SEGMENTS:
            raise ValueError('timed window exceeds segment capacity')
        return segments

    def state_at(self, slot_us):
        if type(slot_us) is not int or slot_us % STEP_US:
            raise ValueError('expected an integer 2 ms board slot')
        mask, coords = 0, [0] * 6
        for s in self._intersecting(slot_us, slot_us + STEP_US):
            finger = s.flags & 3
            mask |= 1 << finger
            coords[2 * finger:2 * finger + 2] = s.xy_at(slot_us)
        return wire.Knot(mask, tuple(coords))

    def packet_window(self, board_origin_us, start_tick):
        """Preserve at least four ticks of coverage for a roughly two-tick refresh."""
        start = receiver_slot_us(board_origin_us, start_tick)
        for span in range(wire.MAX_SPAN_TICKS, 3, -1):
            end = receiver_slot_us(board_origin_us, start_tick + span)
            segments = list(self._intersecting(start, end))
            if len(segments) <= wire.MAX_SEGMENTS:
                return span, tuple(s.relative_to(start) for s in segments)
        raise ValueError('source density exceeds nine segments in a four-tick window')

    def preflight(self, board_origin_us, duration_ticks):
        """Check every possible reservation phase before granting motion authority."""
        for tick in range(duration_ticks):
            start = receiver_slot_us(board_origin_us, tick)
            end = receiver_slot_us(board_origin_us, tick + 4)
            if sum(1 for _ in self._intersecting(start, end)) > wire.MAX_SEGMENTS:
                raise ValueError('source density exceeds nine segments in a four-tick window')


def bind_gestures(gestures, origin_board_us):
    if type(origin_board_us) is not int or origin_board_us < 0:
        raise ValueError('integer monotonic board-clock origin required')
    groups = [[], [], []]
    intervals = []
    for g in sorted(gestures, key=lambda item: item.times[0]):
        times = [origin_board_us + t for t in g.times]
        down, up = _nearest_slot(times[0]), _nearest_slot(times[-1])
        pins = [t // STEP_US * STEP_US for t in times]
        pins[0], pins[-1] = down, up - STEP_US
        single_tap = len(pins) == 2 and up - down == STEP_US and g.xy[0] == g.xy[1]
        if not single_tap and any(a >= b for a, b in zip(pins, pins[1:])):
            raise ValueError('vertices collide on the 2 ms report grid')
        spans = groups[g.finger]
        if spans and down <= spans[-1].end_slot + STEP_US:
            raise ValueError('same finger needs a separate lift report between gestures')
        for i in range(len(times) - 1):
            flags = g.finger | (FIRST if i == 0 else 0) | (LAST if i == len(times) - 2 else 0)
            spans.append(Segment(flags, times[i], times[i+1], pins[i], pins[i+1],
                                 g.xy[i], g.xy[i+1]))
        if any(other_end > down and (g.reset or other_reset)
               for _, other_end, other_reset in intervals):
            raise ValueError('reset must be a solitary contact')
        intervals.append((down, up, g.reset))
    return TimedPath(tuple(gestures), tuple(map(tuple, groups)),
                     tuple(tuple(s.end_slot for s in spans) for spans in groups),
                     min((a for a, _, _ in intervals), default=_nearest_slot(origin_board_us)),
                     max((b for _, b, _ in intervals), default=_nearest_slot(origin_board_us)))


def compile_path(gestures, origin_board_us, *, allow_reset=False):
    return bind_gestures(prepare_gestures(gestures, allow_reset=allow_reset), origin_board_us)
