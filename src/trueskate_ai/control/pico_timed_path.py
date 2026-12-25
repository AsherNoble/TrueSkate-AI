"""Compile authored touch paths for an explicit Pico physical report grid."""
from bisect import bisect_left
from dataclasses import dataclass
import math
import hashlib
import json

from trueskate_ai.control import pico_protocol as wire
from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.data.control_hitboxes import spin_tap_is_valid
from trueskate_ai.data.usable_region import path_is_usable
from trueskate_ai.policy.execution_trace import receiver_slot_us

VERSION = 'timed-vertices-midpoint-nearest-v2'
STEP_US = 2000
VERSION_5MS = 'timed-vertices-midpoint-nearest-v3-5000us'
PHYSICAL_VERSIONS = {STEP_US: VERSION, 5000: VERSION_5MS}
FIRST, LAST = 4, 8
RESET_POINT = (5000, 692)
SPIN_HID = tuple(round(value * 10000) for value in SPIN_POINT)


def trajectory_version(report_step_us):
    if type(report_step_us) is not int or report_step_us not in PHYSICAL_VERSIONS:
        raise ValueError('unsupported physical report cadence')
    return PHYSICAL_VERSIONS[report_step_us]


def physical_step(metadata, *, require_version=False):
    """Old 2 ms evidence is compatible; coarse evidence must explicitly bind both fields."""
    step = metadata.get('report_step_us', STEP_US)
    version = trajectory_version(step)
    if (require_version or step != STEP_US or 'trajectory_version' in metadata) and metadata.get('trajectory_version') != version:
        raise ValueError('physical report cadence and trajectory version disagree')
    return step


def retime_plan(plan, report_step_us):
    """Bind the unchanged authored source to another explicit physical renderer."""
    if physical_step(plan) != STEP_US:
        raise ValueError('only original 2 ms plans may be retimed')
    version = trajectory_version(report_step_us)
    if report_step_us == STEP_US:
        return plan
    phase = plan['board_phase_us']
    if type(phase) is not int or not 0 <= phase < STEP_US:
        raise ValueError('retiming requires the original explicit calibrated board phase')
    duration_ms = plan.get('duration_ms', 1000 * plan.get('seconds', 0))
    if duration_ms <= 0:
        raise ValueError('missing plan duration')
    origin = 1_000_000 + phase
    path = compile_path(plan['gestures'], origin, allow_reset=plan.get('reset', False),
                        report_step_us=report_step_us)
    path.preflight(origin, math.ceil(duration_ms * .06) + 7)
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    result = dict(plan, trajectory_version=version, report_step_us=report_step_us,
                  source_trajectory_version=VERSION, source_report_step_us=STEP_US,
                  source_plan_sha256=digest)
    if 'preflight' in plan:
        result['preflight'] = dict(plan['preflight'], receipt_step_us=report_step_us)
    return result


def verify_retimed_source(plan):
    """Check that the new profile's geometry/provenance is bound to its source."""
    step = physical_step(plan)
    if step == STEP_US:
        return
    if plan.get('source_trajectory_version') != VERSION or plan.get('source_report_step_us') != STEP_US:
        raise ValueError('fallback plan is not bound to a 2 ms source')
    original = {key: value for key, value in plan.items() if key not in
                ('trajectory_version', 'report_step_us', 'source_trajectory_version',
                 'source_report_step_us', 'source_plan_sha256')}
    if 'preflight' in original:
        original['preflight'] = dict(original['preflight'], receipt_step_us=STEP_US)
    # Historical helper plans omit the explicit default profile;
    # later training manifests include the trajectory version.
    for profile in ({}, {'trajectory_version':VERSION},
                    {'trajectory_version':VERSION, 'report_step_us':STEP_US},
                    {'report_step_us':STEP_US}):
        candidate = dict(original, **profile)
        digest = hashlib.sha256(json.dumps(candidate, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if digest == plan.get('source_plan_sha256'):
            return
    raise ValueError('fallback manifest differs from its original source')


def _nearest_slot(t, report_step_us=STEP_US):
    return ((t + report_step_us // 2) // report_step_us) * report_step_us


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
            # Any point inside the inset spin hitbox; one stationary press.
            if any(p != xy[0] for p in xy) or not spin_tap_is_valid(xy[0]):
                raise ValueError('spin must be a stationary press inside the spin hitbox')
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
    report_step_us: int = STEP_US

    def relative_to(self, start):
        return wire.TimedSegment(self.flags, self.t0 - start, self.t1 - start,
                                 *self.start_xy, *self.end_xy)

    def xy_at(self, slot):
        if slot == self.start_slot:
            return self.start_xy
        if slot == self.end_slot:
            return self.end_xy
        elapsed = slot + self.report_step_us // 2 - self.t0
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
    report_step_us: int = STEP_US

    def _intersecting(self, first, end):
        for spans, ends in zip(self.segments, self.end_slots):
            idx = bisect_left(ends, first)
            while idx < len(spans) and spans[idx].start_slot < end:
                yield spans[idx]
                idx += 1

    def window(self, first_slot_us, end_slot_us):
        """Sparse original segments for a half-open board-grid window."""
        if first_slot_us % self.report_step_us or end_slot_us % self.report_step_us or end_slot_us <= first_slot_us:
            raise ValueError('expected a positive, board-aligned window')
        segments = tuple(s.relative_to(first_slot_us)
                         for s in self._intersecting(first_slot_us, end_slot_us))
        if len(segments) > wire.MAX_SEGMENTS:
            raise ValueError('timed window exceeds segment capacity')
        return segments

    def state_at(self, slot_us):
        if type(slot_us) is not int or slot_us % self.report_step_us:
            raise ValueError('expected a physical board-grid slot')
        mask, coords = 0, [0] * 6
        for s in self._intersecting(slot_us, slot_us + self.report_step_us):
            finger = s.flags & 3
            mask |= 1 << finger
            coords[2 * finger:2 * finger + 2] = s.xy_at(slot_us)
        return wire.Knot(mask, tuple(coords))

    def packet_window(self, board_origin_us, start_tick):
        """Preserve at least four ticks of coverage for a roughly two-tick refresh."""
        start = receiver_slot_us(board_origin_us, start_tick, quantum_us=self.report_step_us)
        for span in range(wire.MAX_SPAN_TICKS, 3, -1):
            end = receiver_slot_us(board_origin_us, start_tick + span, quantum_us=self.report_step_us)
            segments = list(self._intersecting(start, end))
            if len(segments) <= wire.MAX_SEGMENTS:
                return span, tuple(s.relative_to(start) for s in segments)
        raise ValueError('source density exceeds nine segments in a four-tick window')

    def preflight(self, board_origin_us, duration_ticks):
        """Check every possible reservation phase before granting motion authority."""
        for tick in range(duration_ticks):
            start = receiver_slot_us(board_origin_us, tick, quantum_us=self.report_step_us)
            end = receiver_slot_us(board_origin_us, tick + 4, quantum_us=self.report_step_us)
            if sum(1 for _ in self._intersecting(start, end)) > wire.MAX_SEGMENTS:
                raise ValueError('source density exceeds nine segments in a four-tick window')


def bind_gestures(gestures, origin_board_us, *, report_step_us=STEP_US):
    trajectory_version(report_step_us)
    if type(origin_board_us) is not int or origin_board_us < 0:
        raise ValueError('integer monotonic board-clock origin required')
    groups = [[], [], []]
    intervals = []
    for g in sorted(gestures, key=lambda item: item.times[0]):
        times = [origin_board_us + t for t in g.times]
        down, up = _nearest_slot(times[0], report_step_us), _nearest_slot(times[-1], report_step_us)
        pins = [t // report_step_us * report_step_us for t in times]
        pins[0], pins[-1] = down, up - report_step_us
        single_tap = len(pins) == 2 and up - down == report_step_us and g.xy[0] == g.xy[1]
        if not single_tap and any(a >= b for a, b in zip(pins, pins[1:])):
            raise ValueError('vertices collide on the physical report grid')
        spans = groups[g.finger]
        if spans and down <= spans[-1].end_slot + report_step_us:
            raise ValueError('same finger needs a separate lift report between gestures')
        for i in range(len(times) - 1):
            flags = g.finger | (FIRST if i == 0 else 0) | (LAST if i == len(times) - 2 else 0)
            spans.append(Segment(flags, times[i], times[i+1], pins[i], pins[i+1],
                                 g.xy[i], g.xy[i+1], report_step_us))
        if any(other_end > down and (g.reset or other_reset)
               for _, other_end, other_reset in intervals):
            raise ValueError('reset must be a solitary contact')
        intervals.append((down, up, g.reset))
    return TimedPath(tuple(gestures), tuple(map(tuple, groups)),
                     tuple(tuple(s.end_slot for s in spans) for spans in groups),
                     min((a for a, _, _ in intervals), default=_nearest_slot(origin_board_us, report_step_us)),
                     max((b for _, b, _ in intervals), default=_nearest_slot(origin_board_us, report_step_us)),
                     report_step_us)


def compile_path(gestures, origin_board_us, *, allow_reset=False, report_step_us=STEP_US):
    return bind_gestures(prepare_gestures(gestures, allow_reset=allow_reset), origin_board_us,
                         report_step_us=report_step_us)
