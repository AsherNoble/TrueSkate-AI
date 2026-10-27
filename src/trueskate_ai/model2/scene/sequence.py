"""General timed sequences and the direct WDA compiler (not W3C actions)."""
from dataclasses import dataclass
import math

from trueskate_ai.data.control_hitboxes import segment_is_safe
from trueskate_ai.sim.timed_waypoints import TimedWaypoints

SCHEMA = "scene_sequence_v1"
SIZE = (414, 896)
MAX_EXECUTION_S = 20.0


@dataclass(frozen=True)
class Gesture:
    onset_ms: int
    path: TimedWaypoints

    def __post_init__(self):
        if type(self.onset_ms) is not int or self.onset_ms < 0:
            raise ValueError("nonnegative integer onset required")


@dataclass(frozen=True)
class Sequence:
    gestures: tuple[Gesture, ...]

    def __post_init__(self):
        if not self.gestures or self.gestures[0].onset_ms != 0:
            raise ValueError("nonempty sequence must start at zero")
        if any(b.onset_ms < a.onset_ms for a, b in zip(self.gestures, self.gestures[1:])):
            raise ValueError("gesture onsets must be ordered")

    def to_dict(self):
        return dict(schema=SCHEMA, gestures=[dict(onset_ms=g.onset_ms,
                    points=g.path.points, times_ms=g.path.times_ms) for g in self.gestures])

    @classmethod
    def from_dict(cls, value):
        if value.get("schema") != SCHEMA:
            raise ValueError("unsupported sequence schema (legacy tokens are not timed sequences)")
        return cls(tuple(Gesture(g["onset_ms"], TimedWaypoints(
            tuple(tuple(p) for p in g["points"]), tuple(g["times_ms"]))) for g in value["gestures"]))


def direct_payload(path: TimedWaypoints, size=SIZE):
    """One continuous contact, all 2–15 points, with repeated positions retained."""
    if tuple(size) != SIZE:
        raise ValueError("only the XR 414×896 execution layout has been validated")
    quantized = path.quantized(*size)
    normalized = tuple((x/size[0], y/size[1]) for x, y in quantized)
    for points in (path.points, normalized):
        if any(not (.12 <= x < 1 and .12 <= y <= .88) for x, y in points):
            raise ValueError("path outside usable bounds")
        if any(not segment_is_safe(a, b) for a, b in zip(points, points[1:])):
            raise ValueError("path intersects protected controls")
    for i in range(len(quantized)-1):
        if path.points[i] != path.points[i+1] and quantized[i] == quantized[i+1]:
            raise ValueError("moving segment collapses after pixel quantization")
    waypoints = [dict(x=quantized[0][0], y=quantized[0][1])]
    waypoints += [dict(x=p[0], y=p[1], duration_ms=b-a)
                  for p, a, b in zip(quantized[1:], path.times_ms, path.times_ms[1:])]
    return {"gestures": [{"waypoints": waypoints}]}


def compile_sequence(sequence: Sequence, size=SIZE):
    if any(g.onset_ms + g.path.times_ms[-1] > MAX_EXECUTION_S*1000 for g in sequence.gestures):
        raise ValueError("sequence exceeds the 20 second execution cap")
    return [direct_payload(g.path, size) for g in sequence.gestures]
