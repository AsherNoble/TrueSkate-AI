"""One complete timed decision, anchored to the newest actual model input."""
from dataclasses import dataclass
from .sequence import Sequence, compile_sequence, MAX_EXECUTION_S

SCHEMA = 'scene_plan_v1'
HORIZON_MS = 500


@dataclass(frozen=True)
class Plan:
    delay_ms: int
    sequence: Sequence | None = None

    def __post_init__(self):
        if type(self.delay_ms) is not int or not 0 <= self.delay_ms <= HORIZON_MS:
            raise ValueError('plan delay must be an integer in the 500 ms start horizon')
        if self.sequence is None and self.delay_ms != HORIZON_MS:
            raise ValueError('zero-gesture plan must observe the full 500 ms horizon')
        if self.sequence is not None and not isinstance(self.sequence, Sequence):
            raise ValueError('plan requires an existing scene sequence')

    def to_dict(self):
        return dict(schema=SCHEMA, delay_ms=self.delay_ms,
                    sequence=self.sequence.to_dict() if self.sequence is not None else None)

    @classmethod
    def from_dict(cls, value):
        if value.get('schema') != SCHEMA:
            raise ValueError('scene_plan_v1 required')
        return cls(value['delay_ms'], Sequence.from_dict(value['sequence']) if value.get('sequence') is not None else None)


def compile_plan(plan, size=(414, 896)):
    if plan.sequence is None:
        return []
    if plan.delay_ms + max(g.onset_ms + g.path.times_ms[-1] for g in plan.sequence.gestures) > MAX_EXECUTION_S*1000:
        raise ValueError('initial delay plus sequence exceeds the 20 second execution cap')
    return compile_sequence(plan.sequence, size)


def execution_reservation_s(plan, payloads=None):
    """Admission estimate only; execution retains its hard 20 s/phase deadlines.

    Simulate serialized returns with 500 ms overhead per request, above the
    observed ~300 ms. Never shorten a path or resample a plan to fit a window.
    """
    if payloads is None:compile_plan(plan)
    if plan.sequence is None:return plan.delay_ms/1000
    returned=0.
    for gesture in plan.sequence.gestures:
        returned=max(returned,gesture.onset_ms/1000)+gesture.path.times_ms[-1]/1000+.5
    return min(MAX_EXECUTION_S,plan.delay_ms/1000+returned)
