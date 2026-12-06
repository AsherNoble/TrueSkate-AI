"""Offline policy-plan adapter for the experimental Pico queue; no I/O or arming.

Keeps 60 Hz policy knots, explicitly quantizes board slots to 2 ms, and validates
the whole new suffix from its retained predecessor using the current live region.
Create SessionTiming once before ARM, use its origin_board_us for that handshake,
and retain it for every plan; this module does not perform or verify hardware ARM.
"""
from dataclasses import dataclass
import math

from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.control.pico_protocol import Command, Knot, Type
from trueskate_ai.data.usable_region import path_is_usable
from trueskate_ai.policy.execution_trace import (
    Calibration, DecisionTrace, HistoryEstimate, Observation, State,
    decision_trace, freeze_state, receiver_slot_us,
)


class LatePlan(ValueError):
    def __init__(self, timing):
        super().__init__('new plan missed its original first-slot deadline; no prefix trimmed')
        self.timing = timing


def policy_knots(states, retained_predecessor: State) -> tuple[Knot, ...]:
    """Model's two fingers + spin, preserving overlaps and zero-order hold.

    LiveTouch uses round(x*10000); do the same here. Safety is checked again after
    quantization so rounding cannot turn an admitted endpoint into an unsafe one.
    """
    previous = freeze_state(retained_predecessor)
    rows = list(states)
    if not 1 <= len(rows) <= 12:
        raise ValueError('one to twelve NEW policy states required')
    result = []
    spin_xy = tuple(round(x * 10000) for x in SPIN_POINT)
    for row in rows:
        values = tuple(float(v) for v in row)
        if len(values) != 7 or not all(math.isfinite(v) for v in values):
            raise ValueError('finite seven-column policy state required')
        if any(values[d] not in (0, 1) for d in (0, 3, 6)):
            raise ValueError('decode/sample down states before adapting')
        if any(not 0 <= values[d] <= 1 for d in (1, 2, 4, 5)):
            raise ValueError('normalized coordinates required; do not silently clip')
        current = tuple((bool(values[d]), round(values[x]*10000), round(values[y]*10000))
                        for d, x, y in ((0, 1, 2), (3, 4, 5)))
        for before, after in zip(previous[:2], current):
            if after[0]:
                path = [(x/10000, y/10000) for down, x, y in (before, after) if down]
                if not path_is_usable(path):
                    raise ValueError('new suffix leaves the operator-approved usable region')
        third = (bool(values[6]), *spin_xy)
        current = freeze_state(current + (third,))
        mask = sum(int(c[0]) << i for i, c in enumerate(current))
        result.append(Knot(mask, tuple(v for c in current for v in c[1:])))
        previous = current
    return tuple(result)


def policy_state(history: HistoryEstimate) -> tuple[float, ...]:
    if history.state is None:
        raise ValueError('unknown execution history requires fresh observation/context')
    a, b, spin = history.state
    return (float(a[0]), a[1]/10000, a[2]/10000,
            float(b[0]), b[1]/10000, b[2]/10000, float(spin[0]))


@dataclass(frozen=True)
class SessionTiming:
    """Immutable policy epoch/calibration bound to one explicit board session.

    Source offset bounds are separate from video-effect uncertainty. They must
    conservatively hold throughout calibration validity, including clock drift;
    a one-time handshake does not establish indefinite bounds. Even exact
    synthetic clocks supply their bounds explicitly.
    """
    session: int
    policy_epoch_ns: int
    calibration: Calibration
    source_offset_bounds_us: tuple[int, int]

    def __post_init__(self):
        if type(self.session) is not int or not 0 < self.session < 1 << 64:
            raise ValueError('nonzero uint64 session required')
        if type(self.policy_epoch_ns) is not int or self.policy_epoch_ns < 0:
            raise ValueError('nonnegative policy epoch required')
        if not isinstance(self.calibration, Calibration):
            raise TypeError('session requires immutable calibration')
        bounds = self.source_offset_bounds_us
        if (not isinstance(bounds, tuple) or len(bounds) != 2 or
                any(type(value) is not int for value in bounds) or bounds[0] > bounds[1] or
                not bounds[0] <= self.calibration.board_minus_host_us <= bounds[1]):
            raise ValueError('source clock bounds must contain the declared offset')
        object.__setattr__(self, 'source_offset_bounds_us', bounds)
        if self.origin_board_us < 0:
            raise ValueError('policy origin precedes board epoch')

    @property
    def origin_board_us(self):
        return (self.policy_epoch_ns // 1000 + self.calibration.board_minus_host_us -
                self.calibration.delay_us)

    def require_match(self, observation, calibration, session):
        if (session != self.session or observation.policy_epoch_ns != self.policy_epoch_ns or
                calibration != self.calibration):
            raise ValueError('session timing changed; fresh session required')


@dataclass(frozen=True)
class PreparedPlan:
    command: Command
    timing: DecisionTrace
    timeline_origin_board_us: int
    board_slots_us: tuple[int, ...]


def prepare_plan(observation: Observation, states, retained_predecessor: State,
                 calibration: Calibration, *, started_ns: int, finished_ns: int,
                 session: int, seq: int, expected_revision: int, session_timing: SessionTiming,
                 max_callback_age_us: int, lag_frames=10, ingress_guard_us=0,
                 admission_guard_us=4_000, max_source_age_us=75_000) -> PreparedPlan:
    session_timing.require_match(observation, calibration, session)
    if type(admission_guard_us) is not int or admission_guard_us < 0:
        raise ValueError('explicit nonnegative device admission guard required')
    if type(ingress_guard_us) is not int or ingress_guard_us < 0:
        raise ValueError('explicit nonnegative ingress guard required')
    if type(max_source_age_us) is not int or not 0 <= max_source_age_us < 1 << 31:
        raise ValueError('explicit nonnegative source-age profile required')
    if type(max_callback_age_us) is not int or max_callback_age_us < 0:
        raise ValueError('explicit nonnegative callback-age allowance required')
    if max(observation.callback_age_ns, started_ns-observation.source_arrival_ns) > max_callback_age_us * 1000:
        raise ValueError('source callback is too old for this decision profile')
    timing = decision_trace(observation, started_ns, finished_ns, calibration,
                            lag_frames=lag_frames, ingress_guard_us=ingress_guard_us+admission_guard_us)
    if not timing.feasible:
        raise LatePlan(timing)
    knots = policy_knots(states, retained_predecessor)
    # This origin MUST remain fixed for the session. A new calibration/grid origin
    # needs a new explicit session; the offline adapter does not send a handshake.
    origin = session_timing.origin_board_us
    first_tick = observation.policy_index + lag_frames + 1
    slots = tuple(receiver_slot_us(origin, first_tick+i) for i in range(len(knots)))
    if slots[0] != timing.first_board_slot_us:
        raise ValueError('policy/grid precision mismatch; do not silently retime')
    calibration.require_valid(calibration.effect_interval_ns(slots[0])[0])
    calibration.require_valid(calibration.effect_interval_ns(slots[-1])[1])
    # Same decision-start source lease enforced by the receiver. Include the
    # declared ingress budget; future coordinator must account for real link time.
    lower, upper = session_timing.source_offset_bounds_us
    source_age_us = (finished_ns-started_ns+999)//1000 + ingress_guard_us + upper-lower
    if source_age_us > max_source_age_us:
        raise ValueError('decision source expires before bounded admission')
    # Lower clock bound avoids future-dating source time. At admission the
    # true offset may be at its upper bound, hence the full interval above.
    source_us = started_ns // 1000 + lower
    if source_us < 0:
        raise ValueError('decision source predates board epoch')
    command = Command(Type.REPLACE, session, seq, source_us=source_us & 0xffffffff,
                      start_tick=first_tick, knots=knots, expected_revision=expected_revision)
    return PreparedPlan(command, timing, origin, slots)
