"""Offline policy-plan adapter for the experimental Pico queue; no I/O or arming.

Keeps 60 Hz policy knots, explicitly quantizes board slots to 2 ms, and validates
the whole new suffix from its retained predecessor using the current live region.
"""
from dataclasses import dataclass
import math

from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.control.pico_protocol import Command, Knot, Type
from trueskate_ai.data.usable_region import path_is_usable
from trueskate_ai.model2.execution_trace import (
    Calibration, DecisionTrace, HistoryEstimate, Observation, State,
    decision_trace, freeze_state,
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
class PreparedPlan:
    command: Command
    timing: DecisionTrace
    timeline_origin_board_us: int
    board_slots_us: tuple[int, ...]


def prepare_plan(observation: Observation, states, retained_predecessor: State,
                 calibration: Calibration, *, started_ns: int, finished_ns: int,
                 session: int, seq: int, expected_revision: int,
                 max_callback_age_us: int, lag_frames=10, ingress_guard_us=0) -> PreparedPlan:
    if type(max_callback_age_us) is not int or max_callback_age_us < 0:
        raise ValueError('explicit nonnegative callback-age allowance required')
    if max(observation.callback_age_ns, started_ns-observation.source_arrival_ns) > max_callback_age_us * 1000:
        raise ValueError('source callback is too old for this decision profile')
    timing = decision_trace(observation, started_ns, finished_ns, calibration,
                            lag_frames=lag_frames, ingress_guard_us=ingress_guard_us)
    if not timing.feasible:
        raise LatePlan(timing)
    knots = policy_knots(states, retained_predecessor)
    # This origin MUST remain fixed for the session. A new calibration/grid origin
    # needs a new explicit session; the offline adapter does not send a handshake.
    origin_host_ns = observation.policy_tick_ns - observation.policy_index * 1_000_000_000 // 60
    origin = origin_host_ns // 1000 + calibration.board_minus_host_us - calibration.delay_us
    if origin < 0:
        raise ValueError('policy origin precedes board epoch')
    first_tick = observation.policy_index + lag_frames + 1
    slots = tuple(((origin + (first_tick+i)*1_000_000//60 + 1999)//2000)*2000
                  for i in range(len(knots)))
    if slots[0] != timing.first_board_slot_us:
        raise ValueError('policy/grid precision mismatch; do not silently retime')
    calibration.require_valid(calibration.effect_interval_ns(slots[0])[0])
    calibration.require_valid(calibration.effect_interval_ns(slots[-1])[1])
    source_us = started_ns // 1000 + calibration.board_minus_host_us
    if source_us < 0:
        raise ValueError('decision source predates board epoch')
    command = Command(Type.REPLACE, session, seq, source_us=source_us & 0xffffffff,
                      start_tick=first_tick, knots=knots, expected_revision=expected_revision)
    return PreparedPlan(command, timing, origin, slots)
