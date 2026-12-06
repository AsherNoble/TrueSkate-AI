"""Offline observation/deadline/receipt contract; deliberately not a live driver.

Policy ticks retain the checkpoint's 60 Hz sampling grid. Source callback time
and identity are separate evidence. USB receipts describe submissions/transfers,
never observed phone touches. All API times name their clock and unit explicitly.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Literal

Contact = tuple[bool, int, int]
State = tuple[Contact, Contact, Contact]
NEUTRAL: State = ((False, 0, 0),) * 3


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def freeze_state(contacts) -> State:
    """Copy all three contacts; caller mutation cannot rewrite a receipt."""
    contacts = tuple(tuple(c) for c in contacts)
    if len(contacts) != 3 or any(len(c) != 3 for c in contacts):
        raise ValueError('three (down, x, y) contacts required')
    result = []
    for down, x, y in contacts:
        if type(down) not in (bool, int) or down not in (0, 1):
            raise ValueError('down must be boolean or 0/1')
        for value in (x, y):
            if type(value) is not int or not 0 <= value <= 10000:
                raise ValueError('integer coordinates must be in 0..10000')
        result.append((bool(down), x if down else 0, y if down else 0))
    return tuple(result)


@dataclass(frozen=True)
class Observation:
    stream_id: str
    source_index: int
    source_arrival_ns: int
    policy_index: int
    policy_tick_ns: int
    consumed_at_ns: int
    source_pts_ns: int | None = None
    source_clock: str | None = None

    def __post_init__(self):
        if not self.stream_id:
            raise ValueError('capture stream identity required')
        for name in ('source_index', 'source_arrival_ns', 'policy_index',
                     'policy_tick_ns', 'consumed_at_ns'):
            _integer(getattr(self, name), name)
        if self.consumed_at_ns < max(self.source_arrival_ns, self.policy_tick_ns):
            raise ValueError('cannot consume a source/tick from the future')
        if (self.source_pts_ns is None) != (self.source_clock is None):
            raise ValueError('source PTS and its clock identity must be supplied together')
        if self.source_pts_ns is not None:
            _integer(self.source_pts_ns, 'source_pts_ns')

    @property
    def policy_epoch_ns(self):
        """Epoch implied by the checkpoint's rational60Hz tick/index pair."""
        epoch = self.policy_tick_ns - self.policy_index * 1_000_000_000 // 60
        return _integer(epoch, 'policy_epoch_ns')

    @property
    def callback_age_ns(self):
        """Age since callback, NOT since phone rendered the image."""
        return self.consumed_at_ns - self.source_arrival_ns


@dataclass(frozen=True)
class Sample:
    observation: Observation
    repeated_source: bool


class ObservationTrace:
    def __init__(self, capacity=4096):
        self.capacity = _integer(capacity, 'capacity', 1)
        self.rows: list[Sample] = []
        self._latest: dict[str, Observation] = {}

    def record(self, observation: Observation) -> Sample:
        if len(self.rows) >= self.capacity:
            raise OverflowError('observation trace full; drain/export before continuing')
        previous = self._latest.get(observation.stream_id)
        repeated = previous is not None and observation.source_index == previous.source_index
        if previous:
            if observation.source_index < previous.source_index:
                raise ValueError('source index regressed; start a new stream identity')
            if observation.policy_index <= previous.policy_index:
                raise ValueError('policy index must advance')
            if observation.source_arrival_ns < previous.source_arrival_ns:
                raise ValueError('source callback clock regressed')
            if repeated and (observation.source_arrival_ns, observation.source_pts_ns,
                             observation.source_clock) != (previous.source_arrival_ns,
                             previous.source_pts_ns, previous.source_clock):
                raise ValueError('same source identity has conflicting timestamps')
        row = Sample(observation, repeated)
        self.rows.append(row)
        self._latest[observation.stream_id] = observation
        return row

    def drain(self):
        rows, self.rows = tuple(self.rows), []
        return rows


@dataclass(frozen=True)
class Calibration:
    """Explicit board-submit → this capture-proxy estimate, not a BLE shortcut.

    board_time_us = host_monotonic_us + board_minus_host_us. Uncertainty is a
    conservative combined clock/delay bound supplied by the caller, not inferred
    from half an RTT. The validity interval stops indefinite use after drift.
    """
    route: str
    version: str
    delay_us: int
    board_minus_host_us: int
    uncertainty_us: int
    valid_from_host_ns: int
    valid_until_host_ns: int

    def __post_init__(self):
        if not self.route or not self.version:
            raise ValueError('route and calibration version required')
        for name in ('delay_us', 'uncertainty_us', 'valid_from_host_ns', 'valid_until_host_ns'):
            _integer(getattr(self, name), name)
        if type(self.board_minus_host_us) is not int:
            raise ValueError('clock offset must be an integer')
        if self.valid_until_host_ns < self.valid_from_host_ns:
            raise ValueError('reversed calibration validity')

    def require_valid(self, host_ns):
        if not self.valid_from_host_ns <= host_ns <= self.valid_until_host_ns:
            raise ValueError('calibration expired or not yet valid')

    def effect_interval_ns(self, board_us):
        centre = (board_us - self.board_minus_host_us + self.delay_us) * 1000
        return centre - self.uncertainty_us * 1000, centre + self.uncertainty_us * 1000


@dataclass(frozen=True)
class DecisionTrace:
    observation: Observation
    started_ns: int
    finished_ns: int
    first_new_effect_ns: int
    first_board_slot_us: int
    quantization_ns: int
    deadline_slack_ns: int
    feasible: bool
    calibration_route: str
    calibration_version: str


def receiver_slot_us(origin_board_us, tick, *, quantum_us=2000, report_grid_origin_us=0):
    """Match StreamReceiver.slot_us: integer-us60Hz offset, then grid ceiling."""
    _integer(origin_board_us, 'origin_board_us')
    _integer(tick, 'tick')
    _integer(quantum_us, 'quantum_us', 1)
    _integer(report_grid_origin_us, 'report_grid_origin_us')
    maximum = (1 << 64) - 1
    if tick > maximum // 1_000_000:
        raise ValueError('receiver tick overflows uint64 conversion')
    nominal = origin_board_us + tick * 1_000_000 // 60
    if nominal > maximum - (quantum_us - 1):
        raise ValueError('receiver slot overflows uint64 grid')
    if nominal < report_grid_origin_us:
        raise ValueError('new plan precedes board report epoch')
    return report_grid_origin_us + ((nominal - report_grid_origin_us + quantum_us - 1)
                                  // quantum_us) * quantum_us


def decision_trace(observation: Observation, started_ns: int, finished_ns: int,
                   calibration: Calibration, *, lag_frames=10, quantum_us=2000,
                   ingress_guard_us=0, report_grid_origin_us=0) -> DecisionTrace:
    """Audit one decision without silently moving a late touch-down/lift.

    Twelve live outputs start AFTER lag10, at e+11. Derive the wire slot with
    the receiver's integer-us conversion before the report-grid ceiling.
    quantization_ns is SIGNED relative to the ideal ns policy grid: truncating
    epoch/offset to us can be slightly early. Feasibility uses the actual slot,
    caller-supplied ingress guard and conservative timing uncertainty.
    """
    for name, value in [('started_ns', started_ns), ('finished_ns', finished_ns),
                        ('lag_frames', lag_frames), ('ingress_guard_us', ingress_guard_us),
                        ('report_grid_origin_us', report_grid_origin_us)]:
        _integer(value, name)
    _integer(quantum_us, 'quantum_us', 1)
    if not observation.consumed_at_ns <= started_ns <= finished_ns:
        raise ValueError('decision must follow observation consumption')
    calibration.require_valid(finished_ns)
    first_tick = observation.policy_index + lag_frames + 1
    effect_ns = observation.policy_epoch_ns + first_tick * 1_000_000_000 // 60
    calibration.require_valid(effect_ns)
    nominal_board_ns = effect_ns + (calibration.board_minus_host_us - calibration.delay_us) * 1000
    timeline_origin_us = (observation.policy_epoch_ns // 1000 +
                          calibration.board_minus_host_us - calibration.delay_us)
    slot_ns = receiver_slot_us(timeline_origin_us, first_tick, quantum_us=quantum_us,
                               report_grid_origin_us=report_grid_origin_us) * 1000
    # Conservative latest arrival, compared with earliest possible target slot.
    latest_admission_ns = finished_ns + (calibration.board_minus_host_us + ingress_guard_us) * 1000
    slack_ns = slot_ns - calibration.uncertainty_us * 1000 - latest_admission_ns
    return DecisionTrace(observation, started_ns, finished_ns, effect_ns,
                         slot_ns // 1000, slot_ns - nominal_board_ns, slack_ns,
                         slack_ns >= 0, calibration.route, calibration.version)


@dataclass(frozen=True)
class Submission:
    session: int
    report_id: int
    board_us: int
    state: State


@dataclass(frozen=True)
class Completion:
    session: int
    report_id: int
    board_us: int
    success: bool


@dataclass(frozen=True)
class Fault:
    session: int
    board_us: int
    reason: str


@dataclass(frozen=True)
class NoSubmission:
    session: int
    report_id: int
    board_us: int
    reason: str                 # bounded backend Busy/Rejected, no USB acceptance


@dataclass(frozen=True)
class HistoryEstimate:
    state: State | None
    report_ids: tuple[int, ...]
    evidence: str
    reason: str
    context_generation: int


@dataclass(frozen=True)
class RecordedReceipt:
    receipt: Submission | Completion | Fault | NoSubmission
    received_at_host_ns: int


class ReceiptLedger:
    """Append-only receipts; no prediction can enter own-action history.

    Completion receipt arrival may precede submission receipt arrival. Both are
    immutable and checked when the matching record arrives. Faults invalidate the
    model context; a new explicit session is required for trustworthy continuation.
    """
    def __init__(self, session: int, capacity=100_000):
        self.session = _integer(session, 'session', 1)
        self.capacity = _integer(capacity, 'capacity', 1)
        self._events: list[RecordedReceipt] = []
        self._submitted: dict[int, Submission] = {}
        self._completed: dict[int, Completion] = {}
        self._not_submitted: dict[int, NoSubmission] = {}
        self._received: dict[tuple[type, int], int] = {}
        # IDs and board timestamps have the same nondecreasing order once
        # validated. Ordered arrival appends; arbitrary arrival uses insertion.
        self._submission_ids: list[int] = []
        self._submission_times: list[int] = []
        self._covered_ids: list[int] = []
        self._orphan_completion_ids: list[int] = []
        self.context_generation = 0
        self._invalid_at_ns: int | None = None
        self._last_received_ns = -1

    @property
    def events(self):
        return tuple(self._events)

    def _invalidate(self):
        if self._invalid_at_ns is None:
            self._invalid_at_ns = self._last_received_ns
            self.context_generation += 1

    def _poison(self, message):
        self._invalidate()
        raise ValueError(message)

    def append(self, event: Submission | Completion | Fault | NoSubmission, *, received_at_host_ns: int):
        if type(event) not in (Submission, Completion, Fault, NoSubmission):
            raise TypeError('only execution receipts may enter the ledger')
        _integer(received_at_host_ns, 'received_at_host_ns')
        if received_at_host_ns < self._last_received_ns:
            raise ValueError('receipt arrival clock regressed')
        self._last_received_ns = received_at_host_ns
        _integer(event.session, 'session', 1)
        if event.session != self.session:
            raise ValueError('old or different session receipt')
        _integer(event.board_us, 'board_us')
        if type(event) is Fault:
            if not event.reason:
                raise ValueError('fault reason required')
        else:
            _integer(event.report_id, 'report_id', 1)
            if type(event) is Submission:
                event = Submission(event.session, event.report_id, event.board_us, freeze_state(event.state))
                own, other = self._submitted, self._completed
            elif type(event) is Completion:
                if type(event.success) is not bool:
                    raise ValueError('completion success must be boolean')
                own, other = self._completed, self._submitted
            else:
                if not event.reason:
                    raise ValueError('non-submission reason required')
                if event.report_id in self._submitted or event.report_id in self._completed:
                    self._poison('non-submission contradicts USB receipt')
                own, other = self._not_submitted, {}
            if type(event) is not NoSubmission and event.report_id in self._not_submitted:
                self._poison('USB receipt contradicts non-submission')
            if event.report_id in own:
                if own[event.report_id] != event:
                    self._poison('conflicting duplicate receipt')
                return                         # identical retransmission is idempotent
            peer = other.get(event.report_id)
            if peer:
                submission, completion = (event, peer) if type(event) is Submission else (peer, event)
                if completion.board_us < submission.board_us:
                    self._poison('completion predates submission')
            if type(event) is Submission:
                position = bisect_left(self._submission_ids, event.report_id)
                # Existing times are already ordered: the immediate neighbors
                # enforce the same invariant as comparing every stored report.
                if ((position and self._submission_times[position-1] > event.board_us)
                        or (position < len(self._submission_times)
                            and self._submission_times[position] < event.board_us)):
                    self._poison('report ID/time ordering conflict')
        if len(self._events) >= self.capacity:
            self._invalidate()
            raise OverflowError('receipt ledger full; episode must stop/export')
        self._events.append(RecordedReceipt(event, received_at_host_ns))
        if type(event) is Fault:
            self._invalidate()
        elif type(event) is Submission:
            self._submitted[event.report_id] = event
            self._received[(Submission, event.report_id)] = received_at_host_ns
            self._submission_ids.insert(position, event.report_id)
            self._submission_times.insert(position, event.board_us)
            self._covered_ids.insert(bisect_left(self._covered_ids, event.report_id), event.report_id)
            if event.report_id in self._completed:
                orphan = bisect_left(self._orphan_completion_ids, event.report_id)
                self._orphan_completion_ids.pop(orphan)
        elif type(event) is Completion:
            self._completed[event.report_id] = event
            self._received[(Completion, event.report_id)] = received_at_host_ns
            if event.report_id not in self._submitted:
                self._orphan_completion_ids.insert(
                    bisect_left(self._orphan_completion_ids, event.report_id), event.report_id)
            if not event.success:
                self._invalidate()
        else:
            self._not_submitted[event.report_id] = event
            self._received[(NoSubmission, event.report_id)] = received_at_host_ns
            self._covered_ids.insert(bisect_left(self._covered_ids, event.report_id), event.report_id)

    def history_at(self, host_ns: int, calibration: Calibration, *,
                   known_at_host_ns: int,
                   stage: Literal['submitted', 'completed'] = 'submitted',
                   max_receipt_gap_us=100_000) -> HistoryEstimate:
        _integer(host_ns, 'host_ns')
        _integer(known_at_host_ns, 'known_at_host_ns')
        if known_at_host_ns < host_ns:
            raise ValueError('own-action history cannot query an unobserved future')
        _integer(max_receipt_gap_us, 'max_receipt_gap_us', 1)
        if stage not in ('submitted', 'completed'):
            raise ValueError('history evidence must be submitted or completed')
        calibration.require_valid(host_ns)
        invalid = self._invalid_at_ns is not None and self._invalid_at_ns <= known_at_host_ns
        generation = int(invalid)
        def unknown(reason, ids=()):
            return HistoryEstimate(None, tuple(ids), stage + '_proxy_estimate', reason, generation)
        if invalid:
            return unknown('fault/receipt uncertainty invalidates context; start a fresh session')
        query = (host_ns, calibration, known_at_host_ns, stage, max_receipt_gap_us, unknown)
        if not self._events or known_at_host_ns >= self._events[-1].received_at_host_ns:
            return self._history_current(*query)
        # Arbitrary earlier knowledge cutoffs retain the original causal scan.
        return self._history_scanned(*query)

    def _history_current(self, host_ns, calibration, known_at_host_ns, stage,
                         max_receipt_gap_us, unknown):
        """Index only when every retained receipt is already known to caller."""
        centre_offset_ns = (calibration.delay_us-calibration.board_minus_host_us)*1000
        upper = (host_ns-centre_offset_ns+calibration.uncertainty_us*1000)//1000
        definite_limit = (host_ns-centre_offset_ns-calibration.uncertainty_us*1000)//1000
        definite_end = bisect_right(self._submission_times, definite_limit)
        uncertain_end = bisect_right(self._submission_times, upper)
        candidates = [self._submitted[i] for i in
                      self._submission_ids[max(0, definite_end-1):uncertain_end]]
        if not candidates:
            return unknown('no submitted state at this time')
        if not definite_end:
            return unknown('state before first uncertain receipt is unknown',
                           [r.report_id for r in candidates])
        definite = candidates[0]
        if self._orphan_completion_ids and self._orphan_completion_ids[-1] > definite.report_id:
            return unknown('completion has no matching submitted state')
        latest = self._covered_ids[-1]
        covered_count = len(self._covered_ids)-bisect_left(self._covered_ids, definite.report_id)
        if covered_count != latest-definite.report_id+1:
            return unknown('missing attempt receipts could hide a state transition')
        if stage == 'completed':
            for candidate in candidates:
                if candidate.report_id not in self._completed:
                    return unknown('missing successful USB completion', (candidate.report_id,))
        _, newest_hi = calibration.effect_interval_ns(candidates[-1].board_us)
        if host_ns-newest_hi > max_receipt_gap_us*1000:
            return unknown('receipt gap exceeds declared history validity')
        if len({r.state for r in candidates}) != 1:
            return unknown('clock/effect uncertainty crosses a state transition',
                           [r.report_id for r in candidates])
        return HistoryEstimate(candidates[-1].state, tuple(r.report_id for r in candidates),
                               stage+'_proxy_estimate', 'not observed phone consumption', 0)

    def _history_scanned(self, host_ns, calibration, known_at_host_ns, stage,
                         max_receipt_gap_us, unknown):
        """Original full scan for historical knowledge cutoffs (and reference)."""
        definite, uncertain = None, []
        for submission in sorted(self._submitted.values(), key=lambda r: r.report_id):
            if self._received[(Submission, submission.report_id)] > known_at_host_ns:
                continue
            lo, hi = calibration.effect_interval_ns(submission.board_us)
            if lo > host_ns:
                continue
            if hi <= host_ns:
                definite, uncertain = submission, []
            else:
                uncertain.append(submission)
        candidates = ([definite] if definite else []) + uncertain
        if not candidates:
            return unknown('no submitted state at this time')
        if definite is None:
            return unknown('state before first uncertain receipt is unknown', [r.report_id for r in candidates])
        known_submissions = {r.report_id for r in self._submitted.values()
                             if self._received[(Submission, r.report_id)] <= known_at_host_ns}
        known_non_submissions = {r.report_id for r in self._not_submitted.values()
                                 if self._received[(NoSubmission, r.report_id)] <= known_at_host_ns}
        known_completions = {r.report_id for r in self._completed.values()
                             if self._received[(Completion, r.report_id)] <= known_at_host_ns}
        if any(i > definite.report_id for i in known_completions - known_submissions):
            return unknown('completion has no matching submitted state')
        covered = known_submissions | known_non_submissions
        latest = max(covered, default=definite.report_id)
        if sum(definite.report_id <= i <= latest for i in covered) != latest-definite.report_id+1:
            return unknown('missing attempt receipts could hide a state transition')
        if stage == 'completed':
            for candidate in candidates:
                if candidate.report_id not in known_completions:
                    return unknown('missing successful USB completion', (candidate.report_id,))
        _, newest_hi = calibration.effect_interval_ns(candidates[-1].board_us)
        if host_ns - newest_hi > max_receipt_gap_us * 1000:
            return unknown('receipt gap exceeds declared history validity')
        states = {r.state for r in candidates}
        if len(states) != 1:
            return unknown('clock/effect uncertainty crosses a state transition', [r.report_id for r in candidates])
        return HistoryEstimate(candidates[-1].state, tuple(r.report_id for r in candidates),
                               stage + '_proxy_estimate', 'not observed phone consumption',
                               0)
