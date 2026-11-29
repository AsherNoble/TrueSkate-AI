from dataclasses import FrozenInstanceError, replace

import pytest

from trueskate_ai.model2.execution_trace import (
    Calibration, Completion, Fault, NoSubmission, NEUTRAL, Observation, ObservationTrace,
    ReceiptLedger, Submission, decision_trace,
)


def observation(index=0, tick=1_000_000_000, arrival=995_000_000, consumed=1_001_000_000):
    return Observation('capture-A', index, arrival, index, tick, consumed)


def calibration(delay=80_000, uncertainty=0, offset=0):
    return Calibration('SYNTHETIC-board-to-callback', 'fixture-1', delay, offset,
                       uncertainty, 0, 10_000_000_000)


def state(x=3000):
    return ((True, x, 5000), (False, 0, 0), (False, 0, 0))


def append(ledger, item, received=1_000_000_000):
    ledger.append(item, received_at_host_ns=received)


def history(ledger, t, cal=None, known=2_000_000_000, **kwargs):
    return ledger.history_at(t, cal or calibration(), known_at_host_ns=known, **kwargs)


def test_policy_grid_does_not_erase_source_identity_or_callback_age():
    trace = ObservationTrace()
    first = trace.record(observation())
    repeated = trace.record(replace(observation(), policy_index=1,
                                    policy_tick_ns=1_016_666_666, consumed_at_ns=1_017_000_000))
    assert first.observation.source_index == repeated.observation.source_index == 0
    assert not first.repeated_source and repeated.repeated_source
    assert repeated.observation.callback_age_ns == 22_000_000
    assert repeated.observation.source_pts_ns is None   # no invented phone PTS
    assert trace.drain() == (first, repeated)
    assert trace.record(replace(repeated.observation, policy_index=2,
                                policy_tick_ns=1_033_333_333, consumed_at_ns=1_034_000_000)).repeated_source


def test_frame_arriving_after_logical_tick_is_recorded_honestly():
    obs = observation(arrival=1_000_500_000)
    assert obs.source_arrival_ns > obs.policy_tick_ns
    assert obs.callback_age_ns == 500_000


@pytest.mark.parametrize('change', [dict(source_arrival_ns=1_002_000_000),
                                  dict(source_pts_ns=123), dict(source_clock='phone'),
                                  dict(source_index=True)])
def test_invalid_or_unidentified_clock_fields_rejected(change):
    with pytest.raises(ValueError):
        replace(observation(), **change)


def test_conflicting_identity_regression_and_trace_capacity_are_explicit():
    trace = ObservationTrace(capacity=2)
    trace.record(observation(index=2))
    with pytest.raises(ValueError, match='regressed'):
        trace.record(observation(index=1))
    with pytest.raises(ValueError, match='conflicting'):
        trace.record(replace(observation(index=2), policy_index=3, source_arrival_ns=995_500_000))
    trace.record(observation(index=3))
    with pytest.raises(OverflowError):
        trace.record(observation(index=4))


def test_timing_keeps_twelve_new_frames_after_prefix_and_logs_quantization():
    timing = decision_trace(observation(), 1_001_000_000, 1_036_000_000,
                            calibration(), ingress_guard_us=8_000)
    assert timing.first_new_effect_ns == 1_183_333_333
    assert timing.first_board_slot_us == 1_104_000
    assert timing.quantization_ns == 666_667
    assert timing.deadline_slack_ns == 60_000_000 and timing.feasible
    too_late = decision_trace(observation(), 1_001_000_000, 1_036_000_000,
                              calibration(delay=160_000))
    assert too_late.first_board_slot_us == 1_024_000
    assert not too_late.feasible and too_late.deadline_slack_ns == -12_000_000
    # A rejected deadline remains at its intended slot, never silently shifted.
    assert too_late.first_new_effect_ns == timing.first_new_effect_ns


def test_clock_guard_and_expiry_are_not_assumed_free():
    exact = decision_trace(observation(), 1_001_000_000, 1_100_000_000,
                           calibration(offset=500_000), ingress_guard_us=4000)
    assert exact.feasible and exact.deadline_slack_ns == 0
    uncertain = decision_trace(observation(), 1_001_000_000, 1_100_000_000,
                               calibration(offset=500_000, uncertainty=1), ingress_guard_us=4000)
    assert not uncertain.feasible
    with pytest.raises(ValueError, match='expired'):
        decision_trace(observation(), 1_001_000_000, 1_036_000_000,
                       replace(calibration(), valid_until_host_ns=1_100_000_000))


def test_receipts_are_immutable_and_predictions_cannot_rewrite_history():
    ledger = ReceiptLedger(1)
    mutable = [[True, 3000, 5000], [False, 0, 0], [False, 0, 0]]
    append(ledger, Submission(1, 1, 1_000_000, mutable))
    mutable[0][1] = 7000
    assert history(ledger, 1_090_000_000).state == state(3000)
    with pytest.raises(FrozenInstanceError):
        ledger.events[0].receipt.board_us = 100
    with pytest.raises(TypeError):
        append(ledger, {'predicted': state(7000)})
    append(ledger, Submission(1, 2, 1_020_000, state(7000)))
    assert history(ledger, 1_090_000_000).state == state(3000)
    assert history(ledger, 1_110_000_000).state == state(7000)


def test_delayed_receipts_never_leak_future_knowledge_into_decision():
    ledger = ReceiptLedger(1)
    append(ledger, Submission(1, 1, 1_000_000, state()), received=1_200_000_000)
    assert history(ledger, 1_090_000_000, known=1_100_000_000).state is None
    assert history(ledger, 1_090_000_000, known=1_200_000_000).state == state()
    append(ledger, Completion(1, 1, 1_001_000, True), received=1_300_000_000)
    assert history(ledger, 1_090_000_000, known=1_200_000_000, stage='completed').state is None
    assert history(ledger, 1_090_000_000, known=1_300_000_000, stage='completed').state == state()


def test_out_of_order_receipt_arrival_and_missing_completion():
    ledger = ReceiptLedger(1)
    append(ledger, Completion(1, 1, 1_001_000, True))
    assert history(ledger, 1_090_000_000).state is None
    append(ledger, Submission(1, 1, 1_000_000, state()))
    assert history(ledger, 1_090_000_000, stage='completed').state == state()
    append(ledger, Submission(1, 2, 1_020_000, NEUTRAL))
    assert 'missing' in history(ledger, 1_110_000_000, stage='completed').reason
    assert history(ledger, 1_110_000_000).state == NEUTRAL


def test_orphan_completion_cannot_fabricate_a_hold_while_submission_is_missing():
    ledger = ReceiptLedger(1)
    append(ledger, Submission(1, 1, 1_000_000, state()))
    append(ledger, Completion(1, 1, 1_001_000, True))
    append(ledger, Completion(1, 2, 1_021_000, True))
    for stage in ['submitted', 'completed']:
        assert history(ledger, 1_110_000_000, stage=stage).state is None
    append(ledger, Submission(1, 2, 1_020_000, NEUTRAL))
    assert history(ledger, 1_110_000_000, stage='completed').state == NEUTRAL


def test_attempt_gaps_are_unknown_unless_backend_non_submission_is_recorded():
    ledger = ReceiptLedger(1)
    append(ledger, Submission(1, 1, 1_000_000, state()))
    append(ledger, Submission(1, 3, 1_040_000, NEUTRAL))
    assert history(ledger, 1_110_000_000).state is None
    append(ledger, NoSubmission(1, 2, 1_020_000, 'backend busy'))
    assert history(ledger, 1_110_000_000).state == state()
    assert history(ledger, 1_130_000_000).state == NEUTRAL
    with pytest.raises(ValueError, match='contradicts'):
        append(ledger, Completion(1, 2, 1_021_000, True))


def test_uncertainty_crossing_lift_is_unknown_not_a_fabricated_hold():
    ledger = ReceiptLedger(1)
    append(ledger, Submission(1, 1, 1_000_000, state()))
    append(ledger, Submission(1, 2, 1_020_000, NEUTRAL))
    estimate = history(ledger, 1_100_000_000, calibration(uncertainty=2000))
    assert estimate.state is None and estimate.report_ids == (1, 2)
    assert 'transition' in estimate.reason
    assert history(ledger, 1_103_000_000, calibration(uncertainty=2000)).state == NEUTRAL
    assert history(ledger, 1_079_000_000, calibration(uncertainty=2000)).state is None


def test_failed_transfer_and_fault_require_fresh_context_not_reused_predictions():
    ledger = ReceiptLedger(1)
    append(ledger, Submission(1, 1, 1_000_000, state()))
    append(ledger, Completion(1, 1, 1_001_000, False), received=1_200_000_000)
    assert history(ledger, 1_090_000_000, known=1_100_000_000).state == state()
    assert history(ledger, 1_090_000_000).state is None
    assert ledger.context_generation == 1
    fresh = ReceiptLedger(2)
    append(fresh, Submission(2, 1, 1_010_000, NEUTRAL))
    assert history(fresh, 1_100_000_000).state == NEUTRAL
    append(fresh, Fault(2, 1_020_000, 'lease expired'))
    assert history(fresh, 1_110_000_000).state is None


def test_duplicate_receipts_idempotent_conflicts_poison_and_capacity_stops():
    ledger = ReceiptLedger(1, capacity=1)
    item = Submission(1, 1, 1_000_000, state())
    append(ledger, item); append(ledger, item)
    assert len(ledger.events) == 1
    with pytest.raises(ValueError, match='conflicting'):
        append(ledger, replace(item, state=state(7000)))
    assert history(ledger, 1_090_000_000).state is None
    other = ReceiptLedger(1, capacity=1)
    append(other, item)
    with pytest.raises(OverflowError):
        append(other, Completion(1, 1, 1_001_000, True))
    assert other.context_generation == 1


def test_old_session_stale_history_and_clock_contradiction_rejected():
    ledger = ReceiptLedger(1)
    with pytest.raises(ValueError, match='session'):
        append(ledger, Submission(2, 1, 1_000_000, state()))
    with pytest.raises(ValueError, match='session'):
        append(ledger, Submission(True, 1, 1_000_000, state()))
    append(ledger, Submission(1, 1, 1_000_000, state()))
    assert history(ledger, 1_200_000_000).state is None
    with pytest.raises(ValueError, match='predates'):
        append(ledger, Completion(1, 1, 999_000, True))


def test_invalid_states_are_not_clipped_into_valid_contacts():
    for contact in [(True, 10001, 0), (True, float('nan'), 0), (True, True, 0), (2, 3, 4)]:
        with pytest.raises(ValueError):
            append(ReceiptLedger(1), Submission(1, 1, 1, (contact,) + NEUTRAL[1:]))


class _ScanningLedger(ReceiptLedger):
    """Original causal query algorithm, including when all evidence is current."""
    def _history_current(self, *args):
        return self._history_scanned(*args)


@pytest.mark.parametrize('seed', [3, 17, 41])
@pytest.mark.parametrize('omit_busy_receipt', [False, True])
@pytest.mark.parametrize('orphan', [False, True])
def test_indexed_current_history_matches_original_scan_with_varied_arrival(seed, omit_busy_receipt, orphan):
    import random
    receipts = []
    for report_id in range(1, 13):
        # Equal neighboring submission timestamps are valid, not duplicates.
        board = 1_000_000 + ((report_id-1)//2)*4000
        if report_id in (3, 7, 11):
            if not (omit_busy_receipt and report_id == 7):
                receipts.append(NoSubmission(1, report_id, board, 'busy'))
        else:
            receipts.append(Submission(1, report_id, board,
                            NEUTRAL if report_id % 4 == 0 else state(3000+report_id)))
            if report_id != 5:  # completed-stage uncertainty
                receipts.append(Completion(1, report_id, board+100, True))
    if orphan:
        receipts.append(Completion(1, 13, 1_030_100, True))  # unresolved orphan
    random.Random(seed).shuffle(receipts)
    fast, scanned = ReceiptLedger(1), _ScanningLedger(1)
    for index, receipt in enumerate(receipts):
        arrival = 2_000_000_000 + index*1000
        fast.append(receipt, received_at_host_ns=arrival)
        scanned.append(receipt, received_at_host_ns=arrival)
        if index % 3 == 0:  # identical replay never duplicates an index entry
            fast.append(receipt, received_at_host_ns=arrival)
            scanned.append(receipt, received_at_host_ns=arrival)
    final_arrival = fast.events[-1].received_at_host_ns
    cutoffs = (1_999_999_999, 2_000_006_000, final_arrival, final_arrival+10_000)
    for cal in (calibration(delay=0), calibration(delay=80000, uncertainty=2000),
                calibration(delay=0, uncertainty=500, offset=-7000)):
        for stage in ('submitted', 'completed'):
            for query in (990_000_001, 1_000_000_000, 1_003_500_999, 1_012_000_000,
                          1_021_000_001, 1_040_000_000, 1_090_000_000, 1_200_000_000):
                for cutoff in cutoffs:
                    args = dict(known_at_host_ns=cutoff, stage=stage, max_receipt_gap_us=20_000)
                    assert fast.history_at(query, cal, **args) == scanned.history_at(query, cal, **args)
    # Later failure must not erase earlier causal histories, nor be repaired by
    # any optimized current-evidence path. Indexes survive to serve old cutoffs.
    for ledger in (fast, scanned):
        ledger.append(Fault(1, 1_040_000, 'synthetic stop'),
                      received_at_host_ns=final_arrival+20_000)
    for cutoff in (final_arrival, final_arrival+20_000):
        assert fast.history_at(1_020_000_000, calibration(delay=0), known_at_host_ns=cutoff) == \
               scanned.history_at(1_020_000_000, calibration(delay=0), known_at_host_ns=cutoff)


def test_indexed_orphan_completion_removal_and_coverage_match_reference():
    fast, scanned = ReceiptLedger(1), _ScanningLedger(1)
    sequence = [Completion(1, 4, 1_006_100, True), Completion(1, 2, 1_002_100, True),
                Submission(1, 1, 1_000_000, state()), Submission(1, 4, 1_006_000, NEUTRAL),
                NoSubmission(1, 3, 1_004_000, 'busy'), Submission(1, 2, 1_002_000, state())]
    for step, receipt in enumerate(sequence):
        for ledger in (fast, scanned):
            ledger.append(receipt, received_at_host_ns=2_000_000_000+step)
        for stage in ('submitted', 'completed'):
            args = dict(known_at_host_ns=2_000_000_100, stage=stage)
            assert fast.history_at(1_003_000_000, calibration(delay=0), **args) == \
                   scanned.history_at(1_003_000_000, calibration(delay=0), **args)
    assert fast._orphan_completion_ids == []
    assert fast._submission_ids == [1, 2, 4] and fast._covered_ids == [1, 2, 3, 4]


@pytest.mark.parametrize('seed', [5, 19, 71])
def test_neighbor_order_validation_matches_all_previous_reports(seed):
    import random
    order = list(range(1, 51)); random.Random(seed).shuffle(order)
    ledger = ReceiptLedger(1)
    prior = {}
    for index, report_id in enumerate(order):
        board = 1_000_000+(report_id//2)*2000
        receipt = Submission(1, report_id, board, state())
        assert all(not (report_id > i and board < t or report_id < i and board > t)
                   for i, t in prior.items())
        ledger.append(receipt, received_at_host_ns=2_000_000_000+index)
        prior[report_id] = board
    assert ledger._submission_ids == sorted(prior)
    assert ledger._submission_times == [prior[i] for i in sorted(prior)]
    # Missing ID is inserted between two neighbors with a contradictory clock.
    other = ReceiptLedger(1)
    other.append(Submission(1, 1, 100, state()), received_at_host_ns=1000)
    other.append(Submission(1, 3, 300, state()), received_at_host_ns=2000)
    with pytest.raises(ValueError, match='ordering conflict'):
        other.append(Submission(1, 2, 301, state()), received_at_host_ns=3000)
    assert other._submission_ids == [1, 3] and other._covered_ids == [1, 3]


def test_duplicate_arrival_and_poison_do_not_change_earlier_knowledge_index():
    fast, scanned = ReceiptLedger(1), _ScanningLedger(1)
    receipt = Submission(1, 1, 1_000_000, state())
    for ledger in (fast, scanned):
        ledger.append(receipt, received_at_host_ns=1_100_000_000)
        ledger.append(receipt, received_at_host_ns=1_300_000_000)
        with pytest.raises(ValueError, match='conflicting'):
            ledger.append(replace(receipt, state=NEUTRAL), received_at_host_ns=1_400_000_000)
    for cutoff in (1_099_999_999, 1_200_000_000, 1_350_000_000, 1_400_000_000):
        assert fast.history_at(1_090_000_000, calibration(), known_at_host_ns=cutoff) == \
               scanned.history_at(1_090_000_000, calibration(), known_at_host_ns=cutoff)
    assert fast._submission_ids == [1] and fast._covered_ids == [1]
