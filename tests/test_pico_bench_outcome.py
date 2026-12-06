"""Bench pass rules must survive device faults racing a valid cancel ACK."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

from trueskate_ai.policy.execution_trace import Completion, Fault, NEUTRAL, ReceiptLedger, Submission

ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location("pico_bench_outcome", ROOT / "scripts/ops/bench_pico_stream.py")
bench = module_from_spec(spec)
spec.loader.exec_module(bench)


def session(*, faults=("1",), submission=1, completion=1, success=True, state=NEUTRAL):
    ledger = ReceiptLedger(123)
    ledger.append(Submission(123, submission, 1000, state), received_at_host_ns=1000000)
    ledger.append(Completion(123, completion, 1100, success), received_at_host_ns=1100000)
    for index, reason in enumerate(faults):
        ledger.append(Fault(123, 1200 + index, reason), received_at_host_ns=1200000 + index)
    return SimpleNamespace(ledger=ledger, failed=False, armed=False, phase="cancelled")


def check(host, **kwargs):
    return bench.require_all_up_outcome(host, admitted=True, cancelled=True, **kwargs)


def test_exact_neutral_pairs_and_explicit_cancel_are_required():
    assert check(session()) == (1, 1)


@pytest.mark.parametrize("faults", [("4", "1"), ("1", "4"), ("2",), ()])
def test_device_fault_cannot_be_masked_by_cancel_ack_or_matching_counts(faults):
    # End phase deliberately looks successful, as in the historical race.
    with pytest.raises(ValueError, match="device fault"):
        check(session(faults=faults))


def test_equal_counts_with_different_report_ids_are_not_matched_receipts():
    with pytest.raises(ValueError, match="identities"):
        check(session(completion=2))


@pytest.mark.parametrize("overrides", [dict(failed=True), dict(armed=True), dict(phase="stopped")])
def test_stopped_or_failed_sessions_do_not_pass(overrides):
    host = session()
    for key, value in overrides.items():
        setattr(host, key, value)
    with pytest.raises(ValueError, match="session failed"):
        check(host)


def test_no_down_or_unsuccessful_transfer_can_pass_all_up():
    with pytest.raises(ValueError, match="down contact"):
        check(session(state=((True, 3000, 5000), NEUTRAL[1], NEUTRAL[2])))
    with pytest.raises(ValueError, match="successfully"):
        check(session(success=False))
